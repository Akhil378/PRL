import argparse
import csv
import json
import random
import shutil
import re
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from PIL import Image


SUPPORTED_SUFFIXES = {'.nii', '.nii.gz', '.mha', '.mhd'}
PI_CAI_SEQUENCE_SUFFIXES = {'t2w', 'adc', 'hbv', 'sag', 'cor'}


def _is_supported_volume(path: Path) -> bool:
    return ''.join(path.suffixes).lower() in SUPPORTED_SUFFIXES


def _matches_patterns(path: Path, include_patterns: Sequence[str]) -> bool:
    if not include_patterns:
        return True

    name = path.name.lower()
    return any(pattern.lower() in name for pattern in include_patterns)


def _case_id_from_stem(stem: str) -> str:
    stem = re.sub(r'_z\d+$', '', stem)
    tokens = stem.split('_')
    if tokens and tokens[-1].lower() in PI_CAI_SEQUENCE_SUFFIXES:
        candidate = '_'.join(tokens[:-1])
        return candidate if candidate else stem
    return stem


def _case_id_from_image_path(path: Path) -> str:
    return _case_id_from_stem(path.stem)


def _load_volume(path: Path) -> np.ndarray:
    suffixes = ''.join(path.suffixes).lower()
    if suffixes.endswith('.nii') or suffixes.endswith('.nii.gz'):
        try:
            import nibabel as nib
        except ImportError as error:
            raise ImportError(
                "nibabel is required for .nii/.nii.gz files. Install it with: pip install nibabel"
            ) from error

        volume = nib.load(str(path)).get_fdata(dtype=np.float32)
        return np.asarray(volume, dtype=np.float32)

    if suffixes.endswith('.mha') or suffixes.endswith('.mhd'):
        try:
            import SimpleITK as sitk
        except ImportError as error:
            raise ImportError(
                "SimpleITK is required for .mha/.mhd files. Install it with: pip install SimpleITK"
            ) from error

        image = sitk.ReadImage(str(path))
        arr = sitk.GetArrayFromImage(image).astype(np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D array for {path}, got shape={arr.shape}")
        return np.transpose(arr, (2, 1, 0))

    raise ValueError(f"Unsupported volume format: {path}")


def _normalize_to_uint8(slice_array: np.ndarray) -> np.ndarray:
    slice_array = np.nan_to_num(slice_array, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    min_val = float(slice_array.min())
    max_val = float(slice_array.max())
    if max_val <= min_val:
        return np.zeros_like(slice_array, dtype=np.uint8)

    normalized = (slice_array - min_val) / (max_val - min_val)
    return (normalized * 255.0).clip(0, 255).astype(np.uint8)


def _slice_scores(volume: np.ndarray) -> np.ndarray:
    scores = []
    for index in range(volume.shape[2]):
        current = volume[:, :, index]
        non_zero_ratio = float(np.count_nonzero(current)) / float(current.size)
        variance = float(np.var(current))
        score = (0.7 * variance) + (0.3 * non_zero_ratio)
        scores.append(score)
    return np.asarray(scores, dtype=np.float32)


def _select_slice_indices(
    volume: np.ndarray,
    slices_per_volume: int,
    central_fraction: float,
) -> List[int]:
    depth = volume.shape[2]
    if depth < 1:
        return []

    central_fraction = min(max(central_fraction, 0.05), 1.0)
    central_depth = max(1, int(round(depth * central_fraction)))
    start = max(0, (depth - central_depth) // 2)
    end = min(depth, start + central_depth)

    candidate_indices = np.arange(start, end)
    scores = _slice_scores(volume)

    candidate_scores = [(int(index), float(scores[index])) for index in candidate_indices]
    candidate_scores.sort(key=lambda item: item[1], reverse=True)

    picked = [index for index, _ in candidate_scores[:slices_per_volume]]
    picked.sort()
    return picked


def extract_slices(
    input_dir: Path,
    output_dir: Path,
    slices_per_volume: int,
    image_size: int,
    central_fraction: float,
    include_patterns: Sequence[str],
) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    volume_files = sorted(
        [
            p
            for p in input_dir.rglob('*')
            if _is_supported_volume(p) and _matches_patterns(p, include_patterns)
        ]
    )

    if not volume_files:
        raise FileNotFoundError(
            f"No supported files found in {input_dir}. Expected .nii/.nii.gz/.mha/.mhd"
        )

    saved_paths: List[Path] = []
    records = []

    for volume_path in volume_files:
        volume = _load_volume(volume_path)
        if volume.ndim != 3:
            continue

        selected = _select_slice_indices(
            volume=volume,
            slices_per_volume=slices_per_volume,
            central_fraction=central_fraction,
        )

        stem = volume_path.name
        if stem.endswith('.nii.gz'):
            stem = stem[:-7]
        else:
            stem = volume_path.stem

        for slice_index in selected:
            raw_slice = volume[:, :, slice_index]
            uint8_slice = _normalize_to_uint8(raw_slice)

            image = Image.fromarray(uint8_slice, mode='L').resize((image_size, image_size), Image.BICUBIC)
            out_name = f"{stem}_z{slice_index:03d}.png"
            out_path = output_dir / out_name
            image.save(out_path)

            saved_paths.append(out_path)
            records.append(
                {
                    "source_volume": str(volume_path),
                    "slice_index": slice_index,
                    "output_image": str(out_path),
                }
            )

    metadata_path = output_dir / 'slice_manifest.csv'
    with metadata_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=["source_volume", "slice_index", "output_image"])
        writer.writeheader()
        writer.writerows(records)

    return saved_paths


def _safe_sample(paths: Sequence[Path], n_items: int, rng: random.Random) -> List[Path]:
    if n_items > len(paths):
        raise ValueError(f"Requested {n_items} images, but only {len(paths)} extracted.")
    return rng.sample(list(paths), n_items)


def _build_case_groups(extracted_images: Sequence[Path]) -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = {}
    for image_path in extracted_images:
        case_id = _case_id_from_image_path(image_path)
        groups.setdefault(case_id, []).append(image_path)

    for key in groups:
        groups[key] = sorted(groups[key])
    return groups


def create_holdout_split(
    extracted_images: Sequence[Path],
    holdout_count: int,
    holdout_dir: Path,
    seed: int,
    case_level_split: bool,
) -> tuple[List[Path], List[Path], Dict]:
    rng = random.Random(seed)
    all_images = list(extracted_images)
    if holdout_count <= 0:
        return all_images, [], {"enabled": False}

    if holdout_count >= len(all_images):
        raise ValueError(
            f"holdout_count={holdout_count} must be less than total extracted images={len(all_images)}"
        )

    if case_level_split:
        groups = _build_case_groups(all_images)
        case_ids = list(groups.keys())
        rng.shuffle(case_ids)

        selected_cases: List[str] = []
        pooled_holdout: List[Path] = []
        for case_id in case_ids:
            selected_cases.append(case_id)
            pooled_holdout.extend(groups[case_id])
            if len(pooled_holdout) >= holdout_count:
                break

        holdout_images = _safe_sample(pooled_holdout, holdout_count, rng)
        selected_set = set(selected_cases)
        train_images = [img for img in all_images if _case_id_from_image_path(img) not in selected_set]
        holdout_case_count = len(selected_cases)
    else:
        holdout_images = _safe_sample(all_images, holdout_count, rng)
        holdout_set = set(holdout_images)
        train_images = [img for img in all_images if img not in holdout_set]
        holdout_case_count = len({_case_id_from_image_path(item) for item in holdout_images})

    holdout_dir.mkdir(parents=True, exist_ok=True)
    for stale in holdout_dir.glob('*.png'):
        stale.unlink()

    for source in sorted(holdout_images):
        shutil.copy2(source, holdout_dir / source.name)

    metadata = {
        "enabled": True,
        "holdout_count": len(holdout_images),
        "holdout_case_count": holdout_case_count,
        "case_level_split": case_level_split,
        "holdout_dir": str(holdout_dir),
    }
    return train_images, holdout_images, metadata


def create_nested_subsets(
    extracted_images: Sequence[Path],
    subsets_root: Path,
    subset_sizes: Sequence[int],
    seed: int,
) -> dict:
    rng = random.Random(seed)

    subset_sizes = sorted(set(int(value) for value in subset_sizes), reverse=True)
    if not subset_sizes:
        raise ValueError("subset_sizes cannot be empty")

    largest = subset_sizes[0]
    base_subset = _safe_sample(extracted_images, largest, rng)
    nested = {largest: base_subset}

    previous = base_subset
    for size in subset_sizes[1:]:
        previous = _safe_sample(previous, size, rng)
        nested[size] = previous

    subsets_root.mkdir(parents=True, exist_ok=True)

    for size, files in nested.items():
        subset_dir = subsets_root / f"train_{size}"
        subset_dir.mkdir(parents=True, exist_ok=True)

        for source in sorted(files):
            target = subset_dir / source.name
            shutil.copy2(source, target)

    mapping = {
        f"train_{size}": sorted([item.name for item in files])
        for size, files in sorted(nested.items(), key=lambda pair: pair[0], reverse=True)
    }

    with (subsets_root / 'subset_manifest.json').open('w', encoding='utf-8') as handle:
        json.dump(mapping, handle, indent=2)

    return mapping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract 2D slices from 3D medical volumes and create nested training subsets."
    )
    parser.add_argument('--input_dir', type=Path, required=True, help='Directory with .nii/.nii.gz/.mha/.mhd files.')
    parser.add_argument('--extracted_dir', type=Path, default=Path('data/extracted_slices'))
    parser.add_argument('--subsets_dir', type=Path, default=Path('data'))
    parser.add_argument('--slices_per_volume', type=int, default=8)
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--central_fraction', type=float, default=0.5)
    parser.add_argument(
        '--include_patterns',
        type=str,
        nargs='+',
        default=['_t2w'],
        help='Only use volume filenames containing any of these patterns. Default keeps T2W files only.',
    )
    parser.add_argument('--subset_sizes', type=int, nargs='+', default=[100, 50, 25, 10])
    parser.add_argument('--make_holdout', action='store_true', help='Create a real holdout image set.')
    parser.add_argument('--holdout_count', type=int, default=200)
    parser.add_argument('--holdout_dir', type=Path, default=Path('data/holdout_real'))
    parser.add_argument(
        '--no_case_level_split',
        action='store_true',
        help='Use image-level split instead of case-level split for holdout.',
    )
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    extracted = extract_slices(
        input_dir=args.input_dir,
        output_dir=args.extracted_dir,
        slices_per_volume=args.slices_per_volume,
        image_size=args.image_size,
        central_fraction=args.central_fraction,
        include_patterns=args.include_patterns,
    )

    train_pool = extracted
    holdout_images: List[Path] = []
    holdout_metadata = {"enabled": False}
    if args.make_holdout:
        train_pool, holdout_images, holdout_metadata = create_holdout_split(
            extracted_images=extracted,
            holdout_count=args.holdout_count,
            holdout_dir=args.holdout_dir,
            seed=args.seed,
            case_level_split=not args.no_case_level_split,
        )

    create_nested_subsets(
        extracted_images=train_pool,
        subsets_root=args.subsets_dir,
        subset_sizes=args.subset_sizes,
        seed=args.seed,
    )

    print(f"Extracted {len(extracted)} slices to: {args.extracted_dir}")
    if holdout_metadata.get("enabled"):
        print(
            f"Created holdout set with {len(holdout_images)} images in: {args.holdout_dir} "
            f"(case_level_split={holdout_metadata['case_level_split']})"
        )
        print(f"Training pool after holdout split: {len(train_pool)} images")
    print(f"Created nested subsets in: {args.subsets_dir}")


if __name__ == '__main__':
    main()
