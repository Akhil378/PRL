import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Dict, List

import torch
from diffusers import StableDiffusionPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic images and evaluate FID for TI vs LoRA.")
    parser.add_argument('--base_model', type=str, default='runwayml/stable-diffusion-v1-5')
    parser.add_argument('--real_holdout_dir', type=Path, required=True)
    parser.add_argument('--outputs_root', type=Path, default=Path('outputs'))
    parser.add_argument('--results_dir', type=Path, default=Path('results'))
    parser.add_argument('--n_generate', type=int, default=200)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--num_inference_steps', type=int, default=40)
    parser.add_argument('--guidance_scale', type=float, default=7.5)
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--ti_placeholder_token', type=str, default='<prostate-mri>')
    parser.add_argument('--ti_prompt', type=str, default='A <prostate-mri> image')
    parser.add_argument('--lora_prompt', type=str, default='A prostate MRI image')
    return parser.parse_args()


def _list_images(folder: Path) -> List[Path]:
    exts = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
    return sorted([p for p in folder.rglob('*') if p.suffix.lower() in exts])


def _prepare_reference_dir(real_holdout_dir: Path, n_images: int, target_dir: Path) -> Path:
    images = _list_images(real_holdout_dir)
    if len(images) < n_images:
        raise ValueError(
            f"Need at least {n_images} hold-out real images in {real_holdout_dir}, found {len(images)}"
        )

    target_dir.mkdir(parents=True, exist_ok=True)

    for path in target_dir.glob('*'):
        if path.is_file():
            path.unlink()

    for image in images[:n_images]:
        shutil.copy2(image, target_dir / image.name)

    return target_dir


def _load_pipeline(base_model: str) -> StableDiffusionPipeline:
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(base_model, torch_dtype=dtype)
    pipe.safety_checker = None
    pipe.requires_safety_checker = False
    if torch.cuda.is_available():
        pipe = pipe.to('cuda')
    else:
        pipe = pipe.to('cpu')
    pipe.set_progress_bar_config(disable=False)
    return pipe


def _generate_images(
    pipe: StableDiffusionPipeline,
    prompt: str,
    output_dir: Path,
    n_images: int,
    seed: int,
    num_inference_steps: int,
    guidance_scale: float,
    image_size: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for old in output_dir.glob('*.png'):
        old.unlink()

    generator_device = 'cuda' if torch.cuda.is_available() else 'cpu'

    for index in range(n_images):
        generator = torch.Generator(device=generator_device).manual_seed(seed + index)
        result = pipe(
            prompt,
            height=image_size,
            width=image_size,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        )
        image = result.images[0]
        image.save(output_dir / f'image_{index:04d}.png')


def _read_metrics_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def _compute_fid(real_dir: Path, fake_dir: Path) -> float:
    try:
        from cleanfid import fid
    except ImportError as error:
        raise ImportError("clean-fid is required. Install with: pip install clean-fid") from error

    return float(fid.compute_fid(str(real_dir), str(fake_dir), mode='clean', num_workers=0))


def evaluate_method(
    method_name: str,
    n_images: int,
    run_dir: Path,
    log_json: Path,
    base_model: str,
    args: argparse.Namespace,
    real_reference_dir: Path,
    generated_root: Path,
) -> Dict:
    output_dir = generated_root / method_name.lower() / f'n{n_images}'

    pipe = _load_pipeline(base_model)

    if method_name == 'TI':
        learned_embeds = run_dir / 'learned_embeds.safetensors'
        if learned_embeds.exists():
            pipe.load_textual_inversion(str(learned_embeds), token=args.ti_placeholder_token)
        else:
            pipe.load_textual_inversion(str(run_dir), token=args.ti_placeholder_token)
        prompt = args.ti_prompt
    else:
        pipe.load_lora_weights(str(run_dir))
        prompt = args.lora_prompt

    _generate_images(
        pipe=pipe,
        prompt=prompt,
        output_dir=output_dir,
        n_images=args.n_generate,
        seed=args.seed,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        image_size=args.image_size,
    )

    fid_value = _compute_fid(real_reference_dir, output_dir)

    train_metrics = _read_metrics_json(log_json)
    peak_vram_gb = None
    train_time_min = None

    if train_metrics:
        peak_vram_mb = train_metrics.get('peak_vram_mb')
        duration_seconds = train_metrics.get('duration_seconds')
        if peak_vram_mb is not None:
            peak_vram_gb = float(peak_vram_mb) / 1024.0
        if duration_seconds is not None:
            train_time_min = float(duration_seconds) / 60.0

    return {
        'Method': method_name,
        'N_Images': n_images,
        'FID': round(fid_value, 5),
        'Peak_VRAM_GB': round(peak_vram_gb, 4) if peak_vram_gb is not None else '',
        'Train_Time_Min': round(train_time_min, 3) if train_time_min is not None else '',
        'Model_Run_Dir': str(run_dir),
        'Generated_Dir': str(output_dir),
    }


def main() -> None:
    args = parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    generated_root = args.results_dir / 'generated_samples'
    real_reference_dir = args.results_dir / f'real_holdout_{args.n_generate}'

    _prepare_reference_dir(args.real_holdout_dir, args.n_generate, real_reference_dir)

    run_specs = []
    for n_images in [100, 50, 25, 10]:
        run_specs.append(
            {
                'method': 'TI',
                'n_images': n_images,
                'run_dir': args.outputs_root / 'ti' / f'n{n_images}',
                'log_json': args.outputs_root / 'logs' / 'ti' / f'n{n_images}' / 'run_metrics.json',
            }
        )
        run_specs.append(
            {
                'method': 'LoRA',
                'n_images': n_images,
                'run_dir': args.outputs_root / 'lora' / f'n{n_images}',
                'log_json': args.outputs_root / 'logs' / 'lora' / f'n{n_images}' / 'run_metrics.json',
            }
        )

    rows = []
    for spec in run_specs:
        run_dir = spec['run_dir']
        if not run_dir.exists():
            print(f"Skipping missing run: {run_dir}")
            continue

        print(f"Evaluating {spec['method']} N={spec['n_images']} ...")
        row = evaluate_method(
            method_name=spec['method'],
            n_images=spec['n_images'],
            run_dir=run_dir,
            log_json=spec['log_json'],
            base_model=args.base_model,
            args=args,
            real_reference_dir=real_reference_dir,
            generated_root=generated_root,
        )
        rows.append(row)

    if not rows:
        raise RuntimeError("No model run directories found to evaluate.")

    csv_path = args.results_dir / 'metrics_summary.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                'Method',
                'N_Images',
                'FID',
                'Peak_VRAM_GB',
                'Train_Time_Min',
                'Model_Run_Dir',
                'Generated_Dir',
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    json_path = args.results_dir / 'metrics_summary.json'
    with json_path.open('w', encoding='utf-8') as handle:
        json.dump(rows, handle, indent=2)

    print(f"Saved metrics CSV: {csv_path}")
    print(f"Saved metrics JSON: {json_path}")


if __name__ == '__main__':
    main()
