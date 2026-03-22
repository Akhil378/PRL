import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SUPPORTED_SUFFIXES = {'.nii', '.nii.gz', '.mha', '.mhd'}
KNOWN_SEQUENCES = {'t2w', 'hbv', 'adc', 'sag', 'cor'}
REQUIRED_PUBLIC = {'t2w', 'hbv', 'adc'}


def _full_suffix(path: Path) -> str:
    return ''.join(path.suffixes).lower()


def _is_supported(path: Path) -> bool:
    return _full_suffix(path) in SUPPORTED_SUFFIXES


def _parse_case_and_sequence(filename_stem: str) -> Tuple[str, Optional[str]]:
    tokens = filename_stem.split('_')
    if tokens and tokens[-1].lower() in KNOWN_SEQUENCES:
        sequence = tokens[-1].lower()
        case_id = '_'.join(tokens[:-1])
        return case_id, sequence
    return filename_stem, None


def scan_dataset(input_dir: Path) -> Dict:
    volume_files = sorted([p for p in input_dir.rglob('*') if p.is_file() and _is_supported(p)])
    if not volume_files:
        raise FileNotFoundError(
            f'No volume files found in {input_dir}. Expected .nii/.nii.gz/.mha/.mhd files.'
        )

    per_case_sequences: Dict[str, List[str]] = defaultdict(list)
    unknown_sequence_files: List[str] = []
    duplicate_entries: List[Dict] = []
    per_sequence_counter: Counter = Counter()

    for path in volume_files:
        suffix = _full_suffix(path)
        stem = path.name[:-len(suffix)]
        case_id, sequence = _parse_case_and_sequence(stem)

        if sequence is None:
            unknown_sequence_files.append(str(path))
        else:
            per_case_sequences[case_id].append(sequence)
            per_sequence_counter[sequence] += 1

    for case_id, seqs in per_case_sequences.items():
        counts = Counter(seqs)
        for sequence, count in counts.items():
            if count > 1:
                duplicate_entries.append(
                    {
                        'case_id': case_id,
                        'sequence': sequence,
                        'count': count,
                    }
                )

    complete_public = 0
    missing_required = []
    full_five_seq = 0

    for case_id, seqs in sorted(per_case_sequences.items()):
        sequence_set = set(seqs)
        missing = sorted(list(REQUIRED_PUBLIC - sequence_set))
        has_all_required = len(missing) == 0
        if has_all_required:
            complete_public += 1
        if KNOWN_SEQUENCES.issubset(sequence_set):
            full_five_seq += 1
        if missing:
            missing_required.append({'case_id': case_id, 'missing_required': missing})

    summary = {
        'dataset_root': str(input_dir),
        'total_volume_files': len(volume_files),
        'detected_cases': len(per_case_sequences),
        'cases_with_required_public_sequences': complete_public,
        'cases_missing_required_public_sequences': len(missing_required),
        'cases_with_all_five_sequences': full_five_seq,
        'sequence_counts': dict(sorted(per_sequence_counter.items())),
        'unknown_sequence_file_count': len(unknown_sequence_files),
        'duplicate_sequence_case_count': len(duplicate_entries),
    }

    return {
        'summary': summary,
        'missing_required_cases': missing_required,
        'unknown_sequence_files': unknown_sequence_files,
        'duplicate_sequence_cases': duplicate_entries,
    }


def write_outputs(report: Dict, out_json: Path, out_csv: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)

    with out_json.open('w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)

    with out_csv.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=['case_id', 'missing_required'],
        )
        writer.writeheader()
        for row in report['missing_required_cases']:
            writer.writerow(
                {
                    'case_id': row['case_id'],
                    'missing_required': '|'.join(row['missing_required']),
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Sanity-check PI-CAI dataset structure and sequence completeness.')
    parser.add_argument('--input_dir', type=Path, required=True)
    parser.add_argument('--out_json', type=Path, default=Path('results/dataset_sanity_report.json'))
    parser.add_argument('--out_csv', type=Path, default=Path('results/dataset_missing_required_cases.csv'))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = scan_dataset(args.input_dir)
    write_outputs(report, args.out_json, args.out_csv)

    summary = report['summary']
    print('Dataset sanity check complete:')
    print(json.dumps(summary, indent=2))
    print(f"Saved detailed report JSON: {args.out_json}")
    print(f"Saved missing-cases CSV: {args.out_csv}")


if __name__ == '__main__':
    main()
