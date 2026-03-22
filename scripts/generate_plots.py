import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Generate plots and export report-friendly tables.')
    parser.add_argument('--metrics_csv', type=Path, default=Path('results/metrics_summary.csv'))
    parser.add_argument('--results_dir', type=Path, default=Path('results'))
    parser.add_argument('--generated_root', type=Path, default=Path('results/generated_samples'))
    parser.add_argument('--fid_plot_name', type=str, default='fid_comparison.pdf')
    parser.add_argument('--grid_name', type=str, default='qualitative_grid.png')
    parser.add_argument('--table_name', type=str, default='latex_table_metrics.csv')
    return parser.parse_args()


def _pick_first_image(folder: Path) -> Path:
    exts = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
    images = sorted([p for p in folder.glob('*') if p.suffix.lower() in exts])
    if not images:
        raise FileNotFoundError(f'No images found in {folder}')
    return images[0]


def generate_fid_plot(df: pd.DataFrame, out_path: Path) -> None:
    sns.set_theme(style='whitegrid', context='talk')

    ordered_n = [10, 25, 50, 100]
    df = df.copy()
    df['N_Images'] = pd.Categorical(df['N_Images'], categories=ordered_n, ordered=True)

    plt.figure(figsize=(9, 6), dpi=220)

    lora_df = df[df['Method'].str.lower() == 'lora']
    ti_df = df[df['Method'].str.lower() == 'ti']

    plt.plot(
        lora_df['N_Images'],
        lora_df['FID'],
        color='#1f77b4',
        marker='o',
        linestyle='-',
        linewidth=2.2,
        markersize=7,
        label='LoRA',
    )
    plt.plot(
        ti_df['N_Images'],
        ti_df['FID'],
        color='#d62728',
        marker='x',
        linestyle='--',
        linewidth=2.2,
        markersize=8,
        label='Textual Inversion',
    )

    plt.xlabel('Number of Training Images (N)')
    plt.ylabel('FID Score (Lower is Better)')
    plt.title('FID vs. Dataset Size: LoRA vs Textual Inversion')
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(loc='best', frameon=True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def generate_qualitative_grid(generated_root: Path, out_path: Path) -> None:
    methods = [('TI', 'ti'), ('LoRA', 'lora')]
    n_values = [100, 50, 25, 10]

    fig, axes = plt.subplots(2, 4, figsize=(14, 7), dpi=220)

    for row_index, (method_label, method_folder) in enumerate(methods):
        for col_index, n_value in enumerate(n_values):
            image_dir = generated_root / method_folder / f'n{n_value}'
            image_path = _pick_first_image(image_dir)

            image = Image.open(image_path).convert('L')
            axes[row_index, col_index].imshow(image, cmap='gray')
            axes[row_index, col_index].set_xticks([])
            axes[row_index, col_index].set_yticks([])

            if row_index == 0:
                axes[row_index, col_index].set_title(f'N={n_value}', fontsize=12)

            if col_index == 0:
                axes[row_index, col_index].set_ylabel(method_label, fontsize=12)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def export_table(metrics_csv_path: Path, out_path: Path) -> None:
    rows = []
    with metrics_csv_path.open('r', encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    'Method': row.get('Method', ''),
                    'N_Images': row.get('N_Images', ''),
                    'FID': row.get('FID', ''),
                    'Peak_VRAM': row.get('Peak_VRAM_GB', ''),
                    'Train_Time': row.get('Train_Time_Min', ''),
                }
            )

    rows.sort(key=lambda item: (item['Method'], int(item['N_Images']) if str(item['N_Images']).isdigit() else 0))

    with out_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=['Method', 'N_Images', 'FID', 'Peak_VRAM', 'Train_Time'],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(pd.read_csv(args.metrics_csv))

    fid_plot_path = args.results_dir / args.fid_plot_name
    grid_path = args.results_dir / args.grid_name
    table_path = args.results_dir / args.table_name

    generate_fid_plot(df, fid_plot_path)
    generate_qualitative_grid(args.generated_root, grid_path)
    export_table(args.metrics_csv, table_path)

    print(f'Saved plot: {fid_plot_path}')
    print(f'Saved qualitative grid: {grid_path}')
    print(f'Saved table CSV: {table_path}')


if __name__ == '__main__':
    main()
