# Medical Diffusion on a Budget: LoRA vs. Textual Inversion

This repository contains the code and experiments for my Master's project in Data Science, which investigates parameter-efficient fine-tuning of foundational generative models for medical imaging under strict hardware constraints.

Specifically, this project benchmarks **Low-Rank Adaptation (LoRA)** against **Textual Inversion (TI)** for synthesizing Prostate MRI slices using the PI-CAI dataset. This acts as an extension and challenge to the methodology proposed in *"Medical diffusion on a budget"* (de Wilde et al., MIDL 2024).

*Note on the repository state:* To conserve storage, the `.gitignore` is set to exclusively track the source code and documentation. Large artifacts like datasets (`data/`), generated outputs (`outputs/`, `results/`), and PyTorch model weights (`*.pt`, `*.bin`, `*.safetensors`) are kept local.

## Project Context & Motivation

Generative AI in the medical domain is challenging due to privacy regulations, high annotation costs, and the rarity of specific pathologies. While previous work successfully used Textual Inversion to generate Prostate MRIs on consumer hardware using roughly 100 images, TI is fundamentally limited because it only learns a new word embedding and freezes the internal U-Net weights. 

In this project, I hypothesized that injecting small, trainable matrices directly into the cross-attention layers via LoRA provides a more structurally capable and computationally efficient framework. Since I was limited to a consumer-grade laptop with an NVIDIA RTX 3060 (6GB VRAM), I ran a stress test on data scarcity (N = 100, 50, 25, 10) to see how both algorithms perform when starved of data.

### Key Findings
- **Data Efficiency:** LoRA outperformed Textual Inversion across most dataset sizes, achieving its absolute best fidelity (FID 289.57) on a highly-curated subset of N=50 images. 
- **Extreme Scarcity (N=10):** At extreme data scarcity, TI marginally beat LoRA. LoRA's trainable parameters caused it to overfit to the artifacts of the few provided slices, whereas TI's generalized embedding degraded more gracefully into a blurry average.
- **Computational Efficiency:** LoRA reduced training time by $\approx 41\%$ (95.5 mins vs. 162.48 mins for N=100) and consumed less VRAM (4.54 GB vs 5.69 GB), making it a safer and faster alternative for local student research.

*(Detailed discussions on the limitations of FID for 2D slices of 3D medical imaging context can be found in the final report).*

## Repository Structure

The experiments rely on the `stabilityai/stable-diffusion-2` base model and are broken down into the following scripts:

*   `scripts/prepare_data.py`: Pre-processes the 3D `.nii`/`.mha` PI-CAI volumes by extracting 2D slices. It randomly downsamples a curated core dataset of 100 high-quality slices into nested subsets (N=100, 50, 25, 10) to strictly control for data variance.
*   `run_ti.sh` / `run_ti.ps1`: Executes the Textual Inversion baseline training (3,000 steps, $5 \times 10^{-4}$ learning rate). Logs training time and VRAM usage.
*   `run_lora.sh` / `run_lora.ps1`: Executes the LoRA challenger training (Rank 8, 1,500 steps, $1 \times 10^{-4}$ learning rate).
*   `scripts/evaluate_models.py`: Generates a batch of 200 synthetic images using a fixed random seed and the standardized prompt "A `<prostate-mri>` image", then calculates Fréchet Inception Distance (FID) against a separate, unseen real hold-out set.
*   `scripts/generate_plots.py`: Generates the FID vs. dataset size plots, qualitative 2x4 image grids, and results tables.

## Setup Instructions

To set up the environment and reproduce the results from the experiments, follow these steps:

```bash
pip install -r requirements.txt
accelerate config
```

*Important:* You must have the Hugging Face Diffusers training scripts (`train_textual_inversion.py` and `train_text_to_image_lora.py`) in your working directory. You can obtain these from the Diffusers GitHub examples folder.

### 1. Preparing the Data

After acquiring the PI-CAI volumes, run the sanity check to validate sequence completeness:

```bash
python scripts/dataset_sanity_check.py \
  --input_dir /path/to/picai_volumes \
  --out_json results/dataset_sanity_report.json \
  --out_csv results/dataset_missing_required_cases.csv
```

Then, extract the 2D slices and create the nested subsets:

```bash
python scripts/prepare_data.py \
  --input_dir /path/to/picai_volumes \
  --extracted_dir data/extracted_slices \
  --subsets_dir data \
  --slices_per_volume 8 \
  --image_size 512 \
  --central_fraction 0.5 \
  --include_patterns _t2w \
  --make_holdout \
  --holdout_count 200 \
  --holdout_dir data/holdout_real \
  --subset_sizes 100 50 25 10 \
  --seed 42
```
This script guarantees subset nesting to prevent data variance issues during evaluation and reserves an exclusive holdout set for accurate FID calculation.

### 2. Executing Training Runs

The training was primarily executed on Windows using an NVIDIA RTX 3060 (6GB VRAM), leveraging a batch size of 1 with gradient accumulation. 

For Textual Inversion:
```powershell
.\run_ti.ps1
```

For LoRA:
```powershell
.\run_lora.ps1
```

If utilizing WSL or Linux environments, execute `bash run_ti.sh` and `bash run_lora.sh` instead.

*Note:* Default hyperparameters from the methodology (e.g., `<prostate-mri>` placeholder, base model, steps) are predefined within the scripts. 

### 3. Evaluation & Result Generation

To evaluate the fine-tuned models, sequentially generate the synthetic images and calculate FID:

```bash
python scripts/evaluate_models.py \
  --real_holdout_dir data/holdout_real \
  --outputs_root outputs \
  --results_dir results \
  --n_generate 200
```

Finally, to generate the analytical plots and tables used in the report:

```bash
python scripts/generate_plots.py \
  --metrics_csv results/metrics_summary.csv \
  --results_dir results \
  --generated_root results/generated_samples
```

### Automated Pipeline (Windows)

To execute the entire pipeline (data prep, TI, LoRA, evaluation, plotting) sequentially on Windows, use the provided wrapper macro:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\run_all.ps1 -InputVolumeDir "C:\path\to\picai_volumes" -RealHoldoutDir "data\holdout_real"
```

Partial pipeline executions are also supported to skip redundant computation:

```powershell
# Skip data preprocessing
.\run_all.ps1 -SkipPrepare -RealHoldoutDir "data\holdout_real"

# Run evaluation and plotting only
.\run_all.ps1 -SkipPrepare -SkipTi -SkipLora -RealHoldoutDir "data\holdout_real"
```
