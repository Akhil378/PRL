param(
    [string]$InputVolumeDir,
    [string]$RealHoldoutDir,
    [string]$ModelName = "runwayml/stable-diffusion-v1-5",
    [string]$DataRoot = "data",
    [string]$ExtractedDir = "data/extracted_slices",
    [string]$OutputsRoot = "outputs",
    [string]$ResultsDir = "results",
    [int]$SlicesPerVolume = 8,
    [double]$CentralFraction = 0.5,
    [int]$ImageSize = 512,
    [int]$EvalSamples = 200,
    [int]$Seed = 42,
    [switch]$SkipPrepare,
    [switch]$SkipTi,
    [switch]$SkipLora,
    [switch]$SkipEval,
    [switch]$SkipPlots,
    [switch]$UseFp16 = $true
)

$ErrorActionPreference = "Stop"

if (-not $SkipPrepare -and [string]::IsNullOrWhiteSpace($InputVolumeDir)) {
    throw "InputVolumeDir is required unless -SkipPrepare is set."
}

if (-not $SkipEval -and [string]::IsNullOrWhiteSpace($RealHoldoutDir)) {
    throw "RealHoldoutDir is required unless -SkipEval is set."
}

Write-Host "=== Medical Diffusion Pipeline (PowerShell) ==="
Write-Host "Model: $ModelName"
Write-Host "UseFp16: $UseFp16"

if (-not $SkipPrepare) {
    Write-Host "[1/5] Preparing data..."
    $prepArgs = @(
        "scripts/prepare_data.py",
        "--input_dir", "$InputVolumeDir",
        "--extracted_dir", "$ExtractedDir",
        "--subsets_dir", "$DataRoot",
        "--slices_per_volume", "$SlicesPerVolume",
        "--image_size", "$ImageSize",
        "--central_fraction", "$CentralFraction",
        "--subset_sizes", "100", "50", "25", "10",
        "--seed", "$Seed"
    )

    if (-not [string]::IsNullOrWhiteSpace($RealHoldoutDir)) {
        $prepArgs += @("--make_holdout", "--holdout_count", "$EvalSamples", "--holdout_dir", "$RealHoldoutDir")
    }

    & python @prepArgs

    if ($LASTEXITCODE -ne 0) {
        throw "Data preparation failed."
    }
}

if (-not $SkipTi) {
    Write-Host "[2/5] Running Textual Inversion..."
    & .\run_ti.ps1 `
        -ModelName "$ModelName" `
        -DataRoot "$DataRoot" `
        -OutputRoot (Join-Path $OutputsRoot "ti") `
        -LogRoot (Join-Path $OutputsRoot "logs/ti") `
        -Seed $Seed `
        -UseFp16:$UseFp16

    if ($LASTEXITCODE -ne 0) {
        Write-Warning "TI run returned non-zero exit code. Continuing..."
    }
}

if (-not $SkipLora) {
    Write-Host "[3/5] Running LoRA..."
    & .\run_lora.ps1 `
        -ModelName "$ModelName" `
        -DataRoot "$DataRoot" `
        -OutputRoot (Join-Path $OutputsRoot "lora") `
        -LogRoot (Join-Path $OutputsRoot "logs/lora") `
        -Seed $Seed `
        -UseFp16:$UseFp16

    if ($LASTEXITCODE -ne 0) {
        Write-Warning "LoRA run returned non-zero exit code. Continuing..."
    }
}

if (-not $SkipEval) {
    Write-Host "[4/5] Evaluating models (generation + FID)..."
    & python scripts/evaluate_models.py `
        --base_model "$ModelName" `
        --real_holdout_dir "$RealHoldoutDir" `
        --outputs_root "$OutputsRoot" `
        --results_dir "$ResultsDir" `
        --n_generate $EvalSamples `
        --seed $Seed `
        --image_size $ImageSize

    if ($LASTEXITCODE -ne 0) {
        throw "Evaluation failed."
    }
}

if (-not $SkipPlots) {
    Write-Host "[5/5] Generating plots and report table..."
    & python scripts/generate_plots.py `
        --metrics_csv (Join-Path $ResultsDir "metrics_summary.csv") `
        --results_dir "$ResultsDir" `
        --generated_root (Join-Path $ResultsDir "generated_samples")

    if ($LASTEXITCODE -ne 0) {
        throw "Plot generation failed."
    }
}

Write-Host "Pipeline completed."
Write-Host "Results:"
Write-Host "- $(Join-Path $ResultsDir "metrics_summary.csv")"
Write-Host "- $(Join-Path $ResultsDir "fid_comparison.pdf")"
Write-Host "- $(Join-Path $ResultsDir "qualitative_grid.png")"
Write-Host "- $(Join-Path $ResultsDir "latex_table_metrics.csv")"
