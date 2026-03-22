param(
    [string]$ModelName = "runwayml/stable-diffusion-v1-5",
    [string]$DataRoot = "data",
    [string]$OutputRoot = "outputs/lora",
    [string]$LogRoot = "outputs/logs/lora",
    [int]$Seed = 42,
    [bool]$UseFp16 = $true,
    [bool]$Use8BitAdam = $true,
    [bool]$UseGradientCheckpointing = $true,
    [bool]$UseXformers = $true
)

$ErrorActionPreference = "Stop"
$subsetSizes = @(100, 50, 25, 10)

New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null

$xformersInstalled = $false
if ($UseXformers) {
    & python -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('xformers') else 1)"
    $xformersInstalled = ($LASTEXITCODE -eq 0)
    if (-not $xformersInstalled) {
        Write-Warning "xformers requested but not installed. Continuing without xformers."
    }
}

function Start-VramMonitor {
    param([string]$TraceFile)

    return Start-Job -ScriptBlock {
        param($Path)
        while ($true) {
            try {
                $vals = nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
                if ($vals) {
                    $max = ($vals | ForEach-Object { [int]($_.Trim()) } | Measure-Object -Maximum).Maximum
                    Add-Content -Path $Path -Value $max
                }
            } catch {
            }
            Start-Sleep -Seconds 5
        }
    } -ArgumentList $TraceFile
}

foreach ($n in $subsetSizes) {
    $trainDir = Join-Path $DataRoot "train_$n"
    $outDir = Join-Path $OutputRoot "n$n"
    $logDir = Join-Path $LogRoot "n$n"
    $vramTrace = Join-Path $logDir "vram_trace_mb.txt"
    $metricsJson = Join-Path $logDir "run_metrics.json"

    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null

    if (-not (Test-Path $trainDir)) {
        Write-Host "Skipping N=$n : missing $trainDir"
        continue
    }

    & python -c "from pathlib import Path; import json, sys; d=Path(sys.argv[1]); cap=sys.argv[2]; exts={'.png','.jpg','.jpeg','.bmp','.webp'}; imgs=sorted([p.name for p in d.iterdir() if p.suffix.lower() in exts]); (d/'metadata.jsonl').write_text('\n'.join(json.dumps({'file_name':name,'text':cap}) for name in imgs), encoding='utf-8')" "$trainDir" "A prostate MRI image"

    Write-Host "Running LoRA for N=$n"
    $start = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()

    $job = Start-VramMonitor -TraceFile $vramTrace

    $args = @(
        "launch",
        "train_text_to_image_lora.py",
        "--pretrained_model_name_or_path=$ModelName",
        "--train_data_dir=$trainDir",
        "--output_dir=$outDir",
        "--caption_column=text",
        "--resolution=512",
        "--train_batch_size=1",
        "--gradient_accumulation_steps=4",
        "--max_train_steps=1500",
        "--learning_rate=1e-4",
        "--rank=8",
        "--seed=$Seed"
    )

    if ($UseFp16) {
        $args += "--mixed_precision=fp16"
    }
    if ($Use8BitAdam) {
        $args += "--use_8bit_adam"
    }
    if ($UseGradientCheckpointing) {
        $args += "--gradient_checkpointing"
    }
    if ($UseXformers -and $xformersInstalled) {
        $args += "--enable_xformers_memory_efficient_attention"
    }

    & accelerate @args
    $exitCode = $LASTEXITCODE

    Stop-Job $job -ErrorAction SilentlyContinue | Out-Null
    Remove-Job $job -Force -ErrorAction SilentlyContinue | Out-Null

    $end = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    $durationSec = $end - $start

    $peakVramMb = 0
    if (Test-Path $vramTrace) {
        $numbers = Get-Content $vramTrace | Where-Object { $_ -match '^\d+$' } | ForEach-Object { [int]$_ }
        if ($numbers.Count -gt 0) {
            $peakVramMb = ($numbers | Measure-Object -Maximum).Maximum
        }
    }

    $payload = [ordered]@{
        method = "LoRA"
        n_images = $n
        exit_code = $exitCode
        start_unix = $start
        end_unix = $end
        duration_seconds = $durationSec
        peak_vram_mb = $peakVramMb
        model_name = $ModelName
        output_dir = $outDir
    }

    $payload | ConvertTo-Json -Depth 4 | Set-Content -Path $metricsJson -Encoding UTF8

    if ($exitCode -ne 0) {
        Write-Warning "LoRA training failed for N=$n (exit code $exitCode)"
    }
}

Write-Host "LoRA runs complete."
