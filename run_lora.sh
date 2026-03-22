#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="${MODEL_NAME:-runwayml/stable-diffusion-v1-5}"
SUBSET_SIZES=(100 50 25 10)
DATA_ROOT="${DATA_ROOT:-data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/lora}"
LOG_ROOT="${LOG_ROOT:-outputs/logs/lora}"
SEED="${SEED:-42}"
USE_8BIT_ADAM="${USE_8BIT_ADAM:-1}"
USE_GRADIENT_CHECKPOINTING="${USE_GRADIENT_CHECKPOINTING:-1}"
USE_XFORMERS="${USE_XFORMERS:-1}"

mkdir -p "$OUTPUT_ROOT" "$LOG_ROOT"

XFORMERS_INSTALLED=0
if [[ "$USE_XFORMERS" == "1" ]]; then
  if python -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('xformers') else 1)"; then
    XFORMERS_INSTALLED=1
  else
    echo "Warning: xformers requested but not installed. Continuing without xformers."
  fi
fi

monitor_vram() {
  local out_file="$1"
  while true; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
      | awk 'BEGIN {max=0} {if ($1>max) max=$1} END {print max+0}' >> "$out_file"
    sleep 5
  done
}

for N in "${SUBSET_SIZES[@]}"; do
  TRAIN_DIR="$DATA_ROOT/train_${N}"
  OUT_DIR="$OUTPUT_ROOT/n${N}"
  LOG_DIR="$LOG_ROOT/n${N}"
  VRAM_TRACE="$LOG_DIR/vram_trace_mb.txt"
  METADATA_JSON="$LOG_DIR/run_metrics.json"

  mkdir -p "$OUT_DIR" "$LOG_DIR"

  if [[ ! -d "$TRAIN_DIR" ]]; then
    echo "Skipping N=${N}: missing $TRAIN_DIR"
    continue
  fi

  python -c "from pathlib import Path; import json, sys; d=Path(sys.argv[1]); cap=sys.argv[2]; exts={'.png','.jpg','.jpeg','.bmp','.webp'}; imgs=sorted([p.name for p in d.iterdir() if p.suffix.lower() in exts]); (d/'metadata.jsonl').write_text('\n'.join(json.dumps({'file_name':name,'text':cap}) for name in imgs), encoding='utf-8')" "$TRAIN_DIR" "A prostate MRI image"

  echo "Running LoRA for N=${N}"
  START_TS=$(date +%s)

  monitor_vram "$VRAM_TRACE" &
  MON_PID=$!

  set +e
  accelerate launch train_text_to_image_lora.py \
    --pretrained_model_name_or_path="$MODEL_NAME" \
    --train_data_dir="$TRAIN_DIR" \
    --output_dir="$OUT_DIR" \
    --caption_column=text \
    --resolution=512 \
    --train_batch_size=1 \
    --gradient_accumulation_steps=4 \
    --max_train_steps=1500 \
    --learning_rate=1e-4 \
    --rank=8 \
    --seed="$SEED" \
    --mixed_precision=fp16 \
    $([[ "$USE_8BIT_ADAM" == "1" ]] && echo "--use_8bit_adam") \
    $([[ "$USE_GRADIENT_CHECKPOINTING" == "1" ]] && echo "--gradient_checkpointing") \
    $([[ "$USE_XFORMERS" == "1" && "$XFORMERS_INSTALLED" == "1" ]] && echo "--enable_xformers_memory_efficient_attention")
  EXIT_CODE=$?
  set -e

  kill "$MON_PID" >/dev/null 2>&1 || true

  END_TS=$(date +%s)
  DURATION_SEC=$((END_TS - START_TS))
  MAX_VRAM_MB=0
  if [[ -f "$VRAM_TRACE" ]]; then
    MAX_VRAM_MB=$(awk 'BEGIN {max=0} {if ($1>max) max=$1} END {print max+0}' "$VRAM_TRACE")
  fi

  cat > "$METADATA_JSON" <<EOF
{
  "method": "LoRA",
  "n_images": ${N},
  "exit_code": ${EXIT_CODE},
  "start_unix": ${START_TS},
  "end_unix": ${END_TS},
  "duration_seconds": ${DURATION_SEC},
  "peak_vram_mb": ${MAX_VRAM_MB},
  "model_name": "${MODEL_NAME}",
  "output_dir": "${OUT_DIR}"
}
EOF

  if [[ ${EXIT_CODE} -ne 0 ]]; then
    echo "LoRA training failed for N=${N} (exit code ${EXIT_CODE})"
  fi
done

echo "LoRA runs complete."
