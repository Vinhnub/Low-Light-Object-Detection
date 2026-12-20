#!/usr/bin/env bash
set -e

# Evaluate a trained Pivot V2 or Champion A1 checkpoint on ExDark Test
# Usage: bash scripts/eval_model.sh ./weights/A1_hdr_stem/best_mAP50.pth
WEIGHTS="${1:-./weights/A1_hdr_stem/best_mAP50.pth}"
shift || true

python eval.py \
  --model yolov11s \
  --dataset exdark \
  --split test \
  --imgSize 640 \
  --weights "${WEIGHTS}" \
  "$@"
