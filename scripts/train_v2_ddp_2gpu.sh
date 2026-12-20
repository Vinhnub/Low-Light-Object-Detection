#!/usr/bin/env bash
set -e

# Pivot V2 (Fast DualRange + Pre-Reduce SPD P2->N3) — 2-GPU DDP
torchrun --nproc_per_node=2 train_ddp.py \
  --model yolov11s --dataset exdark --num_classes 12 --imgSize 640 \
  --batchSize 16 --nEpochs 80 --snapshots 10 --optimizer AdamW \
  --lr 1.5e-4 --lrf 0.01 --weight_decay 5e-4 \
  --freeze_epochs 10 --freeze_backbone_bn True \
  --unfreeze_warmup_epochs 10 --backbone_lr_mult 0.15 \
  --llod_enhance True --v3_hdr_stem False \
  --iou_type ciou --small_box_boost 0.20 \
  --gamma True --start_gamma 65 --end_gamma 135 --per_image_gamma True --mixup 0.05 \
  --save_folder ./weights/V2_fast_p2/ \
  "$@"
