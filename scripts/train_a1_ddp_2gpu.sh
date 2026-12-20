#!/usr/bin/env bash
set -e

# Champion A1 (+v3_hdr_stem) — 2-GPU DDP (e.g. Kaggle 2xT4)
torchrun --nproc_per_node=2 train_ddp.py \
  --model yolov11s --dataset exdark --num_classes 12 --imgSize 640 \
  --batchSize 16 --nEpochs 40 --snapshots 10 --optimizer AdamW \
  --lr 1.5e-4 --lrf 0.01 --weight_decay 5e-4 \
  --freeze_epochs 8 --freeze_backbone_bn True \
  --unfreeze_warmup_epochs 6 --backbone_lr_mult 0.15 \
  --llod_enhance True --v3_hdr_stem True \
  --iou_type ciou --small_box_boost 0.20 \
  --gamma True --start_gamma 65 --end_gamma 135 --per_image_gamma True --mixup 0.05 \
  --save_folder ./weights/A1_hdr_stem/ \
  "$@"
