# Low-Light Object Detection (LLOD) — Pivot V2 & Champion A1 (`Dung-V2-A1-LLOD`)

Nhánh mã nguồn hoàn chỉnh, sẵn sàng chạy huấn luyện & đánh giá cho 2 phiên bản tốt nhất trên kiến trúc **YOLOv11s** (tập dữ liệu **ExDark**):
- **Pivot V2 (`--llod_enhance True`)**: `1/4`-res DualRange-YCbCr Stem (`BatchNorm2d`) + cầu nối siêu nhẹ `pre_reduce (128→32) SPD-Conv P2→N3` + `DarkContrastGate` + `Staged Freeze` + `Frozen Backbone BN` + `Differential LR (0.15×)`.
- **🏆 Champion A1 (`--llod_enhance True --v3_hdr_stem True`)**: Bổ sung duy nhất **`+1` tham số giải tích `LocalHDRStem`** (*Soft-Knee Highlight Roll-Off* $\tau=0.60$ + *Local Weber Shadow Lift*, hội tụ tại `tanh(hdr_alpha) = +0.0815`).

---

## 1. Kết quả chuẩn COCO trên ExDark Test (`2,563` ảnh · `7,117` GT · `640×640` · Tesla T4)

| Mô hình | Params / GFLOPs | **mAP@50** | **mAP@75** | **mAP@50:95** | **ExtDark** | **AP_small** | **Recall@0.25** | **FP@0.25** | **F1@0.25** | **FPS (T4)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure Base (`YOLOv11s`) | `9.432M / 21.57` | `68.74%` | `47.46%` | `43.71%` | `67.66%` | `10.39%` | `66.19%` | `1,411` | `71.17%` | `69.98` |
| **Pivot V2 (`A0`)** | `9.564M / 22.33` | `74.27%` | `51.84%` | `47.57%` | `71.92%` | **`29.72%`** | `74.16%` | `2,370` | `71.49%` | `57.64` |
| **🏆 Champion A1 (`+v3_hdr_stem`)** | **`9.564M / 22.33`** | **`76.85%`** | **`55.30%`** | **`49.99%`** | **`74.64%`** | `25.86%` | **`74.62%`** | **`1,877`** | **`74.25%`** | **`60.31`** |

---

## 2. Cài đặt môi trường

```bash
# 1. Tạo môi trường Python 3.10
conda create -n llod python=3.10 -y
conda activate llod

# 2. Cài PyTorch phù hợp phiên bản CUDA của máy (ví dụ CUDA 12.1 / 12.4 / 12.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. Cài đầy đủ các thư viện cần thiết để chạy train / eval / visualize
pip install -r requirements.txt
```

---

## 3. Chuẩn bị dữ liệu ExDark

Đặt bộ dữ liệu theo cấu trúc sau (hoặc truyền đường dẫn qua `--data_train_exdark`, `--data_val_exdark`, `--data_test_exdark`, `--data_valgt_exdark`, `--data_testgt_exdark`):

```text
dataset/
└── ExDark/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    ├── labels/            # Nhãn YOLO chuẩn hóa (class xc yc w h) cho train/val/test
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels_raw/        # Nhãn GT gốc cho đánh giá COCO (measure.py)
        ├── val/
        └── test/
```

*(Nếu có dữ liệu ExDark gốc chưa chia tập, dùng `python tools/split_exdark.py`.)*

---

## 4. Lệnh huấn luyện & đánh giá nhanh

### A. Huấn luyện **Champion A1** (Khuyến nghị — `76.85% mAP@50`, `60.31 FPS`)

**Chạy 1 GPU (`train.py`):**
```bash
python train.py \
  --model yolov11s --dataset exdark --num_classes 12 --imgSize 640 \
  --batchSize 16 --nEpochs 40 --snapshots 10 --optimizer AdamW \
  --lr 1.5e-4 --lrf 0.01 --weight_decay 5e-4 \
  --freeze_epochs 8 --freeze_backbone_bn True \
  --unfreeze_warmup_epochs 6 --backbone_lr_mult 0.15 \
  --llod_enhance True --v3_hdr_stem True \
  --iou_type ciou --small_box_boost 0.20 \
  --gamma True --start_gamma 65 --end_gamma 135 --per_image_gamma True --mixup 0.05 \
  --save_folder ./weights/A1_hdr_stem/
```

**Chạy 2 GPU DDP (`train_ddp.py`, vd. Kaggle 2×T4):**
```bash
torchrun --nproc_per_node=2 train_ddp.py \
  --model yolov11s --dataset exdark --num_classes 12 --imgSize 640 \
  --batchSize 16 --nEpochs 40 --snapshots 10 --optimizer AdamW \
  --lr 1.5e-4 --lrf 0.01 --weight_decay 5e-4 \
  --freeze_epochs 8 --freeze_backbone_bn True \
  --unfreeze_warmup_epochs 6 --backbone_lr_mult 0.15 \
  --llod_enhance True --v3_hdr_stem True \
  --iou_type ciou --small_box_boost 0.20 \
  --gamma True --start_gamma 65 --end_gamma 135 --per_image_gamma True --mixup 0.05 \
  --save_folder ./weights/A1_hdr_stem/
```

### B. Huấn luyện **Pivot V2 (`A0`)** (`74.27% mAP@50`, `AP_small 29.72%`)

```bash
torchrun --nproc_per_node=2 train_ddp.py \
  --model yolov11s --dataset exdark --num_classes 12 --imgSize 640 \
  --batchSize 16 --nEpochs 80 --snapshots 10 --optimizer AdamW \
  --lr 1.5e-4 --lrf 0.01 --weight_decay 5e-4 \
  --freeze_epochs 10 --freeze_backbone_bn True \
  --unfreeze_warmup_epochs 10 --backbone_lr_mult 0.15 \
  --llod_enhance True --v3_hdr_stem False \
  --iou_type ciou --small_box_boost 0.20 \
  --gamma True --start_gamma 65 --end_gamma 135 --per_image_gamma True --mixup 0.05 \
  --save_folder ./weights/V2_fast_p2/
```

*(Hoặc dùng trực tiếp script dựng sẵn trong [`scripts/`](./scripts/) hoặc chạy trên Kaggle bằng [`notebooks/LLOD_Kaggle_V2_A1.ipynb`](./notebooks/LLOD_Kaggle_V2_A1.ipynb).)*

### C. Đánh giá, chẩn đoán bỏ sót & trực quan hóa Feature Map

```bash
# Đánh giá trên ExDark Test (tự động nhận cấu hình V2/A1 từ checkpoint)
python eval.py --model yolov11s --dataset exdark --split test --weights ./weights/A1_hdr_stem/best_mAP50.pth

# Chẩn đoán nguyên nhân gốc các ca bỏ sót (low_conf / NMS / P2->P3 drop / weak activation)
python tools/diagnose_miss_breakdown.py \
  --weights ./weights/A1_hdr_stem/best_mAP50.pth \
  --model yolov11s --split test --out_dir ./results/miss_diag_A1

# Trực quan hóa kim tự tháp đặc trưng Backbone (160 -> 80 -> 40 -> 20)
python tools/visualize_backbone_yolov11.py \
  --weights ./weights/A1_hdr_stem/best_mAP50.pth \
  --image ./dataset/ExDark/images/test/2015_02399.png \
  --out_dir ./results/backbone_vis
```

---

## 5. Cấu trúc báo cáo & log thực nghiệm (`experiment_logs/`)

- [`experiment_logs/V2_Fast_DualRange_P2Edge_LLOD/`](./experiment_logs/V2_Fast_DualRange_P2Edge_LLOD/) — Toàn bộ log, JSON chẩn đoán, biểu đồ và báo cáo **Pivot V2**.
- [`experiment_logs/V3_HDR_P2Fusion_LLOD/`](./experiment_logs/V3_HDR_P2Fusion_LLOD/) — Toàn bộ kết quả **Ablation 7 bước (`A1`–`A4`)**, chẩn đoán bỏ sót `miss_diagnosis/`, biểu đồ và báo cáo **Champion A1**.
- [`experiment_logs/Summary_Base_To_A1/`](./experiment_logs/Summary_Base_To_A1/) — Báo cáo tổng hợp từ Base → A1, kịch bản thuyết trình Slide 59–67 và trọn bộ 12 biểu đồ 300 DPI (`Fig01`–`Fig12`).
