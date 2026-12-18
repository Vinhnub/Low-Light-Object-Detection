# Báo Cáo Chẩn Đoán Toàn Diện Pure Base YOLOv11s trên ExDark & Lộ Trình Giải Pháp

> **Nguyên tắc thực nghiệm:** Toàn bộ phiên chạy sử dụng **100% mã nguồn nguyên bản** của nhánh `main` (`01cf8f8bc20a488e06d843a75a21d73ece91a0b8`) với **0 dòng chỉnh sửa** trong `Low-Light-Object-Detection` (`git status --short` sạch trước và sau khi chạy), chạy 100% tham số mặc định trong `data/options.py`.

---

## 1. Cấu Hình & Thông Số Phiên Chạy Pure Base

- **Nền tảng Kaggle:** 2× NVIDIA Tesla T4 (14.6 GB VRAM/GPU), PyTorch `2.11.0+cu130`, 4 CPU cores.
- **Lệnh chạy nguyên bản:**
  ```bash
  python -m torch.distributed.run --standalone --nproc_per_node=2 train_ddp.py \
    --model yolov11s --dataset exdark --batchSize 16 --nEpochs 80
  ```
- **Thời gian train 80 epochs:** `48.29 phút` (`exit_code=0`).
- **Tập dữ liệu ExDark:** `train=3,000` | `val=1,800` | `test=2,563` ảnh (`7,117` đối tượng GT trên tập Test).
- **Hyperparameters mặc định thực tế (`00_train_config_defaults.json`):**
  - `optimizer=Adam`, `lr=1e-4`, `lrf=0.001` (`eta_min=1e-7`), `momentum=0.937`, `weight_decay=5e-5`
  - `warmup_epochs=0` (`start_warmup=False`), `freeze_epochs=0`, `freeze_backbone_bn=False`
  - `cos_restart=True`, `amp=True`, `ema=True`, `pretrained=auto` (`493/499` tensors từ `yolo11s.pt`)
  - `iou_type=ciou`, `box_weight=7.5`, `dfl_weight=1.5`, `cls_weight=0.5`
  - `mosaic=1.0`, `mixup=0.0`, `gamma=False`, `hsv_v=0.4`, `degrees=0.0`, `shear=0.0`, `snapshots=10`
- **Hồ sơ mô hình Best Checkpoint (`best_mAP50.pth` tại Epoch 70):**
  - `Params`: **9.4324M** | `GFLOPs`: **21.5721** | `Latency`: **14.29 ms** | `Speed`: **69.98 FPS** (Tesla T4)
  - **ExDark Test (2,563 ảnh):** `mAP@50 = 68.74%` | `mAP@75 = 47.46%` | `mAP@50:95 = 43.71%` | `P = 79.81%` | `R = 62.21%` | `F1 = 69.92%`

---

## 2. Phân Tích Chi Tiết Từng Mốc Epoch (Ep 10 → Ep 80)

![Biểu đồ 1: Động lực huấn luyện Pure Base YOLOv11s 80 Epochs](charts/01_Training_Dynamics_80Epochs.png)

| Epoch | Total Loss (Box / DFL / Cls) | LR | Val mAP@50 | Test mAP@50 | Test mAP@75 | Test mAP@50:95 | Val−Test Gap | Stem Drift | Neck Drift | BN Mean Drift |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 3.3368 (1.166 / 1.213 / 0.958) | 9.69e-5 | 69.00% | 67.96% | 45.15% | 42.22% | +1.04 pp | 0.44% | 5.31% | 0.04310 |
| 20 | 3.0378 (1.086 / 1.151 / 0.801) | 8.67e-5 | 70.87% | 68.40% | 45.34% | 42.51% | +2.48 pp | 0.64% | 7.08% | 0.04965 |
| 30 | 2.8092 (1.006 / 1.103 / 0.701) | 7.10e-5 | 69.67% | 68.30% | 45.31% | 42.47% | +1.37 pp | 0.75% | 8.20% | 0.05242 |
| 40 | 2.6223 (0.929 / 1.067 / 0.626) | 5.20e-5 | 70.91% | 68.16% | 46.45% | 43.04% | +2.74 pp | 0.82% | 8.85% | 0.05184 |
| 50 | 2.4134 (0.845 / 1.028 / 0.540) | 3.28e-5 | 71.30% | 68.57% | 46.83% | 43.44% | +2.73 pp | 0.86% | 9.16% | 0.05149 |
| 60 | 2.3174 (0.803 / 1.009 / 0.506) | 1.61e-5 | 71.07% | **68.75%** | 46.83% | 43.42% | +2.32 pp | 0.88% | 9.27% | 0.05128 |
| **70** | 2.2739 (0.776 / 1.001 / 0.497) | 4.69e-6 | **71.91%** | 68.74% | **47.46%** | **43.71%** | **+3.17 pp** | 0.89% | 9.29% | 0.05075 |
| 80 | 2.2485 (0.772 / 0.996 / 0.481) | 1.40e-7 | 71.48% | 68.66% | 47.40% | 43.62% | +2.82 pp | 0.89% | 9.29% | 0.05070 |

### Những bất thường rút ra từ quỹ đạo 80 epochs:
1. **Backbone tầng nông "đóng băng ngầm":** Dù train tự do cả mạng (`freeze_epochs=0`), trọng số `Stem_L0` chỉ dịch **0.89%** và `P2_L1_2` chỉ dịch **1.94%** so với COCO sau 80 epochs (`Neck` cũng chỉ dịch **9.29%**). Nguyên nhân trực tiếp là `Adam(lr=1e-4)` không warmup cộng cosine decay sớm làm LR rơi xuống `1.61e-5` ở Ep 60 và `1.40e-7` ở Ep 80 — mô hình gần như ngừng học ở 20 epoch cuối (`Loss` Ep 60 → Ep 80 chỉ giảm `2.32 → 2.25`, `Test mAP@50` dậm chân tại `68.75% → 68.66%`).
2. **Test mAP@50 bão hòa cực sớm nhưng Val−Test Gap phình to gấp 3 lần:** Ngay từ **Epoch 20**, Test mAP@50 đã đạt `68.40%`, và từ Ep 20 → Ep 70 Test mAP@50 chỉ tăng vỏn vẹn **+0.34 pp** (`68.40% → 68.74%`), trong khi `Val` tăng từ `69.00% → 71.91%`, đẩy `Val − Test Gap` từ **+1.04 pp (Ep 10)** lên **+3.17 pp (Ep 70)**. Model đang fit nhẹ vào phân bố tập Val thay vì tổng quát hóa miền tối thật sự.
3. **Thống kê BatchNorm tụt nhẹ sau Ep 30:** `bb_bn_mean_abs_drift` tăng đến `0.05242` ở Ep 30 rồi lùi về `0.05070` tại Ep 80 mà không tái chuẩn hóa tốt dải sáng-tối của ExDark.

---

## 3. Phân Rã Hiệu Năng Theo Lớp, Độ Sáng, Kích Thước & Tín Hiệu Backbone

![Biểu đồ 2: Phân rã hiệu năng theo Lớp, Độ sáng, Kích thước & Tầng Backbone](charts/02_Performance_Breakdown_Class_Brightness_Scale.png)

1. **Đứt gãy nghiêm trọng theo kích thước (Scale Collapse):**
   - `large_ge96` (≥96² px, `n=4,872`): `mAP@50 = 74.62%` | `mAP@50:95 = 49.51%` | `Recall = 69.87%`
   - `medium_32_96` (32–96 px, `n=1,981`): `mAP@50 = 40.73%` (`-33.89 pp`) | `mAP@50:95 = 22.41%` | `Recall = 41.41%`
   - `small_lt32` (<32² px, `n=264`): **`mAP@50 = 10.39%` (`-64.23 pp`) | `mAP@50:95 = 5.25%` | `Recall = 8.62%`** (bỏ sót `204/264` GT). YOLOv11s mặc định không có đầu ra/nhánh truyền chi tiết từ P2 (`160×160`) kết hợp downsampling sớm làm vật thể nhỏ ở cảnh tối gần như mất tích.
2. **Suy giảm mạnh theo độ sáng toàn ảnh:**
   - `low_light` (`Y ≥ 0.20`, `n=510` ảnh): `mAP@50 = 72.42%` | `mAP@75 = 55.16%` | `mAP@50:95 = 49.51%`
   - `very_dark` (`0.10 ≤ Y < 0.20`, `n=895` ảnh): `mAP@50 = 68.27%` | `mAP@75 = 46.98%` | `mAP@50:95 = 43.49%`
   - `extreme_dark` (`Y < 0.10`, `n=1,158` ảnh): `mAP@50 = 67.66%` (`-4.76 pp`) | `mAP@75 = 45.03%` (`-10.13 pp`) | `mAP@50:95 = 42.02%` (`-7.50 pp`). Độ chính xác biên chặt (`mAP@75`) rơi nhanh hơn nhiều so với `mAP@50`.
3. **Suy giảm kích hoạt Backbone & tương phản Tiền cảnh/Nền (`L00..L10`):**
   - Trên 64 ảnh `extreme_dark` vs 64 ảnh `low_light`, năng lượng L2 ở hai tầng đầu tụt mạnh (**L00: `2.0262 vs 2.9092` (-30.4%)**, **L01: `1.8797 vs 2.7561` (-31.8%)**).
   - Nghiêm trọng hơn: tỷ số tương phản giữa vùng vật thể GT và nền (`fg_bg_ratio`) nằm phẳng ở **`1.0188 – 1.1023`** xuyên suốt từ `L00` đến `L10`. Backbone không biết dồn năng lượng vào tiền cảnh mà bị nhiễu nền hoặc vùng sáng chói lấn át.
4. **Hiệu năng phân hóa sâu theo 12 lớp (`04_best_checkpoint_full_diagnostics.json`):**
   - **Nhóm tốt:** `Bus` (`85.80%`), `Bicycle` (`77.97%`), `Car` (`76.63%`), `Dog` (`75.53%`), `People` (`74.40%`, nhưng đóng góp tới `671` FN do `n=2,235`).
   - **Nhóm trung bình-yếu:** `Boat` (`71.20%`), `Bottle` (`69.58%`), `Cat` (`68.78%`), `Cup` (`66.79%`).
   - **Nhóm sụp đổ:** `Chair` (`62.22%`, `R=53.53%`), `Motorbike` (`56.74%`, `R=52.48%`), và đặc biệt **`Table` (`39.22%`, `AP@50:95 = 22.77%`, `R = 36.66%`)**.

---

## 4. Phân Rã Lỗi TIDE, ROI Luminance, Ma Trận Nhầm Lẫn & Calibration

![Biểu đồ 3: Phân rã lỗi TIDE, ROI Luminance, Ma trận nhầm lẫn & Calibration](charts/03_Error_Taxonomy_Confusion_Calibration.png)

1. **False Negatives (`2,406` ca bỏ sót tại `conf ≥ 0.25`):**
   - **`completely_invisible`: 1,338 (55.6%)** — Hơn nửa số ca bỏ sót không hề có bất kỳ hộp dự đoán nào gần GT (`IoU < 0.10`), chứng minh tín hiệu vật thể đã tắt ngay từ các tầng trích xuất đặc trưng đầu vào.
   - **`mislocalized`: 569 (23.6%)** — Phát hiện đúng sự tồn tại của vật thể nhưng hộp lệch (`0.10 ≤ IoU < 0.50`).
   - **`low_conf_recovered`: 301 (12.5%)** — Có hộp khớp đúng `IoU ≥ 0.50` nhưng `conf` nằm trong `(0.05..0.25)` nên bị loại ngưỡng.
   - **`misclassified`: 198 (8.2%)** — Bắt đúng hộp `IoU ≥ 0.50` nhưng gán sai nhãn lớp.
2. **False Positives (`1,411` ca báo giả tại `conf ≥ 0.25`):**
   - Hai nguồn lớn nhất gần ngang nhau: **`Loc` = 488 (34.6%, mean conf = `0.5677`)** và **`Bkg` = 467 (33.1%, mean conf = `0.5280`)**, theo sau bởi **`Cls` = 254 (`0.6235`)**, **`Both` = 154 (`0.5515`)**, và **`Dup` = 48 (`0.4601`)**.
3. **Hiệu ứng chữ U theo độ sáng cục bộ ROI (`fn_by_roi_luminance`):**
   - Vùng cực tối `< 0.08` (`n=2,412` GT): Miss Rate **35.49%** (`856` FN).
   - Vùng trung bình `0.08–0.15` (`n=2,356` GT): Miss Rate thấp nhất **31.66%** (`746` FN); `0.15–0.25`: **32.30%**.
   - **Vùng sáng cục bộ `≥ 0.25` (`n=835` GT): Miss Rate nhảy vọt lên cao nhất `37.72%` (`315` FN)!** Lý do: các ROI nằm cạnh đèn pha, biển neon hoặc vùng phông sáng mạnh bị lóa HDR / mất tương phản cạnh khiến mạng bỏ sót hoặc báo giả `Bkg` lên vùng sáng.
4. **Các cặp nhầm lẫn lớn nhất trong Ma trận 13×13 (`top_class_confusions`):**
   - **`Dog ↔ Cat`: `67 + 57 = 124` ca đảo nhãn** (chiếm gần một nửa tổng lỗi `Cls`).
   - **`Dog → People`: 25**, **`Bicycle ↔ Motorbike`: `22 + 9 = 31`**, **`Chair ↔ Table`: `20 + 9 = 29`**, **`Bottle → Table`: 10**, **`Car → Bus`: 10**.
5. **Quét ngưỡng & Độ tin cậy (`ECE = 0.0516`):**
   - Ngưỡng `0.25` đạt `F1 = 71.17%` (`P=76.95%, R=66.19%`), trong khi **đỉnh F1 toàn cục nằm ở `conf = 0.40` (`71.47%`, `P=81.90%, R=63.40%`)**.
   - Đường cong Calibration lệch **dưới-tin cậy** rõ ở vùng `0.05–0.30` (ví dụ bin `0.0–0.1` có `mean_conf=0.0711` nhưng tỷ lệ TP thực đạt `17.14%` trên `1,056` hộp; bin `0.1–0.2` đạt `23.80%` vs `mean_conf=0.1447`), khớp trực tiếp với `301` ca `low_conf_recovered`.

---

## 5. Bằng Chứng Trực Quan: Ca Lỗi Nặng & Bản Đồ Đặc Trưng Backbone

![Biểu đồ 4: Bằng chứng trực quan ca lỗi và Backbone 160->20](charts/04_Visual_Failure_Cases_And_Backbone_Features.png)

- **`2015_02399` (`Y=0.157`, 26 GT → TP=2, FP=2, MISS=24):** Các biển quảng cáo neon rực rỡ (`SAMSUNG`, `SANYO`) chiếm trọn năng lượng L2 (`0.5755` ở L02, `0.2840` ở L04) và `C2PSA L10`, trong khi xe bus, ô tô và người đi bộ dưới đường tối gần như không tạo được đáp ứng trên feature map. Bản đồ sai khác `|B - A|` giữa Base (Ep 70) và COCO Pretrained (`auto`) chỉ đạt `Mean |Delta L2| = 0.0229 – 0.0410`!
- **`2015_06195` (`Y=0.204`, 20 GT → TP=1, FP=2, MISS=19):** Hàng xe `Motorbike` tối chồng lấn và nhóm `People` kích thước nhỏ trên nền tối/poster bị bỏ sót hàng loạt.
- **`2015_01855` (`Y=0.121`, 19 GT → TP=1, FP=3, MISS=18):** Bàn (`Table`) và hàng `Bottle`/`Cup` trong hầm tối lẫn nền gỗ bị bỏ sót 18/19 đối tượng.
- **`2015_01796` (lưu ý chất lượng nhãn ExDark):** Có hộp GT lớp `Bottle` bao trùm nguyên cả khay nhiều chai phía dưới, vừa gây `Loc FP` vừa làm phồng `FN` giả tạo; mọi cải tiến cần giữ cố định tập test & evaluator của repo để đảm bảo so sánh công bằng.

---

## 6. Lộ Trình Giải Pháp Ưu Tiên (P0 → P1 → P2)

![Biểu đồ 5: Ma trận Nguyên nhân gốc rễ -> Giải pháp kỹ thuật P0/P1/P2](charts/05_Root_Cause_To_Solutions_Roadmap.png)

### Giai đoạn P0 — Chuẩn hóa công thức huấn luyện Low-Light (0M Params bổ sung, làm trước)
- **Mục tiêu giải quyết:** `RC1` (`Stem` drift `0.89%`, `LR` tắt sớm, `Val−Test Gap` `+3.17 pp`, `301` FN conf yếu).
- **Hành động cụ thể:**
  1. Bật **LR Warmup + Staged Freeze** đã có sẵn trên `main` (`--warmup_epochs 3 --start_warmup --freeze_epochs 10 --freeze_backbone_bn --unfreeze_warmup_epochs 5`) để Head/Neck ổn định trước khi mở khóa Backbone, tránh làm nhiễu thống kê BatchNorm COCO trong các epoch đầu.
  2. Chuyển sang `--optimizer AdamW` với `--lr 3e-4` (hoặc `5e-4`) và `--lrf 0.01` để Backbone tầng nông (`Stem`, `P2`) thực sự thích nghi vượt ngưỡng 0.89% thay vì dừng học sau Ep 60.
  3. Bật **Random Gamma Illumination Augmentation** (`--gamma --start_gamma 50 --end_gamma 140`) và tắt Mosaic ở 10–15 epoch cuối (close-mosaic) giúp kéo gần phân bố sáng-tối và giảm `Val−Test Gap` xuống `< 2.0 pp`.

### Giai đoạn P1 — Cải tiến kiến trúc cho Low-Light, Small Objects & Foreground Contrast (Cốt lõi)
- **Mục tiêu giải quyết:** `RC2` (`Small <32px` AP@50 = `10.39%`), `RC3` (`L00/L01` tụt L2 `-30%..-32%`, `FG/BG = 1.05×`, `1,338` FN mù hoàn toàn, ROI chữ U ở `<0.08` và `≥0.25`), `RC4` (`Table 39.2%`, `Motorbike 56.7%`, `Dog↔Cat 124`).
- **Hành động cụ thể:**
  1. **Tách ánh sáng & cân bằng dải động đầu vào (YCbCr / Retinex-lite / IGEL Stem):** Khuếch đại phi tuyến vùng cực tối (`Y < 0.08`) đồng thời nén điểm chói (`Y ≥ 0.25`) trước khi đưa qua tầng tích chập đầu (`L00/L01`), xử lý trực tiếp hiện tượng chữ U (`35.49%` & `37.72%` Miss Rate).
  2. **Khôi phục chi tiết phân giải cao P2→P3 (Edge-Aware Skip / High-Pass Denoising / SPD):** Nối nhánh tăng cường biên có kiểm soát nhiễu từ tầng `P2 (160×160)` sang `P3 (80×80)` (thay vì thêm Head P2 nặng nề làm tụt FPS), cứu trực tiếp 264 vật thể `<32px` và 1,981 vật thể `32–96px`.
  3. **Tăng tương phản Tiền cảnh/Nền (Spatial-Channel Attention / YCDa trước cổng Neck P3–P5):** Nén nền/biển sáng gây xao nhãng (`467` Bkg FP) và nâng `FG/BG L2 Ratio` từ `1.02–1.10×` lên ngưỡng phân tách rõ ràng, đồng thời cải thiện phân biệt hình thái `Dog↔Cat` và `Bicycle↔Motorbike`.
  4. **Cân bằng lớp khó:** Tăng cường nhẹ `mixup=0.1` + Focal/Varifocal classification weighting cho các lớp yếu ít mẫu (`Table`, `Motorbike`, `Chair`).

### Giai đoạn P2 — Tối ưu Loss định vị & Tinh chỉnh suy luận (Chốt mAP@75 & F1)
- **Mục tiêu giải quyết:** `RC5` (`488 Loc FP`, `569 FN lệch vị trí`, `mAP@75 = 47.46%`, `ECE = 0.0516`).
- **Hành động cụ thể:**
  1. Thử nghiệm **WIoU / Shape-IoU** cho nhánh Box regression nhằm tập trung gradient vào các hộp chất lượng trung bình bị mờ biên trong bóng tối (`IoU 0.1–0.5`).
  2. Áp dụng **Temperature Scaling + Class-wise Thresholding / Soft-NMS** ở bước suy luận để kéo hồi `301` hộp `low_conf_recovered` mà không làm tăng `Bkg FP`, giữ tốc độ thực tế `≥ 55–65 FPS` trên Tesla T4.

---

## 7. Danh Mục Tệp Trích Xuất Trong `results_base/`

- Báo cáo & Bảng: [`00_BASE_DIAGNOSIS_AND_SOLUTIONS.md`](00_BASE_DIAGNOSIS_AND_SOLUTIONS.md), [`metrics2026-12-15-105529.md`](metrics2026-12-15-105529.md), [`02_epoch_losses_all80.csv`](02_epoch_losses_all80.csv), [`03_snapshot_trajectory_test.csv`](03_snapshot_trajectory_test.csv)
- JSON Chẩn đoán chi tiết: [`00_train_config_defaults.json`](00_train_config_defaults.json), [`04_best_checkpoint_full_diagnostics.json`](04_best_checkpoint_full_diagnostics.json), [`05_error_taxonomy_and_confusion.json`](05_error_taxonomy_and_confusion.json), [`06_weight_bn_activation_health.json`](06_weight_bn_activation_health.json), [`07_worst_failure_cases.json`](07_worst_failure_cases.json)
- 5 Biểu đồ phân tích 300-DPI: [`charts/`](charts/) (`01` .. `05`)
- Ảnh trực quan lỗi & Backbone: [`visual_failures/`](visual_failures/) (10 ảnh 3-panel) & [`backbone_features/`](backbone_features/) (3 ca × 4 bản đồ)
