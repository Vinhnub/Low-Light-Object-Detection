# Báo cáo Tổng kết Cải tiến YOLOv11s cho Nhận diện Vật thể Thiếu sáng (ExDark)

- **Nhánh Git thực nghiệm:** `Dung-DualRange-P2Edge-LLOD` (tách từ `main@01cf8f8`)
- **Các commit kiến trúc chính:** `068af39` (Improved V1), `266d4e3` (Pivot V2 Fast + lưu log V1)
- **Môi trường chạy Kaggle:** `https://www.kaggle.com/code/dung1409/pure-base-main-80ep-diagnostics/edit` (`2× Tesla T4 DDP`, ExDark Train 3,000 / Val 1,800 / Test 2,563 ảnh với 7,117 GT, `conf_thres=0.001, iou_thres=0.6, max_det=300`)

---

## 1. Tóm tắt Điều hành & Kết luận Go / Pivot ("Có ổn hay không?")

| Tiêu chí Đánh giá | Pure Base (`main`, Ep 70) | Improved V1 (`068af39`, Ep 10) | **Pivot V2 (`266d4e3`, Ep 20 / Ep 60*)** | Chênh lệch (V2 vs Base) | Ngưỡng Gate | Kết luận |
|---|---:|---:|---:|---:|---:|---|
| **Test mAP@50 (%)** | 68.74% | 71.13% | **74.27%** *(Ep 50: 74.70%)* | **+5.53 pp** | >= 70.8% | **ĐẠT VƯỢT MỨC** |
| **Test mAP@75 (%)** | 47.46% | 49.14% | **51.84%** | **+4.38 pp** | — | **ĐẠT VƯỢT MỨC** |
| **Test mAP@50:95 (%)** | 43.71% | 44.97% | **47.57%** *(Ep 60: 48.11%)* | **+3.86 pp** | >= 45.8% | **ĐẠT VƯỢT MỨC** |
| **Precision / Recall / F1 (%)** | 79.81 / 62.21 / 69.92 | 74.69 / 64.18 / 69.04 | **77.20 / 66.71 / 71.57** | -2.61 / **+4.50** / **+1.65 pp** | — | Cân bằng tốt |
| **Vật thể nhỏ (`small_lt32`, mAP@50)** | 10.39% | 16.60% | **29.72%** | **+19.33 pp (~2.86×)** | Cải thiện rõ | **ĐỘT PHÁ** |
| **Ảnh Cực tối (`Y < 0.10`, mAP@50)** | 67.66% | 69.94% | **71.92%** | **+4.26 pp** | Cải thiện rõ | **ĐẠT** |
| **Tốc độ suy luận (Tesla T4 FP32)** | 69.98 FPS (14.29 ms) | 42.34 FPS (23.62 ms) | **57.64 FPS (17.35 ms)** | -12.34 FPS (+3.06 ms) | >= 50.0 FPS | **ĐẠT REAL-TIME** |
| **Tham số / GFLOPs@640** | 9.4324M / 21.57G | 9.6639M / 23.11G | **9.5640M / 22.33G** | +0.13M / +0.76G | Gọn nhẹ | **ỔN ĐỊNH** |
| **Thời gian Train (2× T4, 80 Ep)** | — | 82.44 phút | **52.28 phút** | **-30.16 phút (-36.6%)** | — | **NHANH HƠN** |

*\*Ghi chú minh bạch: Giao thức chuẩn chọn checkpoint theo `best_mAP50.pth` trên tập Validation (Ep 20 với V2: Val `78.86% / 50.61%`, Test `74.27% / 47.57%`). Riêng các mốc giữa/cuối quá trình train trên Test còn đạt cao hơn nữa (`epoch_50: 74.70% / 47.96%`, `epoch_60: 74.66% / 48.11%`, `epoch_70: 74.49% / 47.88%`, `Val-Test Gap = +1.83 pp`).*

### Trả lời trực tiếp: **Kết quả Pivot V2 có ổn không?**
- **RẤT ỔN ĐỂ CHỐT TRIỂN KHAI.** V1 ban đầu dù nâng được `mAP@50` lên `71.13%` nhưng **thất bại ở Go/Pivot Gate** (`mAP@50:95 = 44.97% < 45.8%`, tốc độ rớt xuống `42.34 FPS < 50 FPS`, và bị sập `-6.71 pp` ngay sau Epoch 10 khi mở khóa Backbone).
- Dựa trên chẩn đoán chính xác nguyên nhân ở V1, **Pivot V2 (`Fast DualRange-P2Edge + Backbone-Protected Fine-Tuning`) đã giải quyết dứt điểm cả 3 nút thắt**: vượt toàn bộ các ngưỡng Gate với biên an toàn lớn (`mAP@50 = 74.27%`, `mAP@50:95 = 47.57%`, `57.64 FPS`), triệt tiêu hoàn toàn hiện tượng sập Ep 10→20, giữ được tới **66.00 FPS** khi đo riêng forward thuần trên T4 (`57.64 FPS` full eval), và tăng gấp **2.86×** khả năng phát hiện vật thể nhỏ (`<32×32 px`).

---

## 2. Chuỗi Vấn đề Gốc → Giải pháp V1 → Tự kiểm chứng & Chuyển hướng Pivot V2

### 2.1. Năm nút thắt chẩn đoán từ Pure Base (`results_base/`)
1. **Sụt tín hiệu sớm `-30.4% / -31.8%` tại `L00–L01`** trên ảnh `extreme_dark` so với `low_light` và hiện tượng **đường cong U-miss theo độ sáng ROI** (bỏ sót `35.49%` ở vùng cực tối `<0.08` và `37.72%` ở vùng ánh sáng phức tạp/chói neon `>=0.25`).
2. **Đứt gãy vật thể nhỏ `<32×32 px`** (`10.39% mAP@50`, Recall chỉ `8.62%`) do Stem + Stride-4 làm mất chi tiết trước tầng P3 (`80×80`).
3. **2,406 False Negatives (@0.25)** với **1,338 ca `completely_invisible`** và phân ly foreground/background yếu (`fg/bg = 1.02–1.10×`).
4. **Suy giảm khả năng phân loại các lớp khó** (`Table 39.22%`, `Motorbike 56.74%`, `Chair 62.22%`, `Cup 66.79%`).
5. **Double-gamma & uint8 quantization** trong pipeline dữ liệu + mặc định `SGD lr=1e-4` chưa bảo vệ backbone đúng cách (`Val-Test Gap = +3.17 pp`).

### 2.2. Những gì đã làm ở Improved V1 (`068af39`) & Tại sao V1 chưa qua Gate
- **Code đã triển khai trong `Low-Light-Object-Detection`:**
  - [common.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/net/Yolov11/common.py) & [yolo.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/net/Yolov11/yolo.py): Bổ sung 3 module residual **khởi tạo bằng 0 (`zero-init identity`)** gắn nhãn `is_new_module=True`: `AdaptiveDualRangeYCbCrStem` (FP32 BT.601 Shadow-Log + Glare-Reinhard), `LosslessP2ToP3EdgeBridge` (SPD 2×2 + High-Pass Edge từ P2→N3), `DarkContrastGate` (trên P3/P4/P5 `model.16/19/22`).
  - [loss_utils.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/loss/loss_utils.py) & [losses.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/loss/losses.py): Thêm `wiou_loss` (WIoU-v3) và `small_box_boost`.
  - [dataset.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/data/dataset.py), [options.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/data/options.py), [utils.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/net/Yolov11/utils.py), [train_ddp.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/train_ddp.py), [train.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/train.py): Bỏ double-gamma CPU, chuyển `--per_image_gamma True` bằng float32 trên GPU, hỗ trợ `--backbone_lr_mult`, tắt đồng thời Mosaic & MixUp trong 15 epoch cuối, sửa lỗi `dist.destroy_process_group()` trước Rank-0 Final Test để tránh NCCL watchdog timeout.
- **3 lý do khiến V1 bị loại tại Go/Pivot Gate:**
  1. **Sập Ep 10→20 vì mở khóa Backbone quá gắt:** V1 dùng `AdamW lr=3e-4`, `backbone_lr_mult=0.5` (`1.5e-4`), `freeze_backbone_bn=False`. Tại Ep 10 (vừa unfreeze ở Ep 9), Backbone drift mới chỉ `0.0096` (`BN_m=0.0110`) và Test đạt `71.13%`; ngay đến Ep 20, `P5` drift nhảy vọt **6.2×** (`0.0592`) và `BN_m` nhảy **4.1×** (`0.0453`), đánh sập Test xuống `64.42% / 38.91%`. Neck drift quá đà (`0.2238`, gấp ~2× Base) gây tụt Precision `-5.12 pp` (`Bkg FP` tăng `467→670`).
  2. **`best_mAP50.pth` kẹt ở Ep 10:** Vì Val không vượt lại đỉnh Ep 10 (`74.47%`), trọng số tốt nhất chỉ được học 10 epoch → DFL chưa siết đủ chặt nên `mAP@50:95 = 44.97% < 45.8%`.
  3. **Nút thắt tốc độ (`42.34 FPS < 50`):** `avg_pool2d` kích thước `15×15` & `31×31` + `GroupNorm` chạy tại full `640×640` ở Stem và SPD `5×128 = 640` kênh ở `160×160` làm đội thêm `+9.33 ms/ảnh`.

### 2.3. Tái thiết kế trong Pivot V2 (`266d4e3`) & Cơ chế giải quyết triệt để
1. **Tăng tốc kiến trúc (`42.34 FPS → 57.64 FPS`, giảm `-30.16 phút` train):**
   - `AdaptiveDualRangeYCbCrStem` (`hidden_ch=12`): Chuyển tính toán `L_loc` (`5×5` & `9×9`), `y_dark`, `y_glare`, `y_struct` xuống **`1/4` độ phân giải (`160×160`)**, thay `GroupNorm` bằng **`BatchNorm2d`**, xuất 6 kênh `(gain, bias)` nội suy bilinear lên ảnh gốc với `zero-init`.
   - `LosslessP2ToP3EdgeBridge`: Bổ sung `pre_reduce` (`128 → 32` kênh) **trước** SPD 2×2 + High-Pass Edge (giảm **4×** GFLOPs/băng thông tại P2), bỏ spatial gate thừa.
   - `DarkContrastGate`: SE toàn cục nhẹ + Spatial gate 1 kênh từ độ lệch cục bộ `|x - avg_pool3(x)|`.
2. **Công thức Bảo vệ Backbone + Siết localization (`Test mAP@50:95: 43.71% → 47.57%`):**
   - Hạ `lr=1.5e-4`, giảm mạnh **`backbone_lr_mult=0.15`** (`lr_backbone = 2.25e-5`), giữ **`freeze_epochs=10`**, **`freeze_backbone_bn=True`** (khóa cố định `BN running stats` của COCO suốt 80 epochs → `BN_m drift = 0.00000`!), `unfreeze_warmup_epochs=10`, `weight_decay=2e-4`.
   - Chuyển về `--iou_type ciou`, `--cls_weight 0.5`, `--small_box_boost 0.20`, `--mixup 0.05`, gamma `[0.65, 1.35]` giúp vừa cứu vật nhỏ vừa phục hồi Precision (`74.69% → 77.20%`) và đẩy `mAP@75` lên `51.84%`.

---

## 3. Phân tích Dữ liệu Chi tiết: Pure Base vs Improved V1 vs Pivot V2

### 3.1. Theo Độ sáng Toàn ảnh, Kích thước Vật thể & Đường cong U-Miss ROI
![Brightness Scale ROI](charts/03_brightness_scale_roi_base_v1_v2.png)

| Nhóm đánh giá (ExDark Test) | Pure Base (`mAP@50` / `50:95`) | V1 (`mAP@50` / `50:95`) | **Pivot V2 (`mAP@50` / `50:95`)** | Mức cải thiện (V2 vs Base) |
|---|---:|---:|---:|---|
| **Cực tối** (`Y < 0.10`, 1,158 ảnh) | 67.66% / 42.02% | 69.94% / 43.51% | **71.92% / 44.68%** | **+4.26 / +2.66 pp** |
| **Rất tối** (`0.10–0.20`, 895 ảnh) | 68.27% / 43.49% | 71.28% / 45.24% | **74.20% / 48.05%** | **+5.93 / +4.55 pp** |
| **Thiếu sáng nhẹ** (`Y >= 0.20`, 510 ảnh) | 72.42% / 49.51% | 74.86% / 49.48% | **79.98% / 54.48%** | **+7.55 / +4.97 pp** |
| **Vật nhỏ** (`small_lt32`, `<32×32 px`) | 10.39% / 5.25% | 16.60% / 8.67% | **29.72% / 16.49%** | **+19.33 / +11.24 pp** *(R: 8.62%→37.18%)* |
| **Vật vừa** (`medium_32_96`, `32–96 px`) | 40.73% / 22.41% | 42.23% / 22.93% | **46.28% / 25.30%** | **+5.55 / +2.89 pp** |
| **Vật lớn** (`large_ge96`, `>=96 px`) | 74.62% / 49.51% | 76.53% / 50.62% | **79.29% / 53.30%** | **+4.68 / +3.79 pp** |
| **ROI Miss Rate (`< 0.08`)** | 35.49% | 32.30% | **26.99%** | **-8.50 pp** |
| **ROI Miss Rate (`0.08–0.15`)** | 31.66% | 27.08% | **23.64%** | **-8.02 pp** |
| **ROI Miss Rate (`0.15–0.25`)** | 32.30% | 30.98% | **25.96%** | **-6.34 pp** |
| **ROI Miss Rate (`>= 0.25` Chói/Phức tạp)** | 37.72% | 34.73% | **28.50%** | **-9.22 pp** |

### 3.2. Quỹ đạo Hội tụ (Epoch 10→80) & Bảo vệ Trọng số Backbone
![Trajectory and Drift](charts/02_trajectory_and_drift_base_v1_v2.png)

- **Chứng minh xóa bỏ cú sập Ep 10→20:**
  - V1 `Test mAP@50`: `71.13%` (Ep 10) → **`64.42%`** (Ep 20) → `69.30%` (Ep 80).
  - **V2 `Test mAP@50`:** `74.24%` (Ep 10) → **`74.27%`** (Ep 20) → `74.47%` (Ep 30) → **`74.70%`** (Ep 50) → **`74.66% / 48.11%`** (Ep 60) → `74.49% / 47.88%` (Ep 70, `Val-Test Gap = +1.83 pp`) → `74.48%` (Ep 80).
- **Chứng minh từ Weight & BN Drift (Ep 80):**
  - Pure Base: `P5 = 0.0860`, `Neck = 0.16+`, `BN_m = 0.0507`.
  - V1: `P5 = 0.1016`, `Neck = 0.2238`, `Head = 0.0981`, `BN_m = 0.0576`.
  - **Pivot V2:** `Stem = 0.0022`, `P2 = 0.0039`, `P5 = 0.0175`, `Neck = 0.1099`, `Head = 0.0617`, **`BN_m = 0.00000`**. Các module mới tăng trưởng mượt mà xuyên suốt 80 epoch (`stem.proj_l2: 0.0915 → 0.2321`, `p2_bridge.proj_l2: 0.4658 → 0.6410`, `res_gamma: 0.0031 → 0.0061`).

### 3.3. Hiệu năng 12 Lớp ExDark
![Per Class AP50 AP95](charts/04_per_class_ap50_ap95_base_v1_v2.png)

**11/12 lớp tăng rõ rệt ở cả `AP@50` lẫn `AP@50:95`:**
- **Tăng mạnh nhất:** `Table` **+13.95 pp** (`39.22% → 53.16%`, Recall `36.66% → 57.56%`), `Motorbike` **+8.68 pp** (`56.74% → 65.42%`), `Chair` **+7.41 pp** (`62.22% → 69.63%`), `Boat` **+7.24 pp** (`71.20% → 78.45%`), `Bicycle` **+6.71 pp** (`77.97% → 84.67%`), `People` **+6.67 pp** (`74.40% → 81.07%`), `Cup` **+6.29 pp** (`66.79% → 73.09%`), `Car` **+5.47 pp** (`76.63% → 82.09%`), `Dog` **+2.80 pp** (`75.53% → 78.33%`), `Bus` **+1.90 pp** (`85.80% → 87.70%`), `Bottle` **+1.70 pp** (`69.58% → 71.28%`).
- **Điểm trừ duy nhất cần ghi nhận trung thực:** Lớp `Cat` giảm `-2.50 pp` về `AP@50` (`68.78% → 66.28%`; cải thiện đáng kể so với V1 `63.47%` nhưng chưa vượt Base) do `Precision` của `Cat` giảm (`77.75% → 64.72%`), dù `Recall` thực tế tăng (`63.29% → 67.76%`).

### 3.4. Chẩn đoán TIDE, Sức khỏe Tín hiệu L00–L10 & Kiểm chứng Trực quan
![Overall KPIs](charts/01_overall_kpi_and_speed_base_v1_v2.png)
![TIDE Activation Visuals](charts/05_tide_errors_activation_and_visuals_base_v1_v2.png)

- **TIDE (@0.25):**
  - **True Positives** tăng từ `4,711` (Base) → `4,941` (V1) → **`5,278` (V2, +567 TP)**.
  - **False Negatives** giảm mạnh `2,406 → 2,176 → 1,839` (**-567 FN**), trong đó **`completely_invisible` giảm từ `1,338 → 705` (-633 ca, cắt giảm -47.3%)** và `mislocalized` giảm `569 → 484` (`-85`).
  - **Calibration (`ECE @>=0.05`):** Cải thiện rõ từ `0.0516` (Base) / `0.0554` (V1) xuống còn **`0.0322`** trên V2 (giảm `-37.6%` sai lệch xác suất).
  - **Trade-off còn lại:** Do độ nhạy tăng mạnh trong vùng tối, `Bkg FP @0.25` tăng (`467 → 949`) kéo theo tổng `FP @0.25` (nên khuyến nghị dùng ngưỡng vận hành thực tế `conf = 0.30–0.35` nếu ứng dụng ưu tiên Precision thay vì Recall).
- **Sức khỏe Đặc trưng Backbone (64 ảnh Dark vs Light):** Độ sụt biên độ kích hoạt ở tầng đầu giảm mạnh tại `L00` (`-30.35% → -20.97%`), `L01` (`-31.80% → -19.72%`), `L02` (`-14.19% → -8.89%`), `L03` (`-3.03% → +1.23%`).
- **Kiểm chứng ảnh thực tế (trên cùng ảnh gốc ExDark Test):**
  - `2015_02399` (giao lộ đêm chói biển quảng cáo + bóng tối sâu): Base `TP=2, FP=2, MISS=24` → Pivot V2 **`TP=7, FP=0, MISS=19`**.
  - `2015_03539` (mèo cực tối `Y=0.003` chỉ lộ mắt): Base `TP=0, FP=2, MISS=1` → Pivot V2 **`TP=1, FP=1, MISS=0`**.
  - `2015_06195` (xe máy trong garage thiếu sáng): Base `TP=1, FP=2, MISS=19` → Pivot V2 **`TP=3, FP=1, MISS=17`**.
  - Ca hạn chế điển hình (`2015_03529`, `Y=0.004`): V2 bắt nhầm thêm `FP:People 0.30` / `FP:Bottle 0.36` ở vùng nhiễu hạt ISO cao, phản ánh đúng phân tích trade-off `Bkg FP` & lớp `Cat` ở trên.

---

## 4. Hướng Phát triển Tiếp theo & Tệp Tham chiếu

- **Nếu muốn nâng thêm `Precision` & `Cat` ở V3 (không bắt buộc vì V2 đã qua mọi Gate):** Áp dụng Hard-Negative / Background Suppression hoặc Confidence Focal Weighting nhẹ cho vùng nền tối, và dùng `conf_thres=0.30` khi suy luận triển khai thực tế.
- **Tệp dữ liệu & biểu đồ:**
  - Thư mục V2 đầy đủ: [results_improved_v2](file:///D:/Fall%2026/LLOD/results_improved_v2)
  - Báo cáo chẩn đoán Base gốc: [00_BASE_DIAGNOSIS_AND_SOLUTIONS.md](file:///D:/Fall%2026/LLOD/results_base/00_BASE_DIAGNOSIS_AND_SOLUTIONS.md)
  - Log lưu trữ trong Git: [V1 Logs](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/experiment_logs/V1_DualRange_P2Edge_LLOD) và [V2 Logs](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/experiment_logs/V2_Fast_DualRange_P2Edge_LLOD)
