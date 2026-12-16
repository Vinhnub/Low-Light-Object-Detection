# Báo Cáo Thiết Kế Kỹ Thuật & Kế Hoạch Ablation — LLOD YOLOv11s V3 (`Dung-V3-HDR-P2Fusion-LLOD`)

> **Trạng thái mã nguồn:** Đã triển khai đầy đủ trên nhánh Git mới `Dung-V3-HDR-P2Fusion-LLOD` (commit `faeaa0d`, tách sạch từ `Dung-DualRange-P2Edge-LLOD` @ `11eeea9`, giữ nguyên `main` @ `01cf8f8`).  
> **Nền tảng tham chiếu (`A0 = Pivot V2`):** `Test mAP@50 = 74.27%` (Ep 50 đạt `74.70%`), `mAP@75 = 51.84%`, `mAP@50:95 = 47.57%` (Ep 60 đạt `48.11%`), `AP_small (<32²) = 29.72%`, `Precision = 77.20%`, `Recall = 66.71%` (`@conf=0.40`), `Recall@0.25 = 74.16%`, `FP@0.25 = 2,370`, `57.64 FPS` (`17.35 ms`), `9.5640M Params`, `22.3302 GFLOPs`.

---

## 1. Chẩn Đoán Trước Khi Sửa (Pre-Fix Miss Root-Cause Diagnosis)

### 1.1. Bằng chứng định lượng hiện có từ Pivot V2 trên tập ExDark Test (`2,563` ảnh, `7,117` GT)
Trước khi viết thêm tham số kiến trúc, kiểm tra lại phân bố sai số của `Pivot V2` (`results_improved_v2/04_best_checkpoint_full_diagnostics.json`, `05_error_taxonomy_and_confusion.json`, `07_worst_failure_cases.json`) cho thấy 4 sự thật nền tảng:

1. **Tín hiệu Under-Confident ở vùng tối & vật thể nhỏ là có thật và rất lớn:**
   - Trong toàn tập Test (`7,117` GT), ở ngưỡng triển khai `conf = 0.25`: `TP = 5,278`, `FP = 2,370`, `MISS (FN) = 1,839` (`R = 74.16%`, `P = 69.01%`, `F1 = 71.49%`).
   - Khi hạ ngưỡng từ `0.25 -> 0.10`: có thêm **`+502 TP`** được cứu (`TP: 5,278 -> 5,780`); hạ xuống `0.05`: cứu thêm **`+761 TP`** (`41.4%` tổng số ca `MISS` thực chất **đã có box đúng lớp, đúng vị trí `IoU >= 0.50`** nhưng bị rớt vì `conf ∈ [0.05, 0.25)`!).
   - Đặc biệt trên nhóm vật thể nhỏ (`small_lt32`, `264` GT): ngưỡng tối ưu F1 của V2 rơi xuống tận **`best_conf_threshold = 0.09`** (trong khi toàn cục là `0.40`), chứng tỏ head phân loại bị kéo điểm quá mạnh ở vùng nhỏ & tối.
   - Đường cong hiệu chuẩn (`calibration`): `ECE = 0.0322`, nhưng tại bin `conf ∈ [0.7, 0.9]` độ chính xác thực tế vượt confidence tới **`+8 pp`** (mô hình quá bảo thủ).

2. **Điểm nghẽn vật thể nhỏ ở `L04 (80×80, P3/8)` trên 2 ca khó chuẩn mực:**
   - `2015_01796` (nhiều chai nhỏ xếp dày, `GT = 29`): V2 đạt `TP = 11`, `FP = 4` (`Loc: 4`), `MISS = 18` — gồm `6` ca có box `low_conf < 0.25`, `5` ca `mislocalized (0.1 <= IoU < 0.5)`, `7` ca `completely_invisible`. Năng lượng L2 giảm mạnh từ `L02 (160×160) = 0.6363` xuống đáy toàn backbone tại `L04 (80×80) = 0.2866` (`-55%`).
   - `2015_02399` (phố đêm HDR, `GT = 26`): V2 đạt `TP = 7`, `FP = 0`, `MISS = 19` — gồm `3` ca `low_conf < 0.25` và `16` ca chưa có box `>= 0.05` (trong đó có các box crowd `People` ôm cả đám đông và xe/người rất nhỏ ở rìa tối). Năng lượng L2 sụt từ `L02 = 0.5703` xuống `L04 = 0.2803` (`-51%`), trong khi biển LED sáng gây gai biên độ `Max = 61.68` ở `L00`, `66.62` ở `L01`, và `10.86` ở `L02`.

### 1.2. Công cụ chẩn đoán nhanh trước khi sửa: `tools/diagnose_miss_breakdown.py`
Để phân tách dứt khoát 19 ca `MISS` của `2015_02399`, 18 ca `MISS` của `2015_01796`, và toàn bộ tập `Val (1,800 ảnh)` / `Test (2,563 ảnh)` **trước và sau khi sửa**, chúng tôi đã xây dựng công cụ độc lập [diagnose_miss_breakdown.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/tools/diagnose_miss_breakdown.py) chạy chỉ trong `~18 giây` trên GPU T4:

- **Bước 1 — Chặn trực tiếp tensor Raw Pre-NMS (`[B, 4+12, 8400]`):** Decode toàn bộ anchor có `max_cls_conf >= 0.05` **trước khi gọi `non_max_suppression`** và ánh xạ về tọa độ ảnh gốc.
- **Bước 2 — Quét NMS IoU & Confidence Sweep:** Chạy song song `NMS IoU ∈ {0.60, 0.65, 0.70}` tại `conf = 0.25` và `conf ∈ {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40}` tại `NMS IoU = 0.60`.
- **Bước 3 — Gắn Forward Hook tại `L02 (160×160, P2)` và `L04 (80×80, P3)`:** Tính bản đồ năng lượng L2 chuẩn hóa (`rel_energy = mean_ROI / mean_map`) cho đúng vùng tọa độ từng GT box bị sót.
- **Bước 4 — Phân loại từng ca `MISS` theo thứ tự ưu tiên tuyệt đối (mutually exclusive):**
  | Nhóm | Nhãn kỹ thuật | Tiêu chí định lượng | Ý nghĩa hành động |
  |---|---|---|---|
  | **(a)** | `low_conf_0.05_0.25` | Có box cùng lớp `IoU >= 0.50` với `0.05 <= conf < 0.25` (chia 3 bin `[0.15, 0.25)`, `[0.10, 0.15)`, `[0.05, 0.10)`) | Chữa trực tiếp bằng **Loss Calibration (`--v3_dark_vfl`)** |
  | **(b)** | `suppressed_by_nms` | Có anchor Raw Pre-NMS cùng lớp `conf >= 0.25, IoU >= 0.50` nhưng biến mất sau `NMS@0.60` (kèm cờ `recovered_by_nms_0.70`) | Xác định có cần nới `NMS IoU` hoặc cải thiện tách vật thể dày ở `P2->P3` hay không |
  | **(c1)** | `mislocalized_or_misclassified` | Có dự đoán `conf >= 0.15` nhưng lệch `0.15 <= IoU < 0.50` hoặc nhầm lớp tại `IoU >= 0.50` | Lỗi biên box / nhầm ngữ nghĩa ở vật thể chồng lấp (`2015_01796`) |
  | **(c2)** | `active_p2_lost_at_p3` | Không có box `>= 0.05`, nhưng `L02_rel >= 1.05` trong khi `L04_rel < 0.85 * L02_rel` (hoặc `< 0.90`) | **Bằng chứng trực tiếp** tín hiệu có ở `P2` nhưng chết qua bước downsample xuống `L04` → chữa bằng **Backbone `P2 -> L04` Bridge** |
  | **(c3)** | `weak_p2_p3_activation` | Không có box `>= 0.05` và kích hoạt yếu ở cả `L02` lẫn `L04` | Vùng tối gắt/chói LED hoặc đối tượng quá mờ → chữa bằng **HDR Stem** (và gắn cờ `is_crowd_gt` nếu `area_norm > 20%` để tránh ép model chase crowd box nhiễu) |

---

## 2. Thiết Kế Cải Tiến Lên `V3` (Gọn, Ít Tăng FLOPs, Tương Thích 100% YOLOv11s COCO)

Mọi thay đổi V3 đều tuân thủ 3 nguyên tắc vàng đã giúp V2 đại thắng:
1. **Zero-Init Residual Identity (`max_abs_diff < 1e-5` ở Step 0):** 100% trọng số COCO YOLOv11s nạp nguyên vẹn, không gây sốc gradient ở giai đoạn warm-up.
2. **Tách biệt từng cờ CLI (`--v3_hdr_stem`, `--v3_p2_backbone_bridge`, `--v3_dark_vfl`):** Cho phép chạy ablation sạch từng thành phần mà vẫn giữ 100% tương thích ngược với checkpoint Base/V1/V2.
3. **Bảo toàn tốc độ thực tế (`>= 50 FPS` trên Tesla T4) & công thức huấn luyện V2:** Giữ nguyên `lr=1.5e-4`, `backbone_lr_mult=0.15`, `freeze_epochs=10`, `freeze_backbone_bn=True`, `unfreeze_warmup_epochs=10`, `CIoU`, `cls_weight=0.5`, `small_box_boost=0.20`, `gamma [65, 135]`, `mixup=0.05`, `snapshots=5`.

### 2.1. Thành phần 1 — HDR Night Stem: Soft-Knee Highlight Roll-Off + Local Weber Shadow Lift (`--v3_hdr_stem`)
- **Vị trí:** Bên trong `AdaptiveDualRangeYCbCrStem` tại [common.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/net/Yolov11/common.py#L837-L920).
- **Vấn đề giải quyết:** Ở V2, `AdaptiveDualRangeYCbCrStem` chỉ tạo nhánh `gain/bias` ở độ phân giải `1/4` nên tại các rìa sáng-tối cực gắt (biển LED cạnh người đi bộ tối trong `2015_02399`), giá trị pixel sáng bão hòa vẫn tạo gai `Max = 61.68` (`L00`) và `66.62` (`L01`), át biên vật thể ở rìa tối.
- **Công thức giải tích FP32 gọn nhẹ (chỉ thêm `+1` tham số học `hdr_alpha`, chi phí `< 0.02 GFLOPs`):**
  1. **Nén đỉnh chói Soft-Knee (trên ngưỡng $\tau = 0.60$):**
     $$Y_{\text{comp}} = \begin{cases} \tau + 0.60(1 - \tau)\tanh\!\left(\dfrac{Y - \tau}{1 - \tau + 10^{-4}}\right), & Y > \tau \\ Y, & Y \le \tau \end{cases}$$
     → Pixel biển LED bão hòa ($Y = 1.0$) bị ép mềm xuống `0.783` (`-22%`) mà không làm vỡ độ tương phản trung bình.
  2. **Kéo nổi biên vùng tối theo trường sáng cục bộ mượt $L_{\text{full}}$ (tái sử dụng bản đồ `l_loc` `1/4`-res nội suy bilinear, tuyệt đối không gây halo):**
     $$\gamma_{\text{loc}} = 1.0 - 0.48\,(1 - L_{\text{full}})^2, \qquad Y_{\text{hdr}} = \text{clip}(Y_{\text{comp}}, 10^{-5}, 1.0)^{\gamma_{\text{loc}}}$$
     $$s = \text{clip}\!\left(\frac{Y_{\text{hdr}}}{Y + 10^{-3}},\; 0.45,\; 2.60\right), \qquad X_{\text{hdr}} = \text{clip}(X \cdot s,\; 0, 1)$$
     → Vật thể ở rìa tối ($Y = 0.04, L = 0.05$) được nâng độ tương phản tối đa `2.60×`, trong khi vùng nền đen nhiễu ISO ($Y = 0.001$) chỉ lên `0.0026` (không khuếch đại nhiễu hạt!).
  3. **Trộn dư Zero-Init có gradient bậc 1 ngay từ Step 0:**
     $$X_{\text{base}} = X + \tanh(\alpha_{\text{hdr}})\,(X_{\text{hdr}} - X), \qquad \alpha_{\text{hdr}}^{(0)} = 0$$
     Đặt trong nhóm `neck_head` (`lr = 1.5e-4`, không weight decay) để hội tụ ngay trong 10 epoch freeze backbone.

### 2.2. Thành phần 2 — Dual-Point `P2 (160×160) -> L04 (80×80)` Energy Bridge + Wider Neck Bridge (`--v3_p2_backbone_bridge`)
- **Tại sao KHÔNG thêm Detect Head thứ 4 (`P2 160×160`)?**
  Thêm đầu phát hiện `P2 (160×160)` làm số lượng anchor tăng gấp **4 lần** (`8,400 -> 34,000`), kéo tụt tốc độ Tesla T4 từ `57.6 FPS` xuống `~34 FPS` (vi phạm ràng buộc gọn/thời gian thực), tăng gấp đôi thời gian train & NMS, và tạo ra lượng lớn `Bkg FP` trên nền nhiễu ISO tối.
- **Giải pháp V3 (`BackboneP2ToP3EnergyBridge` gắn ngay sau `L04`, `m.i == 4`):** [common.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/net/Yolov11/common.py#L923-L988) & [yolo.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/net/Yolov11/yolo.py#L739-L745).
  - **Cơ chế chữa đúng gốc rễ sụt năng lượng `L04` (`0.280`):** Trong V2, cầu `P2 -> N3` chỉ nối vào Neck (`m.i == 16`), nên toàn bộ `L04` và chuỗi đi xuống `Stage 3 (40×40) -> Stage 4 (20×20)` vẫn bị mất chi tiết từ sớm. V3 bơm trực tiếp tín hiệu `P2 (L02, 160×160)` vào **ngay sau `L04` trước khi lưu `y[4]`**, giúp **cả Backbone sâu (`L05..L10`) lẫn Neck (`N3`)** đều nhận bản đồ `L04` giàu biên cạnh!
  - **Cấu trúc siêu gọn (`~+0.08M Params`, `~+0.91 GFLOPs`, tổng `~23.24 GFLOPs`, giữ `>= 53 FPS`):**
    1. `pre_reduce (1×1 Conv+BN+SiLU)`: nén `128ch -> 32ch` ở `160×160`.
    2. **Lossless `2×2` Space-to-Depth (`32×4 = 128ch`) + Max-Pooled High-Pass Edge (`|p2 - avg3×3(p2)|`, `32ch`)** → ghép thành `160ch` tại `80×80` (không đánh rơi bất kỳ pixel nhỏ nào khi giảm phân giải!).
    3. `align (1×1 -> 128ch bottleneck)` → tách đôi **Dual-Dilation Depthwise Conv (`d=1` `64ch` giữ biên sắc nét vật thể nhỏ; `d=2` `64ch` tạo ngữ cảnh tách vật thể xếp dày sát nhau như hàng chai `2015_01796`)**.
    4. **Dual Zero-Init Output:** `feat_p3 * (1 + 0.5 * tanh(energy_scale)) + proj(128 -> 256)(x)` với `proj = 0`, `energy_scale = 0` tại Step 0 → vừa có khả năng phục hồi biên độ `L04` theo từng kênh, vừa cộng chi tiết không gian từ `P2`!
  - Giữ nguyên cầu `LosslessP2ToP3EdgeBridge` ở Neck (`m.i == 16`, `mid_ratio = 0.25`) để cô lập hoàn toàn đóng góp của `BackboneP2ToP3EnergyBridge` trong bước ablation A2 và tránh tốn thêm FLOPs dư thừa.
  - Cập nhật [visualize_backbone_yolov11.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/tools/visualize_backbone_yolov11.py#L473-L483) để hook thẳng vào `llod_p2_bb_bridge` tại `idx == 4` khi kiểm tra năng lượng `L04`.

### 2.3. Thành phần 3 — Calibrated Asymmetric Focal-BCE + Crowd-Safe Dark/Small Weighting (`--v3_dark_vfl`)
- **Vị trí:** `YOLOv11DetectionLoss` trong [losses.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/loss/losses.py#L730-L885), nhận trực tiếp độ sáng thực tế của từng ảnh sau gamma augmentation (`img_luma`) từ [train_ddp.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/train_ddp.py#L337-L360) và [train.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/train.py#L252-L275).
- **Vấn đề giải quyết:** Trong YOLOv11 TAL (`100,800` logit âm vs `~30` logit dương mỗi ảnh), BCE chuẩn kéo tụt confidence của các vật thể tối/nhỏ xuống dưới `0.25` (`502 TP` rơi trong `[0.10, 0.25)`). Tuy nhiên, nếu dùng Varifocal thuần ($w_{\text{neg}} = \alpha p^\gamma$ với sàn bằng `0`), các nền âm có $p \in [0.15, 0.25]$ bị phạt quá nhẹ sẽ làm nổ `FP` ở vùng tối!
- **Công thức V3 (cân bằng kéo TP tối lên `> 0.25` mà vẫn khóa chặt FP & tôn trọng ràng buộc crowd box):**
  1. **Trọng số Negative bất đối xứng có sàn an toàn (`vfl_neg_floor = 0.35`, `vfl_alpha = 1.65`, `vfl_gamma = 1.5`):**
     $$w_{\text{neg}}(p) = 0.35 + 1.65 \cdot p^{1.5}$$
     - Nền tối dễ ($p = 0.01$): $w_{\text{neg}} = 0.352$ (**giảm `65%` lực kéo tụt confidence** cho vật thể tối!).
     - Nền mấp mé ngưỡng ($p = 0.25$): $w_{\text{neg}} = 0.556$ (vẫn bị nén chặt, chống tràn `Bkg FP`!).
     - Dương tính giả tự tin ($p = 0.75 \to 0.90$): $w_{\text{neg}} = 1.422 \to 1.759$ (**phạt mạnh hơn `42–76%` so với BCE chuẩn** để giữ `FP` thấp!).
  2. **Trọng số Positive bảo vệ Crowd Box (`dark_pos_boost = 0.25`, `crowd_area_cap = 0.25`):**
     $$w_{\text{pos}} = c_{\text{crowd}} \cdot \Big(1 + 0.25 \cdot (1 - \bar{L}_{\text{img}}) \cdot \mathbb{1}[a < 0.25] \cdot (0.5 + 0.5\,s_{\text{small}})\Big)$$
     trong đó $s_{\text{small}} = 1 - \text{clip}(a / 0.04, 0, 1)$, và hệ số chống ép crowd box:
     $$c_{\text{crowd}} = \begin{cases} 0.85, & a > 0.35 \text{ (crowd box khổng lồ)} \\ 1.00, & a \le 0.35 \end{cases}$$
     (Áp dụng `c_crowd` cho cả nhánh `cls_loss` lẫn `bbox_loss` để không hy sinh Precision vì các box crowd ôm cả đám đông như trong `2015_02399`!)

---

## 3. Kế Hoạch Ablation Tách Biệt Từng Bước & Tiêu Chí Nghiệm Thu

### 3.1. Ma trận thực nghiệm tách biệt (`LLOD_Kaggle_V3_Ablation.ipynb` trên GPU T4 x2)
| Bước | Tên thí nghiệm | Cấu hình bật cờ | Số Epoch | Thời gian dự kiến (T4 x2) | Mục tiêu đo đóng góp thật |
|---|---|---|---:|---:|---|
| **Step 0** | Pre-Fix Diagnosis (`V2`) | Chạy `diagnose_miss_breakdown.py` trên `V2 best_mAP50.pth` | Eval only | `~0.5 phút` | Phân tách 19 `MISS` (`2015_02399`), 18 `MISS` (`2015_01796`) & toàn Val/Test thành nhóm `(a)/(b)/(c1)/(c2)/(c3)` |
| **A0** | Reference (`Pivot V2`) | `llod_enhance=True` (tất cả cờ V3 `False`) | `80` (đã có) | `0 phút` | Mốc so sánh: `Test mAP@50=74.27%`, `mAP@50:95=47.57%`, `AP_small=29.72%`, `R@0.25=74.16%`, `57.64 FPS` (Ep 40: `74.17% / 47.28%`) |
| **A1** | Ablation 1 (`+HDR Stem`) | `--v3_hdr_stem True` | `40` | `~26 phút` | Đo riêng tác dụng nén chói `L00–L02 Max` (`66 -> ?`) & nâng `Extreme Dark mAP` |
| **A2** | Ablation 2 (`+HDR + P2->L04 Bridge`) | `--v3_hdr_stem True --v3_p2_backbone_bridge True` | `40` | `~28 phút` | Đo riêng đóng góp phục hồi `L04 L2 Energy` (`0.280 -> ?`), giảm `active_p2_lost_at_p3`, tăng `AP_small` & `Bottle/Car/People` nhỏ |
| **A3** | **Full V3 (`+HDR + P2->L04 + DarkVFL`)** | Cả 3 cờ V3 `True` | `80` | `~55 phút` | Đo đóng góp kéo `TP` vùng tối vượt `conf=0.25`, giữ kiểm soát `FP`, hoàn tất hội tụ 80 epoch + chẩn đoán đầy đủ |

> **Chính sách Pivot an toàn:** Nếu kết quả trung gian cho thấy 1 trong 3 thành phần (ví dụ `v3_hdr_stem` hoặc `v3_dark_vfl`) làm giảm `mAP@50:95` hoặc phình `FP@0.25 > 2,400`, ta sẽ loại/tinh chỉnh đúng thành phần đó thay vì gộp mù quáng, và chạy xác nhận lại trước khi chốt báo cáo cuối cùng.

### 3.2. Tiêu chí nghiệm thu (Acceptance Criteria — V3 vs Pivot V2)
Mô hình **V3** được nghiệm thu (`PASS`) khi đồng thời đạt các chỉ tiêu sau trên tập **ExDark Test (`2,563` ảnh)**:

| Tiêu chí | Mốc Pivot V2 (`A0`) | Mục tiêu V3 (`PASS`) | Ghi chú kiểm chứng |
|---|---:|---:|---|
| **Test `mAP@50`** | `74.27%` (Ep 50: `74.70%`) | **`>= 75.00%`** (`+0.73 pp`) | Chính thức trên `best_mAP50.pth` |
| **Test `mAP@50:95`** | `47.57%` (Ep 60: `48.11%`) | **`>= 48.20%`** (`+0.63 pp`) | Nâng chuẩn localization lẫn recall |
| **`AP_small` (`<32²`)** | `29.72%` | **`>= 31.50%`** (`+1.78 pp`) | Trực tiếp kiểm chứng giải nút thắt vật thể nhỏ |
| **`Recall@0.25`** | `74.16%` (`5,278 / 7,117`) | **`>= 75.00%`** (`>= 5,338 TP`) | Kéo TP vùng tối vượt ngưỡng `0.25` |
| **Kiểm soát `FP@0.25` / `F1@0.25`** | `FP = 2,370` (`F1 = 71.49%`) | **`FP <= 2,350` & `F1@0.25 >= 72.5%`** | Không đánh đổi FP cao để chase crowd box |
| **Tốc độ thực tế (Tesla T4)** | `57.64 FPS` (`17.35 ms`) | **`>= 50.0 FPS`** (`<= 20.0 ms`) | Gọn nhẹ, `< 10.0M Params`, `< 24.0 GFLOPs` |
| **Trực quan `L02 / L04 / L10` (`2015_01796` & `2015_02399`)** | `L04 L2 ≈ 0.280–0.287`; `L01 Max ≈ 66–79`; `2015_02399: TP=7, FP=0` | `L04 L2` phục hồi rõ (`> 0.35`), giảm gai `L00–L02 Max`, `L10 C2PSA` bám sát đường tối/chai nhỏ, tăng `TP` giữ `FP` rất thấp | Xuất trực tiếp qua `visualize_backbone_yolov11.py` & `diagnose_miss_breakdown.py` |
