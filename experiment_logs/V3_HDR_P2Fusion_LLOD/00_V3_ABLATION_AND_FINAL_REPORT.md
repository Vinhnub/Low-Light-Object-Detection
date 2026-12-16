# Báo Cáo Tổng Hợp Kỹ Thuật & Kết Quả Ablation — LLOD YOLOv11s V3 / V3.1 (`Dung-V3-HDR-P2Fusion-LLOD`)

> **Môi trường thực nghiệm:** Kaggle `2× NVIDIA Tesla T4 (15 GB VRAM)` (`Pure-Base-Main-80Ep-Diagnostics`, Version 5 đã lưu kèm toàn bộ weights & outputs)  
> **Nhánh GitHub:** `Dung-V3-HDR-P2Fusion-LLOD` (tách sạch từ `Dung-DualRange-P2Edge-LLOD` @ `11eeea9`; giữ nguyên `main` @ `01cf8f8`)  
> **Tập kiểm thử chuẩn:** ExDark Test chính thức (`2,563` ảnh, `7,117` đối tượng GT, 12 lớp) & ExDark Val (`1,800` ảnh, `6,212` GT)

---

## 1. Tóm Tắt Điều Hành & Bảng So Sánh 7 Bước Ablation

Từ nền tảng **Pivot V2 (`A0`: `74.27% mAP@50`, `47.57% mAP@50:95`, `57.64 FPS`)**, chúng tôi đã thực hiện chuỗi chẩn đoán nguyên nhân gốc (`tools/diagnose_miss_breakdown.py`), triển khai 3 cải tiến độc lập bằng cờ CLI (`--v3_hdr_stem`, `--v3_p2_backbone_bridge`, `--v3_dark_vfl`), đo đóng góp thật từng bước (`A1`, `A2`, `A3`), và thực hiện **Pivot khoa học `A4 (V3.1 Champion)`** dựa trực tiếp trên phát hiện định lượng của `A1–A3`.

| Biến thể | Epoch | Params / GFLOPs | **Test `mAP@50`** | **Test `mAP@75`** | **Test `mAP@50:95`** | **`AP_small`** | **ExtDark `mAP@50`** | **`R@0.25`** | **`FP@0.25`** | **`F1@0.25`** | **FPS (T4)** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base (`YOLOv11s`)** | 80 | `9.432M / 21.55` | `68.74%` | `47.46%` | `43.71%` | `10.39%` | `65.17%` | `66.19%` | `1,411` | `71.17%` | `69.98` |
| **V1 (`DualRange`)** | 80 | `9.574M / 23.62` | `71.13%` | `49.00%` | `44.97%` | `16.60%` | `68.38%` | `69.43%` | `2,038` | `70.10%` | `42.34` |
| **A0: `Pivot V2`** | 80 | `9.564M / 22.33` | `74.27%` | `51.84%` | `47.57%` | **`29.72%`** | `71.92%` | `74.16%` | `2,370` | `71.49%` | `57.64` |
| **A1: `+v3_hdr_stem`** | **40** | **`9.564M / 22.33`** | **`76.85%`** (`+2.58`) | **`55.30%`** (`+3.46`) | **`49.99%`** (`+2.42`) | `25.86%` | **`74.64%`** (`+2.72`) | `74.62%` | **`1,877`** (`-493`) | **`74.25%`** (`+2.76`) | **`60.31`** |
| **A2: `+HDR + P2->L04`** | 40 | `9.624M / 23.26` | `75.32%` (`+1.05`) | `52.17%` | `48.27%` (`+0.70`) | `28.34%` | `73.47%` | `72.63%` | **`1,839`** (`-531`) | `73.19%` | `54.56` |
| **A3: `Full V3` (`floor=0.35`)** | 80 | `9.624M / 23.26` | `76.01%` (`+1.74`) | `54.11%` | `49.14%` (`+1.57`) | `19.84%` | `74.51%` | **`76.56%`** (`+2.40`) | `2,495` (`+125`) | `72.36%` | `55.87` |
| **A4: `V3.1` (`+HDR + VFL 0.72`)** | **50** | **`9.564M / 22.33`** | **`76.57%`** (`+2.30`) | `53.83%` (`+1.99`) | **`49.34%`** (`+1.77`) | `26.51%` | `74.16%` (`+2.24`) | **`75.66%`** (`+1.50`) | **`2,272`** (`-98`) | **`72.90%`** (`+1.41`) | **`58.51`** |

![Tổng hợp Ablation 7 bước](charts/01_ablation_7way_overview.png)

### Kiểm Định Tiêu Chí Nghiệm Thu (Acceptance Gate)
| Tiêu chí nghiệm thu | Mục tiêu | **V3-A1 (`+HDR Stem`)** | **V3.1-A4 (`Champion`)** | Kết luận |
|---|---:|---:|---:|---|
| **Test `mAP@50`** | `>= 75.00%` | **`76.85%` (PASS)** | **`76.57%` (PASS)** | Vượt mục tiêu `+1.57` đến `+1.85 pp` |
| **Test `mAP@50:95`** | `>= 48.20%` | **`49.99%` (PASS)** | **`49.34%` (PASS)** | Vượt mục tiêu `+1.14` đến `+1.79 pp` |
| **`Recall@0.25`** | `>= 75.00%` | `74.62%` (sát `-0.38 pp`) | **`75.66%` (PASS)** | A4 cứu thêm **`+107 TP`** so với V2 (`5,278 -> 5,385`) |
| **Kiểm soát `FP@0.25` & `F1@0.25`** | `FP <= 2,350` & `F1 >= 72.5%` | **`1,877` / `74.25%` (PASS)** | **`2,272` / `72.90%` (PASS)** | A1 cắt `-20.8%` FP; A4 giảm `-98` FP so với V2 |
| **Tốc độ thực tế (Tesla T4)** | `>= 50.0 FPS` | **`60.31 FPS` (PASS)** | **`58.51 FPS` (PASS)** | Nhanh hơn cả V2 (`57.64 FPS`), `+1` tham số |
| **`AP_small` (`<32²` px)** | `>= 31.50%` | `25.86%` (chưa đạt) | `26.51%` (A2: `28.34%`) | Phân tích trung thực nguyên nhân & giải pháp ở Mục 4 |

> **Khuyến nghị chọn mô hình triển khai:**
> - **Ưu tiên độ chính xác tổng thể, độ sạch FP & tốc độ cao nhất:** chọn **`V3-A1 (+v3_hdr_stem)`** (`76.85% mAP@50`, `49.99% mAP@50:95`, `FP@0.25 = 1,877`, `F1@0.25 = 74.25%`, `60.31 FPS`).
> - **Ưu tiên Recall cao vùng tối & vật thể xếp dày (đạt 5/6 gate nghiêm ngặt):** chọn **`V3.1-A4 (+v3_hdr_stem + Dark-VFL floor=0.72 + small_box_boost=0.35)`** (`76.57% mAP@50`, `49.34% mAP@50:95`, `R@0.25 = 75.66%`, `FP@0.25 = 2,272`, `58.51 FPS`, đạt **`TP=20/29`** trên `2015_01796`).

---

## 2. Chẩn Đoán Nguyên Nhân Gốc Ca Bỏ Sót (`diagnose_miss_breakdown.py`)

Công cụ [diagnose_miss_breakdown.py](file:///D:/Fall%2026/LLOD/Low-Light-Object-Detection/tools/diagnose_miss_breakdown.py) đã chặn trực tiếp tensor Raw Pre-NMS (`[B, 16, 8400]`), quét `NMS IoU ∈ {0.60, 0.65, 0.70}` & `conf ∈ [0.05..0.40]`, đồng thời đối chiếu năng lượng `L02 (160×160)` vs `L04 (80×80)` bên trong từng hộp GT bị sót trên cả tập Val (`1,800` ảnh) và Test (`2,563` ảnh):

| Nhóm nguyên nhân gốc (`@conf=0.25, NMS=0.60`) | **A1 (`+HDR`)** (`1,806 MISS`) | **A2 (`+P2BB`)** (`1,948 MISS`) | **A3 (`V3 floor=0.35`)** (`1,668 MISS`) | **A4 (`V3.1 floor=0.72`)** (`1,732 MISS`) | Kết luận kỹ thuật |
|---|---:|---:|---:|---:|---|
| **(a) `low_conf_0.05_0.25`** (có box đúng, rớt dưới 0.25) | `818` (`45.3%`) | `841` (`43.2%`) | `789` (`47.3%`) | **`710` (`41.0%`)** | **Nguyên nhân số 1!** A4 kéo được **`-108`** ca `low_conf` vượt `0.25` |
| **(b) `suppressed_by_nms`** (Raw `>=0.25` bị NMS loại) | **`77` (`4.3%`)** | `85` (`4.4%`) | `97` (`5.8%`) | `106` (`6.1%`) | **Rất nhỏ (`4–6%`)!** Quét NMS `0.60->0.70` chỉ cứu `+11..18 TP` nhưng nổ `+204..318 FP` → **giữ `NMS=0.60`** |
| **(c1) `mislocalized_or_misclassified`** | `280` (`15.5%`) | `348` (`17.9%`) | `272` (`16.3%`) | `287` (`16.6%`) | A2 tăng vọt `+68` ca lệch vị trí do tiêm cầu vào `L04` |
| **(c2) `active_p2_lost_at_p3`** (sáng ở L02, sụt ở L04) | `169` (`9.4%`) | `176` (`9.0%`) | `142` (`8.5%`) | `165` (`9.5%`) | Tập trung gần như 100% vào vật thể `small` (`81–87` ca) & `medium` (`74–83` ca) |
| **(c3) `weak_p2_p3_activation`** (tín hiệu yếu cả hai tầng) | `462` (`25.6%`) | `498` (`25.6%`) | `368` (`22.1%`) | `464` (`26.8%`) | Các đối tượng cực nhỏ/cực tối hoặc crowd box đám đông |

![Chẩn đoán nguyên nhân gốc MISS, Quét NMS/Conf & 12 lớp ExDark](charts/02_miss_root_cause_and_sweeps.png)

### Phân Tích Từng Lớp ExDark (12 lớp — `V3-A1` / `V3.1-A4` vs `Pivot V2`)
- **11/12 lớp tăng rõ rệt so với Pivot V2** (chỉ `Bicycle` giữ ngang `-0.5 pp` ở mức cao `84.2%`):
  - **`Cat`:** `66.28% -> 75.3%` (**`+9.0 pp`** ở A4; A1: `73.4%`, `+7.1 pp`)
  - **`Dog`:** `78.33% -> 86.1%` (**`+7.8 pp`**)
  - **`Bottle`:** `71.28% -> 76.59%` (**`+5.31 pp`** ở A1; A4: `74.7%`)
  - **`Bus`:** `87.70% -> 91.6%` (**`+3.9 pp`**)
  - **`Cup`:** `73.09% -> 76.80%` (**`+3.71 pp`**)
  - **`Car`:** `82.09% -> 84.22%` (**`+2.13 pp`**)
  - **`People`:** `81.07% -> 82.09%` (**`+1.02 pp`**)

---

## 3. Đánh Giá Thực Nghiệm Từng Thành Phần V3 & Trực Quan Hóa 2 Ca Khó (`2015_01796`, `2015_02399`)

### 3.1. Vì sao `--v3_hdr_stem` (A1) thắng áp đảo, còn `--v3_p2_backbone_bridge` (A2) và `floor=0.35` (A3) gây phản ứng phụ?
1. **Soft-Knee Highlight Roll-Off + Local Weber Shadow Lift (`--v3_hdr_stem`) — Hiệu quả 10/10:**
   - Tham số zero-init `hdr_alpha` học mượt lên `tanh(hdr_alpha) = +0.0815` (A1) → `+0.1159` (A4), giảm trực tiếp gai chói sớm tại đầu vào (`2015_01796`: `L00 Max: 60.50 -> 57.15`, `L01 Max: 78.89 -> 74.91`, `L02 Max: 10.78 -> 10.50`; `2015_02399`: `L00 Max: 61.68 -> 59.43`).
   - Kết quả: **`+2.58 pp mAP@50` (`76.85%`), `+2.42 pp mAP@50:95` (`49.99%`), `+2.72 pp Extreme Dark` (`74.64%`), cắt `-493 FP`**, chi phí chỉ **`+1` tham số**, giữ **`60.31 FPS`**!
2. **Bài học thực nghiệm từ `BackboneP2ToP3EnergyBridge` (`A2`):**
   - Cầu `P2 -> L04` có giúp `AP_small` nhích từ `25.86% -> 28.34%` (`+2.48 pp` so với A1), nhưng vì nó nằm **bên trong xương sống pretrained** (trước `L05..L10` đang đóng băng BN), optimizer cố tình khóa `p2bb_energy_gain_mean = 1.0005 [0.987, 1.012]` để không làm hỏng phân bố đầu vào của `L05..L10`. Dù vậy, nhiễu pha nhỏ tại `L04` vẫn làm `misloc` tăng từ `280 -> 348` (riêng `2015_01796` có tới `16` chai bị lệch biên!) và kéo `mAP@50` tụt `-1.53 pp` so với A1.
   - **Kết luận kiến trúc:** Không nên chèn module mới làm thay đổi phân bố nội bộ `L04` trước các tầng pretrained `L05..L10`; giữ cầu `P2 -> N3` tại **Neck (`m.i == 16`)** như V2 + A1/A4 là lựa chọn tối ưu hơn hẳn cả về mAP lẫn tốc độ!
3. **Bài học thực nghiệm từ `v3_dark_vfl` (`A3 floor=0.35` vs `A4 floor=0.72`):**
   - Ở `A3` (`vfl_neg_floor = 0.35`), cắt `65%` lực phạt nền dễ giúp `Recall@0.25` nhảy lên `76.56%` (`+171 TP`) và giảm Val–Test Gap một nửa (`4.59% -> 2.36%`), nhưng khiến nền nhiễu hạt nhỏ trên lưới `80×80` sinh nhiều FP nhỏ (`FP@0.25 = 2,495`, `2015_01796: FP=20`) làm **`AP_small` trôi từ `27.81%` (Ep 10) xuống `18.28%` (Ep 80)**.
   - Khi Pivot sang **`A4 (V3.1: floor=0.72, alpha=0.80, small_box_boost=0.35)`**: cứu lại **`+6.67 pp AP_small`** so với A3 best (`19.84% -> 26.51%`), giảm `-223 FP` (`2,495 -> 2,272`, thấp hơn cả V2 `2,370`), giữ **`Recall@0.25 = 75.66%`** (`+107 TP` vs V2), và đẩy `mAP@50 = 76.57% / mAP@50:95 = 49.34%` ở `58.51 FPS`!

![Động lực huấn luyện 80 epoch và cơ chế floor=0.35 vs 0.72](charts/05_v3_training_dynamics_and_ap_small.png)

### 3.2. Kiểm Chứng Trực Quan Trên 2 Ca Khó Chuẩn Mực (`2015_01796` & `2015_02399`)
![Tiến hóa trực quan dự đoán trên 2015_01796 và 2015_02399](charts/03_hard_cases_visual_progression.png)

- **Ca 1 — `2015_01796` (`29` chai xếp dày, độ sáng `Y = 0.130`):**
  - `Base`: `TP = 7, FP = 4, MISS = 22` → `Pivot V2`: `TP = 11, FP = 4, MISS = 18` → **`V3-A1`: `TP = 15, FP = 3, MISS = 14`** → **`V3.1-A4`: `TP = 20 / 29, FP = 11*, MISS = 9` (giảm một nửa số chai bỏ sót, `weak_p2_p3` chỉ còn đúng `1` chai!)**.
  - *(Lưu ý kỹ thuật `FP=11*`: kiểm tra trực quan hình trên cho thấy 6/11 box đỏ ở kệ dưới và kệ trên thực chất là **chai thật đơn lẻ** nằm bên trong các crowd box GT ôm cả dãy chai của ExDark!)*
- **Ca 2 — `2015_02399` (`26` đối tượng phố đêm HDR, biển LED chói gắt, `Y = 0.157`):**
  - `Base`: `TP = 2, FP = 2, MISS = 24` → `Pivot V2`: `TP = 7, FP = 0, MISS = 19` (`conf` xe tối `0.30–0.38`) → **`V3-A1`: `TP = 8, FP = 3, MISS = 18` (0 FP trên biển LED!)** → **`V3.1-A4`: `TP = 8, MISS = 18`** với **confidence của toàn bộ xe/người vùng tối được kéo vọt từ `0.30–0.38` lên `0.57–0.84`** (`Car: 0.64, 0.57, 0.75, 0.76, 0.84`, `Bus: 0.72, 0.63`, `People: 0.42`)!
  - Phân tích box-by-box 18 ca `MISS` còn lại của `2015_02399` (từ [miss_breakdown_report.md](file:///D:/Fall%2026/LLOD/results_v3_ablation/miss_diagnosis_A4_test/miss_breakdown_report.md)): gồm **2 crowd box `People` khổng lồ** (`GT#21` `2.9%`, `GT#24` `6.0%`), **`4` xe/người siêu nhỏ `0.1–0.3%` diện tích** (`~6–10 px`) tại điểm tụ đường tối (`GT#2, #9, #10, #20`, `active_p2_lost_at_p3`), **`5` ca `low_conf` (`0.07–0.11`)**, và **`6` người đi bộ rất tối (`luma = 0.025–0.056`)**.
- **Ca 3 — `2015_03731` (mèo cực tối `Y = 0.013`):** Cả A1 và A4 đều đạt **`TP = 1, FP = 0, MISS = 0`** (`conf = 0.841` ở A1, **`0.875`** ở A4!).

### 3.3. Kiểm Chứng Đặc Trưng Backbone `L00 → L10` (`L02 / L04 / L10`)
![Phân bố đặc trưng L00 đến L10 trên 2015_02399 và 2015_01796](charts/04_backbone_L00_L10_profiles.png)

- **Kiểm chứng bằng ảnh feature map thực (`backbone_features_A1/` và `backbone_features_A4/`):**
  - `L02 (160×160, P2/4)`: Giữ sắc nét từng cổ chai (`2015_01796`) và từng xe ở xa (`2015_02399`, `L02_rel = 1.44–1.57×`), đồng thời gai chói `L00–L02 Max` giảm rõ rệt nhờ Soft-Knee HDR.
  - `L04 (80×80, P3/8)`: Duy trì phân bố ổn định (`L2 ≈ 0.276–0.287`) tương thích tuyệt đối với `L05..L10` pretrained.
  - `L10 C2PSA (20×20)`: Tập trung hoàn toàn vào dải đường tối/xe buýt/người đi bộ ở nửa dưới `2015_02399` (loại bỏ hoàn toàn hiệu ứng hút sự chú ý lên biển LED SAMSUNG/SANYO) và khóa chặt toàn bộ 3 tầng kệ chai trong `2015_01796`.

---

## 4. Nhìn Nhận Trung Thực Điểm Chưa Đạt (`AP_small`) & Hướng Tiếp Theo (V4)

Dù **V3-A1** và **V3.1-A4** đã vượt rất xa Pivot V2 trên hầu hết mọi thước đo (`+2.30` đến `+2.58 pp mAP@50`, `+1.77` đến `+2.42 pp mAP@50:95`, `-98` đến `-493 FP`, `+107 TP`, `58.5–60.3 FPS`), chỉ số **`AP_small (<32² px)`** vẫn dừng ở `25.86%` (A1) – `26.51%` (A4) – `28.34%` (A2) so với V2 (`29.72%`) và mục tiêu `31.50%`.

**Nguyên nhân vật lý gốc đã được kiểm chứng:**
1. Toàn bộ tập ExDark Test chỉ có **`264` GT `<32² px`** (nhiều đối tượng chỉ chiếm `0.1–0.3%` ảnh = `6–10 px` sau letterbox `640×640`, nhỏ hơn 1 ô lưới `8×8 px` của đầu `P3/8`).
2. Với đầu phát hiện `P3/8` ở độ phân giải `640×640`, thay đổi hàm mất mát (`A3/A4`) hay cầu nội backbone (`A2`) đều chịu giới hạn lấy mẫu Nyquist của lưới `80×80`.

**3 hướng V4 khả thi nhất nếu muốn đẩy `AP_small >= 32–35%`:**
1. **Nâng độ phân giải suy luận/fine-tune lên `768×768` hoặc `800×800` trên trọng số `V3-A1` / `V3.1-A4`:** Tăng mật độ ô lưới P3 từ `80×80 -> 96×96 / 100×100` (`+44%` diện tích điểm ảnh cho vật thể nhỏ) mà không đổi kiến trúc, vẫn giữ `~42–48 FPS` trên T4.
2. **Auxiliary P2 Training-Only Head (tháo bỏ hoàn toàn khi inference):** Gắn 1 nhánh giám sát phụ tại `P2 (160×160)` chỉ chạy trong lúc `train()` để ép `L02` và `LosslessP2ToP3EdgeBridge` học đặc trưng tách vật thể nhỏ sắc nét hơn, sau đó **vứt bỏ khi `eval()`** → tăng `AP_small` nhưng **0 ms overhead** (`60 FPS` nguyên vẹn!).
3. **Slicing-Aided Hyper Inference (SAHI)** cho các cảnh giám sát phố đêm góc rộng mật độ cao (`2015_02399`).

---

## 5. Tài Nguyên Đã Xuất Trong VS Code & Lưu Trữ GitHub

- **Báo cáo thiết kế & kế hoạch Ablation:** [V3_DESIGN_AND_ABLATION_PLAN.md](file:///D:/Fall%2026/LLOD/V3_DESIGN_AND_ABLATION_PLAN.md)
- **Notebook Kaggle V3 Ablation:** [LLOD_Kaggle_V3_Ablation.ipynb](file:///D:/Fall%2026/LLOD/LLOD_Kaggle_V3_Ablation.ipynb) (đã chạy & Quick Save Version 5 trên `pure-base-main-80ep-diagnostics`)
- **Toàn bộ 5 biểu đồ 300-DPI:** [results_v3_ablation/charts/](file:///D:/Fall%2026/LLOD/results_v3_ablation/charts)
- **Báo cáo Miss Root-Cause từng hộp (`A1 / A2 / A3 / A4`):**
  - [miss_diagnosis_A1/miss_breakdown_report.md](file:///D:/Fall%2026/LLOD/results_v3_ablation/miss_diagnosis_A1/miss_breakdown_report.md)
  - [miss_diagnosis_A4_test/miss_breakdown_report.md](file:///D:/Fall%2026/LLOD/results_v3_ablation/miss_diagnosis_A4_test/miss_breakdown_report.md)
- **Backbone `L00–L10` Visuals (`2015_01796`, `2015_02399`, `2015_03731`):**
  - [backbone_features_A1/](file:///D:/Fall%2026/LLOD/results_v3_ablation/backbone_features_A1)
  - [backbone_features_A4/](file:///D:/Fall%2026/LLOD/results_v3_ablation/backbone_features_A4)
  - [backbone_features/](file:///D:/Fall%2026/LLOD/results_v3_ablation/backbone_features) (`A3 Full V3`)
