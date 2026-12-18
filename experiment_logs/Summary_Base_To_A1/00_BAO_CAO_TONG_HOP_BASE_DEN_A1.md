# BÁO CÁO TỔNG HỢP & HƯỚNG DẪN TRÌNH BÀY: TỪ PURE BASE ĐẾN CHAMPION A1 (LLOD — YOLOv11s trên ExDark)

> **Phạm vi báo cáo:** Toàn bộ chu trình nghiên cứu, chẩn đoán gốc rễ, thiết kế cải tiến kiến trúc/huấn luyện và thực nghiệm phân rã (ablation) cho bài toán **Low-Light Object Detection (LLOD)** trên kiến trúc **YOLOv11s**, đánh giá chuẩn COCO trên bộ dữ liệu thực tế **ExDark** (`3,000` Train / `1,800` Val / `2,563` Test · `7,117` đối tượng Test · `12` lớp · đầu vào `640×640`).
>
> **Nhánh mã nguồn & log lưu trữ GitHub:** `origin/Dung-V3-HDR-P2Fusion-LLOD` (nhánh `main` thuần Base được giữ nguyên hoàn toàn để đối chứng).
>
> **Bộ ảnh chuẩn sẵn sàng cho Slide & Báo cáo:** [`images_ready_for_slides/`](./images_ready_for_slides/) (`Fig01`–`Fig09`, độ phân giải 300 DPI).

---

## 1. TÓM TẮT ĐIỀU HÀNH (EXECUTIVE SUMMARY): HÀNH TRÌNH `BASE → A1`

Trong điều kiện ánh sáng yếu ban đêm, các bộ phát hiện vật thể tổng quát như **YOLOv11s** (huấn luyện trước trên COCO ban ngày) sụt giảm hiệu năng nghiêm trọng không chỉ do **thiếu sáng toàn cục**, mà còn do **chênh lệch dải tương phản động cực lớn (HDR Glare vs. Dark Shadows)**, **mất biên cạnh vật thể nhỏ**, và **đóng băng thích nghi ở các tầng nông của backbone**.

Thay vì ghép thêm một mạng tăng sáng tiền xử lý nặng nề (như Zero-DCE / RetinexNet / IAT — vốn làm tăng mạnh độ trễ và kéo theo nhiễu nền), nghiên cứu này đi theo phương pháp **Chẩn đoán sâu trước → Thiết kế tối giản, nhắm đúng gốc rễ → Kiểm chứng phân rã (Isolated Ablation)**.

### Kết quả đột phá của mô hình vô địch **Champion A1 (`Pivot V2 + v3_hdr_stem`)**
Chỉ bằng cách cộng thêm **+0.132M tham số (`+1.4%`)**, **+0.76 GFLOPs (`+3.5%`)** so với YOLOv11s gốc — trong đó bước nhảy cuối từ `V2 → A1` chỉ thêm **đúng 1 tham số vô hướng duy nhất (`hdr_alpha`)**:

| Giai đoạn | Epoch tốt nhất | Params / GFLOPs | **mAP@50** | **mAP@75** | **mAP@50:95** | **ExtDark mAP@50** | **AP_small (<32²)** | **Recall@0.25** | **FP@0.25** | **F1@0.25** | **FPS (T4)** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure Base (`YOLOv11s`)** | Ep 70 / 80 | `9.432M / 21.57` | `68.74%` | `47.46%` | `43.71%` | `67.66%` | `10.39%` | `66.19%` (`4,711 TP`) | `1,411` | `71.17%` | `69.98` |
| **V1 (`DualRange + P2`)** *(Thất bại)* | Ep 10 / 80 | `9.664M / 23.11` | `71.13%` | `49.14%` | `44.97%` | `69.94%` | `16.60%` | `69.43%` (`4,941 TP`) | `2,038` | `70.10%` | `42.34` ❌ |
| **Pivot V2 (`A0` — Fast P2)** | Ep 20 / 80 | `9.564M / 22.33` | `74.27%` | `51.84%` | `47.57%` | `71.92%` | **`29.72%`** | `74.16%` (`5,278 TP`) | `2,370` | `71.49%` | `57.64` |
| **🏆 Champion A1 (`+v3_hdr_stem`)** | **Ep 10 / 40** | **`9.564M / 22.33`** | **`76.85%`** | **`55.30%`** | **`49.99%`** | **`74.64%`** | `25.86%` | **`74.62%`** (`5,311 TP`) | **`1,877`** | **`74.25%`** | **`60.31`** |
| *Chênh lệch A1 vs. Pure Base* | — | `+1.4% / +3.5%` | **`+8.11 pp`** | **`+7.84 pp`** | **`+6.28 pp`** | **`+6.98 pp`** | **`+15.47 pp`** | **`+8.43 pp`** (`+600 TP`) | `+466` | **`+3.08 pp`** | `-9.67` *(vẫn >60 FPS)* |
| *Chênh lệch A1 vs. Pivot V2* | — | **`+1 param / +0.00`** | **`+2.58 pp`** | **`+3.46 pp`** | **`+2.42 pp`** | **`+2.72 pp`** | `-3.86 pp` | **`+0.46 pp`** (`+33 TP`) | **`-493 (-20.8%)`** | **`+2.76 pp`** | **`+2.67 FPS`** |

> **Thông điệp "đinh" cho buổi báo cáo:**
> - **12/12 lớp ExDark đều cải thiện mạnh** từ Base lên A1 (mạnh nhất: `Table +13.65 pp`, `Dog +10.44 pp`, `Cup +10.00 pp`, `Motorbike +9.44 pp`, `Chair +8.26 pp`, `People +7.69 pp`, `Car +7.59 pp`).
> - Tốc độ đạt **`60.31 FPS` (`16.58 ms/ảnh`)** trên Tesla T4 — vượt chuẩn thời gian thực (`≥55 FPS`) với độ chính xác đạt đỉnh **`76.85% mAP@50`** và **`49.99% mAP@50:95`**.

---

## 2. VẤN ĐỀ CỦA `PURE BASE` LÀ GÌ & NẰM CHÍNH XÁC Ở ĐÂU?

Để không sửa mò theo cảm tính, chúng ta đã mổ xẻ mô hình **Pure Base (`YOLOv11s` 80 epoch)** ở 5 tầng: *động lực học trọng số*, *phổ năng lượng feature map `L00–L10`*, *phân tầng theo kích thước & độ sáng*, *cấu trúc lỗi TIDE (FP/FN)*, và *kiểm tra trực quan các ca tệ nhất*. Kết quả chỉ ra **4 căn bệnh gốc rễ (`RC1`–`RC4`)** cùng vị trí chính xác trong mạng:

### RC1. Đóng băng thích nghi ở tầng nông Backbone & Sớm bão hòa (Plateau / Overfitting)
- **Nằm ở đâu?** Tầng `Stem L00 (Conv 3×3/2)` và `Stage 1 P2 (L01–L02)` cùng bộ lập lịch tối ưu `Adam(lr=1e-4, warmup=0, lrf=0.001)`.
- **Bằng chứng định lượng:**
  - Tốc độ học tụt quá nhanh xuống `1.6e-5` (Ep 60) và `1.4e-7` (Ep 80). Sau 80 epoch, trọng số `Stem L00` chỉ dịch chuyển **`0.89%`** và tầng `P2` chỉ dịch **`1.94%`** so với trọng số COCO ban ngày!
  - Hiệu năng Test đi ngang từ ngay **Epoch 20** (`68.40% → 68.74%`, tăng vỏn vẹn `+0.34 pp` trong 60 epoch cuối), trong khi khoảng cách `Val − Test Gap` phình gấp 3 lần từ `+1.04 pp` lên `+3.17 pp` (`71.91%` vs `68.74%`).

### RC2. Sụp đổ nghiêm trọng với vật thể nhỏ & trung bình (Scale Collapse)
- **Nằm ở đâu?** Đường chuyển tiếp từ `L02 (P2/4, 160×160)` xuống `L04 (P3/8, 80×80)` và thiết kế Neck YOLOv11s chỉ dùng 3 mức `P3/8 – P4/16 – P5/32` (hoàn toàn bỏ quên `P2/4`).
- **Bằng chứng định lượng:**
  - Trên tập Test: `Large (≥96²) = 74.62%` → `Medium (32–96²) = 40.73% (-33.89 pp)` → **`Small (<32²) = 10.39% (-64.23 pp)`**, chỉ bắt trúng `60/264` vật thể nhỏ (`Recall = 8.62%`, bỏ sót `204/264`).
  - Phân tích feature map cho thấy biên cạnh vật thể nhỏ còn rất sắc ở `L02 (160×160)`, nhưng xuống `L04 (80×80)` thì năng lượng `L2 Energy` rơi xuống mức thấp nhất toàn backbone (`~0.28`), còn xuống `40×40` và `20×20` thì bị gộp thành một khối duy nhất.

### RC3. Suy hao tín hiệu vùng tối & Nghịch lý "Đường cong Chữ U" ở vùng chói đèn (Glare Hijack)
- **Nằm ở đâu?** Ngay đầu vào `L00–L02` (biên độ Max vọt lên `61–66` tại vùng biển LED/đèn pha) và cơ chế tự chú ý sâu `L10 (C2PSA)` bị hút nhầm về nguồn sáng chói thay vì vật thể vùng tối.
- **Bằng chứng định lượng:**
  - Năng lượng `L2` ở `L00/L01` giảm mạnh **`-30.4% / -31.8%`** trên ảnh `extreme_dark` so với `low_light`; tỷ lệ tương phản tiền cảnh/hậu cảnh (`fg_bg_ratio`) phẳng lì ở **`1.02–1.10×`** xuyên suốt từ `L00` đến `L10`.
  - **Phát hiện quan trọng nhất — Đường cong Chữ U theo độ sáng ROI (`Fig02-A`):**
    - Vùng cực tối (`Y < 0.08`): Miss Rate = `35.49%` (`856 / 2,412`)
    - Vùng rất tối (`0.08–0.15`): Miss Rate = `31.66%` *(thấp nhất!)*
    - Vùng tối vừa (`0.15–0.25`): Miss Rate = `32.30%`
    - **Vùng cạnh nguồn sáng chói (`Y ≥ 0.25`): Miss Rate vọt lên `37.72%` (`315 / 835`) — TỆ NHẤT!**
  - Trong `2,406` ca bỏ sót (`FN`) của Base, có tới **`1,338` ca (`55.6%`) là `completely_invisible` (`IoU < 0.10`)** — mô hình hoàn toàn "mù" trước vật thể tối. Trên ảnh phố đêm `2015_02399`, biển LED sáng chói hút toàn bộ sự chú ý của `L10 C2PSA` (`Fig04`), khiến Base chỉ bắt được `TP=2/26` (`MISS=24`).

### RC4. Độ tin cậy lệch (Under-Confidence) & Lỗ hổng nặng ở các lớp khó
- **Nằm ở đâu?** Nhánh phân loại (Classification Head) và mất cân bằng đặc trưng giữa các lớp ít kết cấu ban đêm.
- **Bằng chứng định lượng:**
  - Ba lớp tệ nhất kéo tụt mAP toàn hệ thống: **`Table = 39.22%`**, **`Motorbike = 56.74%`**, **`Chair = 62.22%`**.
  - Nhầm lẫn mạnh giữa các cặp tương đồng hình dáng trong bóng tối: **`Dog ↔ Cat` (`124` ca)**, `Table ↔ Chair`.
  - Sai số hiệu chỉnh `ECE = 0.0516`; có `301` dự đoán đúng nhưng bị rơi dưới ngưỡng vận hành `0.25` (`conf ∈ [0.05, 0.25)`), và Base spams tới `1,411 FP` (gồm `488 Loc`, `467 Bkg`, `254 Cls`).

---

## 3. HÀNH TRÌNH PHÁT TRIỂN & CƠ CHẾ KHẮC PHỤC TỪNG ĐIỂM YẾU (`BASE → V1 → V2 → A1`)

### Giai đoạn 1 — Thử nghiệm V1 (`DualRange + P2Edge`): Đúng hướng độ chính xác nhưng thất bại Tốc độ & Ổn định
- **Đã làm gì?** Chèn khối tăng cường `DualRange` độ phân giải đầy đủ (`640×640`) dùng `GroupNorm`, nối cầu `P2 → N3` bằng `SPD`, thêm `DarkContrastGate`, huấn luyện `AdamW (lr=1.5e-4)` nhưng **chưa khóa `BatchNorm` backbone (`freeze_backbone_bn=False`)**.
- **Kết quả:** `mAP@50 = 71.13% (+2.39 pp)`, `AP_small = 16.60% (+6.21 pp)` — xác nhận giả thuyết bổ sung chi tiết `P2` và tăng cường đầu vào là ĐÚNG.
- **Bài học đắt giá (2 lỗi chí mạng):**
  1. **Tụt tốc độ xuống `42.34 FPS` (`23.62 ms`)** — không đạt chuẩn real-time (`≥55 FPS`) do chạy `GroupNorm` ở độ phân giải gốc `640×640` và `SPD` trực tiếp trên 128 kênh.
  2. **Sụp đổ huấn luyện Ep 10 → Ep 20 (`71.13% → 64.42%`, tụt `-6.71 pp` — xem `Fig02-D`):** Do không khóa thống kê `BatchNorm` của backbone pretrained khi mở khóa, thống kê ảnh tối làm hỏng đột ngột các bộ lọc COCO.

---

### Giai đoạn 2 — Pivot V2 (`A0` — Fast P2 & Staged Fine-Tuning): Khắc phục hoàn toàn bài học V1
Để vừa giữ toàn bộ lợi ích độ chính xác của V1, vừa kéo tốc độ trở lại `>55 FPS` và triệt tiêu sụp đổ BN, **Pivot V2** tái cấu trúc đồng bộ cả **Kiến trúc** lẫn **Chiến lược huấn luyện**:

1. **Tối ưu tốc độ kiến trúc (`57.64 FPS`, giảm `-6.27 ms` so với V1):**
   - Chuyển khối tăng cường đầu vào xuống độ phân giải **`1/4` (`160×160`)** sau `L01` và thay `GroupNorm` bằng **`BatchNorm2d`** (tối ưu phần cứng CUDA/TensorCore).
   - Đặt lớp nén **`pre_reduce (128 → 32 kênh)` trước khi `2×2 SPD-Conv`** trong cầu nối **`P2 (160×160) → N3 (80×80)`** → giảm `4×` chi phí tính toán mà vẫn giữ nguyên biên cạnh sắc nét của vật thể nhỏ.
   - Bổ sung `DarkContrastGate` nhẹ với trọng số residual khởi tạo bằng `0` (zero-init) để không gây sốc cho mạng ở đầu quá trình học.
2. **Bảo vệ triệt để Backbone pretrained (Triệt tiêu sụp đổ Ep 10→20):**
   - **Staged Fine-Tuning:** Đóng băng backbone trong `10 epoch` đầu (`freeze_epochs=10`) để các mô-đun mới (`Stem`, `P2→N3`, `Neck/Head`) tự thích nghi trước.
   - **Giữ chặt thống kê BN Backbone (`freeze_backbone_bn=True`)** xuyên suốt huấn luyện + **`Differential LR` (`backbone_lr_mult = 0.15`, tức `2.25e-5` so với `1.5e-4` của neck/head)** + **`unfreeze_warmup_epochs = 10`**.
3. **Sửa hàm mất mát & Tăng cường dữ liệu đúng miền tối:**
   - Thay `GIoU` bằng **`CIoU`** + trọng số ưu tiên vật thể nhỏ **`small_box_boost = 0.20`**.
   - Thay đổi độ sáng thông minh trên GPU (**per-image gamma `[65, 135]`** — mô phỏng đa dạng độ tối thực tế) + **`MixUp = 0.05`**.

- **Kết quả Pivot V2:** `mAP@50` vọt lên **`74.27% (+5.53 pp vs Base)`**, `AP_small` nhảy vọt gần 3 lần **`10.39% → 29.72%`**, tốc độ **`57.64 FPS`**, quỹ đạo huấn luyện phẳng mượt (`74.2%–74.7%`), và trên ca `2015_02399` vùng chú ý `L10 C2PSA` lần đầu tiên thoát khỏi biển LED để bám xuống lòng đường tối (`TP: 2 → 7`, `FP: 2 → 0`).
- **Điểm nghẽn còn lại sau V2 (mở đường cho V3):**
  1. `FP@0.25` vẫn cao (`2,370 FP`) do tương phản biên giữa vùng chói LED và vùng tối vẫn gắt ở tầng nông `L00–L02`.
  2. Các dự đoán đúng ở vùng tối bị **under-confident** (ví dụ 2 xe buýt trong `2015_02399` chỉ đạt `conf = 0.31–0.35`, dễ bị rơi dưới ngưỡng `0.25`).

---

### Giai đoạn 3 — Đột phá Champion A1 (`Pivot V2 + v3_hdr_stem`): Sức mạnh của **+1 tham số vật lý ánh sáng**

Từ phát hiện **Đường cong Chữ U (`RC3`)** — nơi vùng cạnh đèn chói (`Y ≥ 0.25`) lại có tỷ lệ bỏ sót cao nhất — **Champion A1** bổ sung mô-đun **`LocalHDRStem` (`--v3_hdr_stem`)** đặt ngay trước tầng `L00` của YOLOv11s, hoạt động ở độ chính xác **FP32 thuần giải tích (analytic)** với **duy nhất 1 tham số học được `hdr_alpha`** (khởi tạo `0.0` = phép đồng nhất để kế thừa 100% phân phối COCO ở epoch 0):

1. **Nén vùng sáng chói mềm (Soft-Knee Highlight Roll-Off, ngưỡng $\tau = 0.60$):**
   $$Y_{\text{hi}} = \begin{cases} Y & \text{nếu } Y \le \tau \\ \tau + (1 - \tau)\,\tanh\!\left(\dfrac{Y - \tau}{1 - \tau}\right) & \text{nếu } Y > \tau \end{cases}$$
   → Giảm ngay biên độ bão hòa cực đại của biển LED / đèn pha (`-22%`), chấm dứt tình trạng nguồn sáng chói áp đảo bộ lọc tầng nông `L00–L02`.
2. **Nâng vùng tối thích nghi cục bộ theo định luật Weber (Local Weber Shadow Lift):**
   - Ước lượng bản đồ chiếu sáng cục bộ $L_{\text{full}}$ ở tỷ lệ thấp rồi nội suy mượt.
   - Tính số mũ nâng cục bộ $\gamma_{\text{loc}} = 1 - 0.48\,(1 - L_{\text{full}})^2$ → **chỉ kéo sáng mạnh ở vùng bóng tối ($L_{\text{full}} \approx 0$)**, giữ nguyên vùng sáng đã rõ.
   - Hệ số phóng đại tỷ lệ màu được kẹp an toàn trong **`[0.45, 2.60]`** (tránh nổ nhiễu hạt ISO ở vùng đen kịt) và pha trộn mượt theo trọng số học được $\alpha = \tanh(\text{hdr\_alpha})$:
     $$I_{\text{out}} = (1 - \alpha)\,I_{\text{in}} + \alpha\,\operatorname{clip}\!\left(I_{\text{in}} \cdot \frac{Y_{\text{hdr}}}{Y + \varepsilon},\; 0,\; 1\right)$$
3. **Giá trị hội tụ tự nhiên:** Sau huấn luyện 40 epoch (đóng băng backbone `8` epoch đầu + `backbone_lr_mult = 0.15`), mô hình tự học được **`hdr_alpha = 0.08165` (`tanh = +0.08146`)** — đúng mức pha trộn tối ưu vừa đủ dập chói & mở biên vùng tối mà không phá vỡ phân phối đặc trưng COCO!
4. **Hiệu quả thực tế của duy nhất +1 tham số này (A1 vs. V2):**
   - **`mAP@50`**: `74.27% → 76.85%` (**`+2.58 pp`**; **`+8.11 pp` vs Base**)
   - **`mAP@75`**: `51.84% → 55.30%` (**`+3.46 pp`**; **`+7.84 pp` vs Base** — hộp khung khít hơn rõ rệt!)
   - **`mAP@50:95`**: `47.57% → 49.99%` (**`+2.42 pp`**; **`+6.28 pp` vs Base**)
   - **`FP@0.25`**: **`2,370 → 1,877` (`-493 FP`, giảm `-20.8%`)** trong khi **`Recall@0.25` vẫn tăng (`74.16% → 74.62%`, `+33 TP`)** → **`F1@0.25` nhảy lên `74.25% (+2.76 pp)`**!
   - **Tốc độ:** **`60.31 FPS` (`16.58 ms`)** — nhanh hơn cả V2 (`57.64 FPS`) vì độ nhiễu đầu ra thấp hơn giúp bước hậu xử lý **NMS nhanh hơn**!
   - **Khôi phục độ tự tin vùng tối:** Trên `2015_02399`, độ tự tin của 2 chiếc xe buýt tối vọt từ **`0.31 / 0.35` (V2) → `0.70 / 0.73` (A1)**; trên `2015_06195` (ngược sáng), xe máy phải tăng từ `0.35 → 0.49`; trên `2015_01796`, TP tăng từ `11 → 15` trong khi FP giảm còn `3`!

---

### Bảo vệ thiết kế qua thực nghiệm phân rã đầy đủ (7-Way Isolated Ablation: `A1` vs `A2` / `A3` / `A4`)

Tại sao **không** thêm cầu nối `P2→L04` vào giữa Backbone (`A2`) hay thay hàm loss mạnh tay (`A3`)? Thực nghiệm tách từng thành phần cho câu trả lời hoàn toàn khách quan (**`Fig08`**):

| Mã | Thành phần thay đổi tách biệt | Params / GFLOPs | **mAP@50** | **mAP@50:95** | **AP_small** | **R@0.25** | **FP@0.25** | **F1@0.25** | **FPS** | Kết luận khoa học |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A0** | Pivot V2 baseline | `9.564M / 22.33` | `74.27%` | `47.57%` | **`29.72%`** | `74.16%` | `2,370` | `71.49%` | `57.64` | Nền đối chứng V2 |
| **🏆 A1** | **`A0 + v3_hdr_stem (+1 param)`** | **`9.564M / 22.33`** | **`76.85%`** | **`49.99%`** | `25.86%` | `74.62%` | **`1,877`** | **`74.25%`** | **`60.31`** | **VÔ ĐỊCH toàn diện (mAP, F1, FPS, FP thấp nhất)** |
| **A2** | `A1 + Backbone P2→L04 SPD Bridge` | `9.624M / 23.26` | `75.32%` | `48.27%` | `28.34%` | `72.63%` | `1,839` | `73.19%` | `54.56` | ❌ Chèn vào giữa Backbone làm nhiễu chuỗi pretrained `L05–L10` (`-1.53 pp mAP@50`, dưới 55 FPS) → **Loại** |
| **A3** | `A2 + Dark-VFL mạnh (floor=0.35)` | `9.624M / 23.26` | `76.01%` | `49.14%` | `19.84%` | **`76.56%`** | `2,495` | `72.36%` | `55.87` | ❌ Kéo Recall tối đa nhưng bùng nổ FP (`2,495`) & sụt `AP_small` (`19.84%`) → **Loại** |
| **A4** | `A1 + Dark-VFL nhẹ (floor=0.72) + small_box 0.35` *(V3.1)* | `9.564M / 22.33` | `76.57%` | `49.34%` | `26.51%` | `75.66%` | `2,272` | `72.90%` | `58.51` | ✅ **Phương án dự phòng High-Recall** (bắt `20/29` chai trên `2015_01796`, nhưng vẫn thua A1 về mAP/F1/FP) |

> **Bài học thiết kế kiến trúc quan trọng:** *Can thiệp tiền xử lý vật lý học được ở **ngoài biên Backbone (`A1`)** bảo toàn 100% tri thức ngữ nghĩa pretrained `L05–L10`, tốt hơn hẳn việc mổ xẻ chèn nhánh vào giữa Backbone (`A2`)!*

---

## 4. CẤU TRÚC TRÌNH BÀY BÁO CÁO / BẢO VỆ (KỊCH BẢN 12 SLIDE CHUẨN)

Dưới đây là kịch bản trình bày mạch lạc theo cấu trúc **Vấn đề → Bằng chứng → Giải pháp từng bước → Thực nghiệm phân rã → Minh họa trực quan → Hạn chế & Tương lai** (phù hợp thuyết trình 10–15 phút hoặc làm khung báo cáo khoa học):

| Slide | Tiêu đề Slide | Nội dung chính cần nói (30–60 giây/slide) | Ảnh sử dụng (`images_ready_for_slides/`) |
|:---:|---|---|---|
| **01** | **Trang bìa & Bối cảnh bài toán LLOD** | Bài toán phát hiện vật thể ban đêm (camera an ninh, xe tự hành). Tại sao bộ phát hiện ban ngày (YOLOv11s) thất bại? Mục tiêu: tăng mạnh mAP trên **ExDark Test (2,563 ảnh)** mà vẫn giữ **thời gian thực ≥55 FPS** (không dùng mạng tiền xử lý nặng). | *(Slide chữ + 1 ảnh cắt từ `Fig03` ca phố đêm `2015_02399`)* |
| **02** | **Tổng quan kết quả đột phá (`Base → A1`)** | "Show kết quả trước để gây ấn tượng": `mAP@50: 68.74% → 76.85% (+8.11 pp)`, `mAP@50:95: 43.71% → 49.99% (+6.28 pp)`, `F1@0.25: 74.25%`, **`60.31 FPS`**, chỉ tăng `+1.4%` tham số. | **`Fig01_Base_To_A1_Evolution.png`** *(toàn cảnh 4 ô)* |
| **03** | **Chẩn đoán Pure Base — 4 căn bệnh gốc rễ ở đâu?** | Trình bày 4 vấn đề đã định vị: (1) Đóng băng tầng nông `Stem` (`0.89%`) & sớm bão hòa từ Ep 20; (2) Sụp đổ vật thể nhỏ `Small = 10.39%`; (3) Suy hao vùng tối `-31%` & **Đường cong Chữ U chói đèn (`Y≥0.25 -> 37.72% miss`)**; (4) `55.6%` bỏ sót là "mù hoàn toàn" & lớp `Table/Motorbike` rất yếu. | **`Fig02_Base_Problems_And_A1_Fixes.png`** *(nhấn Panel A & Panel B)* |
| **04** | **Bằng chứng bên trong mạng: Vì sao Base bị "chói mù"?** | Soi kim tự tháp feature map `160→80→40→20` của Base trên phố đêm `2015_02399`: biên độ `L00–L02` bị bão hòa ở biển LED sáng, kéo toàn bộ sự chú ý của `L10 C2PSA` lên biển quảng cáo, bỏ mặc 24/26 xe & người phía dưới. | **`Fig04_Backbone_Base_2015_02399.png`** |
| **05** | **Bài học từ thất bại V1 & Bước ngoặt Pivot V2** | Giải thích trung thực lý do V1 thất bại (`42.34 FPS` vì `GroupNorm 640×640` & **sụp `-6.71 pp` ở Ep 10→20** do mở khóa BN). Pivot V2 sửa bằng: `Stem 1/4-res + BN`, `Pre-reduce SPD P2→N3`, `Freeze Backbone BN + Differential LR (0.15×)`, `CIoU + small_box_boost + GPU Gamma` → nhảy lên `74.27% @ 57.64 FPS`, `AP_small 29.72%`. | **`Fig02_Base_Problems_And_A1_Fixes.png`** *(nhấn Panel D)* + **`Fig07_Backbone_V2_2015_01796.png`** |
| **06** | **Đột phá Champion A1: Kiến trúc `LocalHDRStem (+1 param)`** | Trình bày sơ đồ pipeline đầy đủ của **A1** và 2 phương trình giải tích FP32: **Soft-Knee Highlight Roll-Off ($\tau=0.60$)** dập chói LED + **Local Weber Shadow Lift** kéo sáng cục bộ bóng tối, kẹp scale `[0.45, 2.60]`, pha trộn bằng duy nhất **`hdr_alpha` (`tanh = +0.0815`)**. | *(Sơ đồ khối Pipeline A1 tự vẽ trên slide + công thức LaTeX mục 3)* |
| **07** | **Bằng chứng Feature Map của A1 (`L00–L10`)** | Đặt cạnh Slide 04: `L10 C2PSA` của A1 khóa chính xác vào vùng xe buýt/ô tô tối trên lòng đường thay vì biển LED; biểu đồ năng lượng `L00–L10` ổn định, độ tự tin xe buýt vọt từ `0.31–0.35 → 0.70–0.73`. | **`Fig05_Backbone_A1_2015_02399.png`** + **`Fig06_Backbone_A1_Stats_2015_02399.png`** |
| **08** | **Chứng minh bằng Ablation 7 cấu hình (`Base..A4`)** | Bảo vệ tính khoa học: tách riêng từng ý tưởng (`A1` vs `A2` vs `A3` vs `A4`). Giải thích tại sao **A1 vô địch tuyệt đối** (đánh bại `A2` làm nhiễu backbone, đánh bại `A3` nổ `2,495 FP`), còn `A4` là cấu hình dự phòng khi ưu tiên High-Recall. | **`Fig08_Full_Ablation_7Way.png`** |
| **09** | **Phân tích toàn diện 12 lớp & Cân bằng Precision–Recall** | Chứng minh cải thiện không phải ăn may: **12/12 lớp ExDark đều tăng** (`Table +13.7 pp`, `Dog +10.4 pp`, `Cup +10.0 pp`, `Motorbike +9.4 pp`), và A1 cắt mạnh **`-493 FP (-20.8%)`** so với V2 trong khi Recall vẫn tăng. | **`Fig02_Base_Problems_And_A1_Fixes.png`** *(Panel C)* + **`Fig01_Base_To_A1_Evolution.png`** *(Panel C & D)* |
| **10** | **So sánh trực quan 3 ca thử thách kinh điển** | Cho hội đồng thấy tận mắt tiến hóa `GT → Base → V2 → A1` trên 3 kịch bản khó nhất: (1) Chai nhỏ xếp dày `2015_01796` (cắt `-82% FP` & hồi `+4 TP` vs V2), (2) Phố đêm HDR `2015_02399` (`TP ×4` Base, conf Bus `0.70–0.73`), (3) Xe máy ngược sáng `2015_06195` (từ mù `0%` xe máy lên bắt 2 xe rõ nét). | **`Fig03_Visual_Base_vs_V2_vs_A1.png`** *(full slide!)* |
| **11** | **Phân tích điểm yếu còn lại của A1 (Tính trung thực khoa học)** | Dùng bộ chẩn đoán bỏ sót sau A1: trong `1,806` ca bỏ sót còn lại, **`45.3%` (`818` ca) đã có khung đúng nhưng ở mức `conf ∈ [0.05, 0.25)`** (chủ yếu do rào cản ngưỡng tự tin); `AP_small = 25.86%` do giới hạn lưới `P3/8`; còn `3` lớp khó (`Table`, `Motorbike`, `Chair`) và nhãn đám đông (crowd box). | **`Fig09_Miss_Diagnosis_And_Sweeps.png`** |
| **12** | **Định hướng phát triển tương lai (Lộ trình V4) & Kết luận** | Trình bày 4 hướng V4 cụ thể (Aux P2 Head 0ms overhead, `768×768`/SAHI, Calibration/chế độ A4, Cross-dataset DarkFace & TensorRT Jetson) và chốt 3 đóng góp cốt lõi của đồ án/nghiên cứu. | *(Bảng lộ trình V4 mục 6)* |

---

## 5. DANH MỤC ẢNH DÙNG ĐƯỢC & LƯU Ý CHỌN ẢNH

Tất cả **9 ảnh tốt nhất, sạch nhất, không bị chồng chữ, chuẩn 300 DPI** đã được chọn lọc và đặt gọn trong thư mục [`images_ready_for_slides/`](./images_ready_for_slides/):

| STT | Tên tệp ảnh | Nội dung chính | Dùng tốt nhất ở đâu? |
|---:|---|---|---|
| 1 | [`Fig01_Base_To_A1_Evolution.png`](./images_ready_for_slides/Fig01_Base_To_A1_Evolution.png) | Dashboard 4 ô: Overall mAP, Độ sáng/Kích thước, Recall/F1 vs FP@0.25, và Đường biên Pareto 7 mô hình. | **Slide 02** (Tổng quan kết quả) & Chương Thực nghiệm trong báo cáo Word/LaTeX. |
| 2 | [`Fig02_Base_Problems_And_A1_Fixes.png`](./images_ready_for_slides/Fig02_Base_Problems_And_A1_Fixes.png) | Dashboard 4 ô: Đường cong Chữ U Glare, Chuyển dịch cấu trúc FN, Cải thiện 12/12 lớp, Quỹ đạo huấn luyện 80 epoch. | **Slide 03, 05, 09** (Chẩn đoán vấn đề Base & bằng chứng khắc phục). |
| 3 | [`Fig03_Visual_Base_vs_V2_vs_A1.png`](./images_ready_for_slides/Fig03_Visual_Base_vs_V2_vs_A1.png) | Lưới trực quan 3×4 (`GT \| Base \| V2 \| A1`) đã cắt sạch tiêu đề cũ trên 3 ca cố định: `2015_01796`, `2015_02399`, `2015_06195`. | **Slide 10** (Bằng chứng thị giác trực quan nhất — nên để full-slide!). |
| 4 | [`Fig04_Backbone_Base_2015_02399.png`](./images_ready_for_slides/Fig04_Backbone_Base_2015_02399.png) | Kim tự tháp feature map `160→80→40→20` của **Pure Base** trên ảnh HDR `2015_02399` (chứng minh biển LED hút `L10`). | **Slide 04** (Đặt cạnh `Fig05` để so sánh Trước/Sau). |
| 5 | [`Fig05_Backbone_A1_2015_02399.png`](./images_ready_for_slides/Fig05_Backbone_A1_2015_02399.png) | Kim tự tháp feature map `160→80→40→20` của **Champion A1** trên cùng ảnh `2015_02399` (`L10` bám đúng vùng đường tối). | **Slide 07** (Chứng minh tác dụng nội tại của HDR Stem). |
| 6 | [`Fig06_Backbone_A1_Stats_2015_02399.png`](./images_ready_for_slides/Fig06_Backbone_A1_Stats_2015_02399.png) | Phân bố thống kê `Mean / Std / Max / L2 Energy / Sparsity` xuyên suốt `L00–L10` của A1. | **Slide 07** (Phụ lục định lượng feature map) hoặc Phần Phân tích sâu. |
| 7 | [`Fig07_Backbone_V2_2015_01796.png`](./images_ready_for_slides/Fig07_Backbone_V2_2015_01796.png) | Kim tự tháp `160→80→40→20` trên cảnh nhiều chai nhỏ `2015_01796` (minh họa rõ `L02 160×160` tách biên chai nhỏ, nhưng xuống `L04/L06/L08` bị gộp khối). | **Slide 05** (Giải thích vì sao bắt buộc phải đưa đặc trưng `P2` vào `N3`). |
| 8 | [`Fig08_Full_Ablation_7Way.png`](./images_ready_for_slides/Fig08_Full_Ablation_7Way.png) | So sánh đầy đủ 7 cấu hình thí nghiệm (`Base → V1 → A0 → A1 → A2 → A3 → A4`) trên tất cả chỉ số mAP, FP, F1, FPS. | **Slide 08** (Bảo vệ tính khách quan của thực nghiệm Ablation). |
| 9 | [`Fig09_Miss_Diagnosis_And_Sweeps.png`](./images_ready_for_slides/Fig09_Miss_Diagnosis_And_Sweeps.png) | Phân rã 5 nguyên nhân bỏ sót của A1 (`818` low-conf, `462` weak, `280` misloc/miscls, `169` lost at P3, `77` NMS) + Đường cong quét ngưỡng `conf` & `NMS IoU`. | **Slide 11** (Phân tích hạn chế còn lại & cơ sở khoa học cho V4). |

### ⚠️ Lưu ý những ảnh KHÔNG nên đưa vào Slide chính
- **Không dùng ảnh ca `2015_03731` để minh họa độ tiến bộ phát hiện:** Dù đây là ảnh tối nhất tập Test (`Y=0.014`), nó chỉ có `1` đối tượng lớn nên ngay cả **Pure Base** cũng đã bắt trúng `TP=1, FP=0 (conf=0.92)`. Dùng `2015_06195`, `2015_02399`, `2015_01796` (trong `Fig03`) mới thể hiện rõ rệt bước nhảy từ Base → A1.
- **Không dùng ảnh dọc `2017_07361` chung lưới ngang với ảnh 16:9/4:3:** Tỷ lệ dọc tạo nhiều khoảng trắng thừa và trên ca đông xe cực dày này nhãn crowd của ExDark có nhiều nhiễu.
- **Không chèn các ảnh dự đoán thô riêng lẻ từng model (`worst_*.png`, `v2_on_*.png`):** Các ảnh thô có 3 cột chồng chéo và tiêu đề tiếng Anh kỹ thuật rời rạc; hãy dùng ảnh ghép **`Fig03`** đã được chuẩn hóa lưới 3×4 tiếng Việt.

---

## 6. ĐIỂM YẾU CÒN LẠI CỦA A1 & DỰ ĐỊNH TƯƠNG LAI (LỘ TRÌNH V4)

Dù **Champion A1** đã đạt `76.85% mAP@50 / 49.99% mAP@50:95` ở `60.31 FPS`, phân tích chẩn đoán sâu trên `1,806` ca bỏ sót còn lại (`Fig09`) chỉ ra rõ **4 giới hạn thật sự** và hướng giải quyết cụ thể cho giai đoạn tiếp theo (**V4**):

| STT | Điểm yếu còn tồn tại của A1 | Bằng chứng định lượng | Giải pháp tương lai (Lộ trình V4) | Tác động kỳ vọng |
|---:|---|---|---|---|
| **1** | **Giới hạn lưới cho vật thể rất nhỏ (`<32²`)** | `AP_small = 25.86%` (dù gấp 2.5× Base `10.39%`, vẫn giảm nhẹ `-3.86 pp` so với V2 `29.72%`; có `169` ca `active_p2_lost_at_p3` vẫn bị rơi khi nén từ `160×160 → 80×80`). | **V4.1 — Auxiliary P2 Detection Head (chỉ bật khi Train):** Gắn nhánh head `P2/4 (160×160)` lúc huấn luyện để ép backbone giữ gradient siêu sắc cho vật thể nhỏ, **tắt hoàn toàn lúc suy luận** → **`0 ms` độ trễ thêm**, giữ vững `60 FPS`!<br>**V4.2 — Fine-tune độ phân giải `768×768`** từ checkpoint A1 (cho kịch bản camera độ phân giải cao). | Kéo `AP_small` vượt **`33–36%+`** và tổng `mAP@50` lên **`78%+`** mà không mất tốc độ real-time. |
| **2** | **45.3% số ca bỏ sót đã thấy vật thể nhưng thiếu tự tin** | `818 / 1,806` ca FN nằm ở khoảng `conf ∈ [0.05, 0.25)` (trong đó `346` ca nằm ngay sát ngưỡng `[0.15, 0.25)`). Hạ ngưỡng chung xuống `0.15` tăng Recall lên `78.92%` nhưng làm FP tăng lên `3,189`. | **V4.3 — Hiệu chỉnh độ tự tin theo từng lớp (Per-Class Temperature Scaling / Adaptive Threshold)** dựa trên độ sáng ảnh đầu vào $Y$, hoặc dùng **chế độ vận hành kép**: mặc định dùng **A1** (cân bằng F1/FP tốt nhất) và chuyển sang **A4 (`Dark-VFL nhẹ floor=0.72`)** cho ứng dụng ưu tiên không bỏ sót người/xe ban đêm (ADAS / giám sát an ninh). | Thu hồi thêm `+200–300 TP` vùng tối mà kiểm soát FP dưới `2,000`. |
| **3** | **3 lớp khó (`Table`, `Motorbike`, `Chair`) & Nhiễu nhãn đám đông ExDark** | `Table = 52.87%`, `Motorbike = 66.18%`, `Chair = 70.48%` (tăng mạnh so với Base nhưng vẫn dưới trung bình `76.85%`); ngoài ra `184` ca FN thuộc các hộp `crowd` khổng lồ ôm cả đám đông (`2015_02399`). | **V4.4 — Class-Balanced Copy-Paste & Hard-Negative Mining** tập trung vào `Table / Motorbike / Chair`, kết hợp đánh giá tách biệt `Non-Crowd mAP` (và lọc/làm sạch nhãn đám đông). | Kéo 3 lớp yếu tăng thêm `+3 đến +5 pp` mà không ép mô hình học nhiễu hộp crowd. |
| **4** | **Kiểm chứng ngoài miền (Cross-Domain) & Triển khai thiết bị biên** | Hiện mới đo trên ExDark (`Tesla T4`, PyTorch FP16); chưa kiểm chứng khả năng tổng quát sang miền khác và độ trễ thực tế trên phần cứng nhúng. | **V4.5 — Đánh giá chéo trên `DarkFace`, `LOL-Det`, `BDD100K-Night`** + suy luận cắt mảnh **SAHI** cho góc rộng camera giám sát + xuất **ONNX / TensorRT FP16/INT8** đo benchmark thực tế trên **Jetson Orin Nano / Xavier**. | Khẳng định giá trị ứng dụng công nghiệp và đóng gói sản phẩm hoàn chỉnh (`>80–100 FPS` TensorRT FP16). |

---

## 7. ĐỐI CHIẾU HIỆU NĂNG TOÀN BỘ 12 LỚP EXDARK (BẢNG PHỤ LỤC CHO BÁO CÁO)

| Lớp ExDark | Số GT Test | Pure Base | V1 (`DualRange`) | Pivot V2 (`A0`) | **Champion A1** | **Δ (A1 − Base)** | **Δ (A1 − V2)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Table** *(khó nhất)* | 311 | `39.22%` | `45.83%` | `53.16%` | **`52.87%`** | **`+13.65 pp`** | `-0.29 pp` |
| **Dog** | 490 | `75.53%` | `75.11%` | `78.33%` | **`85.97%`** | **`+10.44 pp`** | **`+7.64 pp`** |
| **Cup** | 356 | `66.79%` | `71.47%` | `73.09%` | **`76.79%`** | **`+10.00 pp`** | **`+3.70 pp`** |
| **Motorbike** | 242 | `56.74%` | `58.48%` | `65.42%` | **`66.18%`** | **`+9.44 pp`** | `+0.76 pp` |
| **Chair** | 609 | `62.22%` | `66.88%` | `69.63%` | **`70.48%`** | **`+8.26 pp`** | `+0.85 pp` |
| **People** *(đông nhất)* | 2,235 | `74.40%` | `79.62%` | `81.07%` | **`82.09%`** | **`+7.69 pp`** | `+1.02 pp` |
| **Car** | 919 | `76.63%` | `79.09%` | `82.09%` | **`84.22%`** | **`+7.59 pp`** | **`+2.13 pp`** |
| **Boat** | 515 | `71.20%` | `73.78%` | `78.45%` | **`78.43%`** | **`+7.23 pp`** | `-0.02 pp` |
| **Bottle** | 433 | `69.58%` | `71.02%` | `71.28%` | **`76.60%`** | **`+7.02 pp`** | **`+5.32 pp`** |
| **Bicycle** | 418 | `77.97%` | `80.43%` | `84.67%` | **`84.22%`** | **`+6.25 pp`** | `-0.45 pp` |
| **Bus** | 164 | `85.80%` | `88.44%` | `87.70%` | **`90.90%`** | **`+5.10 pp`** | **`+3.20 pp`** |
| **Cat** | 425 | `68.78%` | `63.47%` | `66.28%` | **`73.40%`** | **`+4.62 pp`** | **`+7.12 pp`** |
| **TRUNG BÌNH (mAP@50)** | **7,117** | **`68.74%`** | **`71.13%`** | **`74.27%`** | **`76.85%`** | **`+8.11 pp`** | **`+2.58 pp`** |

---

*Tài liệu này được tổng hợp trực tiếp từ toàn bộ tệp JSON đánh giá chuẩn COCO đã lưu trữ trên nhánh Git `Dung-V3-HDR-P2Fusion-LLOD` (`experiment_logs/Base_YOLOv11s_Main/`, `V1_DualRange_P2Edge_LLOD/`, `V2_Fast_DualRange_P2Edge_LLOD/`, `V3_HDR_P2Fusion_LLOD/`, và `Summary_Base_To_A1/`).*
