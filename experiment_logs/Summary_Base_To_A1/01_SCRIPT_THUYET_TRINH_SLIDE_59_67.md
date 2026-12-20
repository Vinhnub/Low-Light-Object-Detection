# KỊCH BẢN THUYẾT TRÌNH (SPEAKER SCRIPT): SLIDE 59 ĐẾN SLIDE 67
**Bộ slide Canva:** `Lowlight` (`https://www.canva.com/design/DAHaQ0R7Vbo/KY5XZlImsCuLPJjLYfZM6A/edit`)
**Phạm vi:** Slide 59 → Slide 67 (9 slide — nối tiếp từ Slide 58 `IGEL-YCDa` và kết thúc dẫn sang Slide 68 `Cảm ơn / Q&A`)
**Tổng thời lượng dự kiến:** **6.5 – 8 phút** *(trung bình 40–55 giây/slide)*

---

## SLIDE 59 — Tổng quan hành trình nâng cấp: `Pure Base → V1 → Pivot V2 → Champion A1`
**Ảnh trên slide:** `Fig01_Base_To_A1_Evolution.png` (Dashboard 4 ô: A–D)  
**Thời lượng:** ~55 giây

### Lời thoại thuyết trình
> "Ở slide trước, nhánh thử nghiệm `IGEL-YCDa` đã đưa độ chính xác lên `73.66% mAP@50`. Từ đó, câu hỏi đặt ra là: *liệu chúng ta có thể đẩy trần hiệu năng vượt xa mức 74%, tiến sát 77% trên ExDark Test mà vẫn giữ tốc độ thời gian thực trên 55 FPS hay không?*
>
> Để làm được điều đó, nhóm quay về xây dựng lại từ mốc đối chứng sạch **Pure Base YOLOv11s** (`68.74% mAP@50`), chẩn đoán tận gốc từng điểm nghẽn và nâng cấp tuần tự qua 3 thế hệ: **V1 → Pivot V2 → Champion A1**.
>
> **[Chỉ ô A — góc trên bên trái]:** Kết quả cuối cùng, mô hình vô địch **Champion A1** — cột màu xanh ngọc — đạt **`76.85% mAP@50`** (tăng **+8.11 điểm phần trăm** so với Base và vượt **+3.19 điểm** so với `IGEL-YCDa`), **`mAP@75` đạt `55.30%`** và **`mAP@50:95` chạm ngưỡng `49.99%`**.
>
> **[Chỉ ô B — góc trên bên phải]:** Mức tăng diễn ra đều trên mọi mức độ tối, trong đó ảnh **cực tối (ExtDark)** tăng từ `67.7%` lên `74.6%`, còn **vật thể nhỏ dưới 32×32 pixel** bứt phá từ `10.4%` lên `25.9%` — gấp 2.5 lần Base.
>
> **[Chỉ ô C — góc dưới bên trái]:** Điểm đắt giá nhất nằm ở ngưỡng vận hành `conf = 0.25`: so với Pivot V2 vốn bị phình báo động giả lên `2,370 FP`, **A1 cắt giảm ngay 493 FP (giảm gần 21%)** nhưng Recall vẫn tiếp tục tăng lên `74.62%`, đẩy **F1 đạt đỉnh `74.25%`**.
>
> **[Chỉ ô D — góc dưới bên phải]:** Trên đường biên Pareto giữa tốc độ và độ chính xác, ngôi sao xanh **Champion A1** đứng ở vị trí tối ưu tuyệt đối: **`76.85% mAP@50` ở tốc độ `60.3 FPS` trên Tesla T4** — nằm gọn trong vùng thời gian thực trên 55 FPS mà chỉ tăng thêm đúng **1.4% tham số**."

---

## SLIDE 60 — Chẩn đoán gốc rễ vấn đề của Base & Bằng chứng khắc phục
**Ảnh trên slide:** `Fig02_Base_Problems_And_A1_Fixes.png` (Dashboard 4 ô: A–D)  
**Thời lượng:** ~60 giây

### Lời thoại thuyết trình
> "Vì sao chúng tôi lại thiết kế ra A1 như vậy? Slide này tóm tắt **4 phát hiện chẩn đoán cốt lõi** khi mổ xẻ Pure Base.
>
> **[Chỉ ô A — góc trên bên trái]:** Phát hiện bất ngờ nhất là **'Đường cong Chữ U' theo độ sáng vùng vật thể**. Thông thường ta nghĩ vùng càng tối càng dễ bỏ sót; nhưng với Base, tỷ lệ bỏ sót ở vùng cực tối là `35.49%`, thấp nhất ở vùng rất tối (`31.66%`), và **bật tăng lên mức tệ nhất `37.72%` ngay cạnh các nguồn sáng chói như đèn pha và biển LED (`Y ≥ 0.25`)**. Chính nghịch lý chói đèn này là động lực trực tiếp để chúng tôi thiết kế khối tiền xử lý HDR cục bộ cho A1, kéo tổng tỷ lệ bỏ sót giảm tới `8.43 điểm phần trăm`.
>
> **[Chỉ ô B — góc trên bên phải]:** Nhìn vào cấu trúc bỏ sót (FN): ở Base, có tới **`1,338` vật thể (56%)** bị *'mù hoàn toàn'*. Sang đến A1, nhóm mù tối này **giảm 65.5%, chỉ còn `462` ca**; còn gần một nửa số ca bỏ sót còn lại (`818` ca, mảng màu vàng) thực chất mô hình **đã nhìn thấy vật thể**, chỉ là độ tự tin còn nằm dưới ngưỡng `0.25`.
>
> **[Chỉ ô C — góc dưới bên trái]:** Sự cải thiện hoàn toàn không bị lệch lớp — **cả 12/12 lớp ExDark đều tăng mạnh**, nổi bật nhất là những lớp khó nhất ban đêm như `Table (+13.7%)`, `Dog (+10.4%)`, `Cup (+10.0%)` và `Motorbike (+9.4%)`.
>
> **[Chỉ ô D — góc dưới bên phải]:** Cuối cùng, về động lực học huấn luyện: Base đi ngang rất sớm từ epoch 20 vì learning rate tụt nhanh khiến tầng nông hầu như không dịch chuyển khỏi trọng số ban ngày (`0.89%`). Khi sang **V1**, việc không khóa `BatchNorm` của backbone đã gây cú sụp `-6.71 điểm` ngay từ epoch 10 sang epoch 20. Bài học này giúp **Pivot V2** áp dụng *đóng băng BN + Differential LR* cho đường học phẳng mượt, và tạo bệ phóng để **A1** chỉ cần thêm **đúng 1 tham số `hdr_alpha`** đã vọt lên đường đỉnh `76.85%` ngay từ epoch 10."

---

## SLIDE 61 — So sánh trực quan trên 3 ca thử thách kinh điển (`GT → Base → V2 → A1`)
**Ảnh trên slide:** `Fig03_Visual_Base_vs_V2_vs_A1.png` (Lưới 3 hàng × 4 cột)  
**Thời lượng:** ~55 giây

### Lời thoại thuyết trình
> "Những con số đó thể hiện ra mắt thường như thế nào? Đây là 3 kịch bản khó đại diện nhất của ExDark, đánh giá cùng ngưỡng `0.25`: khung **xanh ngọc là bắt đúng (TP)**, **đỏ là báo động giả (FP)**, và **vàng là bỏ sót (MISS)**.
>
> **[Chỉ Hàng 1 — 2015_01796, kệ 29 chai nhỏ]:** Ở cột Base, dù bắt được 20 chai nhưng mô hình xả ra tới **17 khung đỏ báo động giả**, thậm chí nhận nhầm cả chai bên trái thành `People`. Pivot V2 cắt sạch 76% FP nhưng lại trở nên quá dè dặt, tụt xuống `11 TP`. Đến cột phải cùng **Champion A1**, độ tương phản cục bộ giúp hồi lại **`15 TP`** mà FP giảm sâu hơn nữa, **chỉ còn `3`** — giảm 82% nhiễu so với Base.
>
> **[Chỉ Hàng 2 — 2015_02399, phố đêm HDR chói biển LED]:** Đây là ca tiêu biểu nhất cho bài toán chói đèn: Base gần như mù hoàn toàn vùng đường tối, chỉ bắt được **`2/26`** vật thể. V2 tăng gấp 3.5 lần lên `7 TP`, nhưng 2 chiếc xe buýt lớn trong bóng tối vẫn rất thiếu tự tin (`0.31` và `0.35`). **A1** nâng lên **`8 TP` (gấp 4 lần Base)** và đáng chú ý là **kéo độ tự tin của cả 2 xe buýt tối vọt gấp đôi lên `0.70` và `0.73`**.
>
> **[Chỉ Hàng 3 — 2015_06195, gara xe máy ngược sáng]:** Với lớp khó `Motorbike`, Base **bỏ sót 100% xe máy** trong bóng tối và báo nhầm 2 khung đỏ. V2 và A1 đều bắt rõ 2 xe máy phía trước và giảm một nửa FP; riêng A1 nhờ nén chói vùng cửa sổ phía trên đã kéo độ tự tin chiếc xe bên phải từ `0.35` lên `0.49`."

---

## SLIDE 62 — Bên trong mạng Pure Base: Vì sao Base bị "chói mù" trên ảnh HDR?
**Ảnh trên slide:** `Fig04_Backbone_Base_2015_02399.png` (Kim tự tháp Feature Map Base trên `2015_02399`)  
**Thời lượng:** ~40 giây

### Lời thoại thuyết trình
> "Để hiểu nguyên nhân sâu xa bên trong mạng thần kinh của ca phố đêm `2015_02399` vừa rồi, chúng tôi trích xuất toàn bộ **kim tự tháp đặc trưng từ tầng nông `160×160` xuống tầng sâu `20×20`** của **Pure Base**.
>
> **[Chỉ cột `L02` và `L04` hàng đầu]:** Ở các tầng nông `L02 (160×160)` và `L04 (80×80)`, biên độ kích hoạt mạnh nhất (màu đỏ cam) dồn đặc vào mảng biển quảng cáo LED trắng sáng phía trên, còn năng lượng ở `L04` tụt xuống rất thấp (`0.284`).
>
> **[Chỉ cột phải cùng `L10 C2PSA (20×20)` — hàng trên cùng]:** Hậu quả nghiêm trọng nhất nằm ở góc trên bên phải — tầng tự chú ý sâu nhất **`L10 C2PSA`**: toàn bộ vùng chú ý nóng rực của Base bị **hút dính lên biển quảng cáo LED**, trong khi toàn bộ lòng đường tối có xe buýt, ô tô và người đi bộ phía dưới lại lạnh ngắt màu xanh lam. Nói cách khác, Base đã bị **nguồn sáng chói 'cướp mất' sự chú ý** ngay từ đầu mạng."

---

## SLIDE 63 — Bên trong mạng Champion A1: `+1 tham số HDR Stem` giải cứu vùng chú ý
**Ảnh trên slide:** `Fig05_Backbone_A1_2015_02399.png` (Kim tự tháp Feature Map A1 trên `2015_02399`)  
**Thời lượng:** ~50 giây

### Lời thoại thuyết trình
> "Và đây là **chính bức ảnh đó** khi đi qua **Champion A1**!
>
> Trước khi đưa ảnh vào tầng `L00`, A1 chỉ gắn thêm khối giải tích **`LocalHDRStem`** với **duy nhất 1 tham số học được `hdr_alpha`** (khởi tạo bằng 0 để giữ nguyên tri thức COCO, sau huấn luyện hội tụ tự nhiên tại `tanh = +0.0815`). Khối này làm đúng 2 việc dựa trên vật lý ánh sáng:
> 1. **Nén chói mềm (Soft-Knee Roll-Off ở ngưỡng `0.60`)** để hãm bớt độ bão hòa của biển LED sáng gắt.
> 2. **Nâng bóng tối cục bộ theo định luật Weber** — chỉ kéo biên cạnh ở vùng tối sâu và kẹp hệ số phóng đại trong `[0.45, 2.60]` để không nổ nhiễu ISO.
>
> **[Chỉ cột phải cùng `L10 C2PSA (20×20)` — hàng 1 và hàng 3 PCA-RGB]:** Hãy đối chiếu ngay cột phải cùng với slide trước: vùng nóng đỏ-cam ở `L10` đã **rời khỏi biển LED và đổ xuống phủ trọn lòng đường tối** nơi xe buýt và ô tô đang di chuyển! Ở bản đồ PCA hàng dưới cùng, mạng tách rạch ròi nửa trên là nền tòa nhà xanh lục và nửa dưới màu đỏ hồng rực rỡ là tiền cảnh giao thông. Chỉ **+1 tham số vật lý** đã thay đổi hoàn toàn bản đồ chú ý của toàn bộ mạng sâu."

---

## SLIDE 64 — Sức khỏe kích hoạt `L00 → L10` của A1 & Nút thắt cố hữu ở `L04`
**Ảnh trên slide:** `Fig06_Backbone_A1_Stats_2015_02399.png` (Thống kê định lượng từng tầng `L00–L10` của A1)  
**Thời lượng:** ~35 giây

### Lời thoại thuyết trình
> "Về mặt định lượng nội tại, biểu đồ này kiểm tra sức khỏe kích hoạt qua toàn bộ 11 tầng backbone của Champion A1 trên cùng ảnh đêm `2015_02399`.
>
> **[Chỉ cột `Sparsity` và `Max` bên phải]:** Toàn mạng vận hành rất khỏe: tỷ lệ neuron chết (`Sparsity`) cực thấp chỉ từ `0.6%` đến `6.3%`, và giá trị đỉnh `Max` từ `L03` đến `L10` ổn định quanh `5.2–5.9` — không hề bị bão hòa hay bùng nổ tín hiệu.
>
> **[Chỉ thanh màu xanh lá ở dòng `L04 C3k2 (80×80)`]:** Tuy nhiên, biểu đồ cũng phơi bày rất rõ một nút thắt cấu trúc của dòng YOLOv11s: năng lượng `L2` rơi xuống **đáy thấp nhất toàn backbone ngay tại tầng `L04 (80×80)` — chỉ còn `0.2706`**, sụt hơn một nửa so với tầng `L02 (160×160)` ngay phía trên (`0.5619`). Đây chính là manh mối dẫn chúng ta tới bài toán vật thể nhỏ ở slide kế tiếp."

---

## SLIDE 65 — Phân tích Feature Map vật thể nhỏ (`2015_01796`): Vì sao cần cầu nối `P2 → N3`?
**Ảnh trên slide:** `Fig07_Backbone_V2_2015_01796.png` (Kim tự tháp Feature Map trên cảnh 29 chai nhỏ `2015_01796`)  
**Thời lượng:** ~45 giây

### Lời thoại thuyết trình
> "Cảnh kệ 29 chai nhỏ xếp sát nhau trong bóng tối này minh họa trực quan nhất cho nút thắt vừa nêu.
>
> **[Quét tay từ trái sang phải qua 4 cột `160 → 80 → 40 → 20`]:**
> - Ở tầng nông **`L02 (160×160, mỗi ô lưới 4×4 pixel)`**, biên cạnh của từng thân chai riêng lẻ vẫn tách bạch rất sắc nét.
> - Nhưng xuống tới **`L04 (80×80)`**, năng lượng sụt xuống đáy (`0.287`) làm biên chai nhòe đi; còn xuống **`L06 (40×40)`** và **`L10 (20×20)`** — nhìn vào ô lưới `20×20` màu cam ở hàng giữa — cả dãy 29 chai đã bị **gộp thành một khối duy nhất** do kích thước ô lưới tới `32×32 pixel`.
>
> Chính vì YOLOv11s gốc chỉ lấy đặc trưng từ `P3/8` trở xuống mà bỏ qua `P2/4`, việc chúng tôi thiết kế **cầu nối siêu nhẹ `P2 (160×160) → N3 (80×80)`** dùng lớp nén kênh `128→32` trước khi biến đổi không gian `SPD-Conv 2×2` là bước quyết định: vừa giảm `4 lần` chi phí tính toán so với V1 để giữ `60 FPS`, vừa đưa trọn vẹn biên cạnh sắc nét của tầng `160×160` xuống cứu các vật thể nhỏ."

---

## SLIDE 66 — Kiểm chứng khoa học qua thực nghiệm phân rã 7 bước (Isolated Ablation)
**Ảnh trên slide:** `Fig08_Full_Ablation_7Way.png` (Ablation 7 cấu hình `Base → V1 → A0 → A1 → A2 → A3 → A4`)  
**Thời lượng:** ~55 giây

### Lời thoại thuyết trình
> "Để chứng minh từng cải tiến đều đóng góp thật chứ không phải ghép thừa, chúng tôi thực hiện **thực nghiệm phân rã 7 bước** hoàn toàn tách biệt trên cùng tập ExDark Test.
>
> **[Chỉ ô A & ô B — hai ô phía trên]:** Bắt đầu từ nền **A0 (Pivot V2: `74.27%`)**:
> - **Bước A1 (`+HDR Stem`, chỉ +1 tham số):** Lập tức nhảy lên đỉnh **`76.85% mAP@50`**, **`49.99% mAP@50:95`**, và cắt mạnh báo động giả xuống còn `1,877 FP` (`F1 = 74.25%`).
> - **Bước A2 (thử chèn thêm nhánh `P2 → L04` vào giữa Backbone):** Dù kéo nhẹ `AP_small` lên `28.3%`, nhưng việc can thiệp vào giữa chuỗi trọng số pretrained `L05–L10` làm **tụt `-1.53 điểm mAP@50`** xuống `75.32%` và đẩy tốc độ rớt dưới chuẩn 55 FPS (`54.6 FPS`) → **Loại**.
> - **Bước A3 (bật thêm hàm loss `Dark-VFL` mạnh `floor=0.35`):** Đẩy Recall lên cao nhất (`76.56%`) nhưng gây **bùng nổ `2,495 FP`** và làm `AP_small` sụp xuống `19.8%` → **Loại**.
> - **Bước A4 (V3.1 — giữ kiến trúc sạch của A1 + `Dark-VFL` nhẹ `floor=0.72`):** Không làm hỏng mô hình (`76.57% mAP@50`, `58.5 FPS`, Recall `75.66%`), là phương án dự phòng tốt khi ưu tiên không bỏ sót.
>
> **[Chỉ ô D — góc dưới bên phải]:** Tổng kết trên biểu đồ Pareto `FPS vs. mAP@50:95`, **A1 (chấm xanh lá cao nhất, phải nhất)** là nhà vô địch toàn diện và mang lại một bài học kiến trúc rất đẹp: *can thiệp vật lý nhẹ ở ngoài biên Backbone bảo toàn tri thức pretrained hiệu quả hơn nhiều so với việc mổ xẻ chèn nhánh vào giữa Backbone.*"

---

## SLIDE 67 — Chẩn đoán điểm yếu còn lại của A1, Hướng phát triển V4 & Kết luận
**Ảnh trên slide:** `Fig09_Miss_Diagnosis_And_Sweeps.png` (Phân rã MISS + Quét ngưỡng Conf/NMS + 12 lớp)  
**Thời lượng:** ~60 giây *(chuyển mượt sang Slide 68 Q&A)*

### Lời thoại thuyết trình
> "Khép lại phần thực nghiệm, chúng tôi nhìn thẳng vào **những giới hạn còn lại của Champion A1** thông qua bộ công cụ chẩn đoán 1,806 ca bỏ sót còn lại, từ đó vạch rõ lộ trình phát triển tiếp theo (**V4**):
>
> **[Chỉ ô A — góc trên bên trái]:** Nguyên nhân lớn nhất — chiếm tới **`45.3%` (`818` ca, cột cam)** — không phải do mô hình không thấy vật thể, mà là **đã dự đoán đúng nhưng độ tự tin bị rơi dưới ngưỡng `0.25`** (`[0.05, 0.25)`). Trong khi đó, chỉ có **`77` ca (`4.3%`)** bị NMS loại, và **`169` ca (`9.4%`)** có tín hiệu ở `P2` nhưng mất khi xuống `P3`.
>
> **[Chỉ ô B — góc trên bên phải]:** Đường cong quét ngưỡng xác nhận **NMS không phải điểm nghẽn** (nới IoU chỉ thêm `+11 TP` nhưng tốn `+294 FP`), còn điểm cân bằng tối ưu nhất của A1 đạt **`F1 = 74.82%` tại `conf = 0.30`**.
>
> **[Chỉ ô C — phía dưới]:** Về phân bố 12 lớp, A1 bứt phá mạnh ở hầu hết các lớp như `Dog (+7.6%)`, `Cat (+7.1%)`, `Bottle (+5.3%)` so với V2, nhưng vẫn còn 3 lớp khó dưới mức trung bình là **`Table (52.9%)`**, **`Motorbike (66.2%)`** và **`Chair (70.5%)`**.
>
> Từ chẩn đoán định lượng này, **3 hướng phát triển V4** của nhóm rất rõ ràng:
> 1. **Gắn nhánh Auxiliary `P2/4` chỉ bật khi huấn luyện** để cứu `169` ca mất ở `P3` và đẩy `AP_small` vượt `33–35%` mà **không tốn thêm `0 ms` độ trễ khi suy luận**.
> 2. **Hiệu chỉnh ngưỡng tự tin thích nghi theo độ sáng/từng lớp** (hoặc chuyển chế độ dự phòng `A4` cho bài toán ưu tiên Recall) nhằm thu hồi nhóm `818` ca thiếu tự tin.
> 3. **Mở rộng kiểm chứng chéo sang `DarkFace`, `BDD100K-Night`** và tối ưu xuất **TensorRT FP16** trên thiết bị biên như Jetson Orin.
>
> **[Chuyển sang Slide 68 — Cảm ơn & Q&A]:** Tóm lại, chỉ bằng thiết kế tối giản dựa trên chẩn đoán vật lý và phân rã nghiêm ngặt, **Champion A1** đã nâng hiệu năng YOLOv11s trên ExDark từ **`68.74%` lên `76.85% mAP@50`** ở **`60.3 FPS`**. Phần trình bày của nhóm xin kết thúc tại đây — cảm ơn thầy/cô và các bạn đã lắng nghe, nhóm rất mong nhận được câu hỏi và góp ý ạ!"

---

## PHỤ LỤC: 3 CÂU HỎI HỘI ĐỒNG HAY HỎI NHẤT (TRẢ LỜI NHANH 20 GIÂY)

1. **Hỏi:** *"Tại sao `LocalHDRStem` chỉ có 1 tham số mà lại tăng mạnh tới `+2.58 pp mAP@50` và giảm gần 500 FP, không sợ bị overfitting hay sao?"*
   - **Trả lời:** *"Chính vì chỉ có **1 tham số vô hướng `hdr_alpha`** điều khiển công thức vật lý giải tích (Soft-Knee Roll-Off + Weber Shadow Lift) nên mô-đun **hầu như không thể overfit**! Độ tự do cực thấp giúp nó tổng quát hóa tốt ngay trên tập Test (giảm mạnh FP từ `2,370 → 1,877`), đồng thời khởi tạo bằng `0` nên bảo toàn 100% đặc trưng pretrained COCO."*

2. **Hỏi:** *"Tại sao `AP_small` của A1 (`25.86%`) lại hơi thấp hơn Pivot V2 (`29.72%`) dù tổng `mAP@50` tăng mạnh?"*
   - **Trả lời:** *"Do hai nguyên nhân: thứ nhất tập ExDark Test chỉ có `264` vật thể nhỏ (`<32²`) nên độ biến động phương sai lớn hơn nhóm Medium/Large; thứ hai, V2 xả nhiều hộp dự đoán hơn (`2,370 FP`) nên ăn thêm điểm Recall ở vật thể nhỏ, trong khi A1 chọn ngưỡng bảo thủ hơn để cắt `-493 FP`, giúp cả `Medium (+1.41 pp)`, `Large (+2.38 pp)` và tổng `mAP@50 (+2.58 pp)` đều vượt trội. Để kéo `AP_small` vượt hẳn `33%+` mà không tăng FP, V4 sẽ dùng Auxiliary P2 Head chỉ bật lúc train."*

3. **Hỏi:** *"Tại sao mô hình A1 lại đạt `best_mAP50` sớm ngay ở Epoch 10?"*
   - **Trả lời:** *"Vì chúng tôi áp dụng **Staged Fine-Tuning**: đóng băng Backbone trong `8 epoch` đầu (giữ nguyên thống kê BN) để HDR Stem, cầu `P2→N3` và Neck/Head thích nghi sạch với ảnh tối trước, rồi mới mở khóa nhẹ Backbone với `LR = 0.15×` từ epoch 9. Nhờ vậy mạng hội tụ rất nhanh ở epoch 10 (`Val 80.33% / Test 76.85%`) và giữ ổn định mượt đến epoch 40 (`Val 79.72%`, `mAP@50:95` tiếp tục nhích lên) mà không hề bị cú sụp `-6.71 pp` như V1."*
