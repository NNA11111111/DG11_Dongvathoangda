# DG11: giả thuyết cho mạng được học lại (fine-tune), ghi trước khi có kết quả

- **Thời điểm ghi:** 26/12/2026, 04:33 (giờ Việt Nam). Notebook đợt 6 chưa chạy, chưa có mạng nào được học lại.
- **Tệp này là bản mới.** Hai tệp `GIA_THUYET_DAT_TRUOC.md` (H1, H2) và `GIA_THUYET_SERENGETI.md` (H3, H4) giữ nguyên, không sửa.
- **Muốn có mốc thời gian độc lập:** gửi tệp này cho mentor qua email trước khi mở kết quả.

## Đã biết gì khi ghi

Tất cả kết quả trước đây là của **mạng đóng băng**: chỉ học lớp phân loại cuối, thân mạng giữ nguyên.

- **Đệm 100% so với 15%, 53 vị trí Caltech:** ViT-S −5,25 điểm, ResNet-50 −4,73 điểm. H5 đặt ra từ kết quả này.
- **Đệm 100% so với 15%, 44 vị trí Serengeti:** ViT-S +1,14 điểm, ResNet-50 +0,72 điểm, đều chưa rõ.
- **Chín độ rộng cùng bỏ phiếu so với mức 15%:** ViT-S +1,58 điểm ở 53 vị trí và +2,10 ở Serengeti; ResNet-50 +0,68 và +2,23. Đây là thăm dò, nghĩ ra sau khi có kết quả. H6 đặt ra từ đây, nhưng dùng bốn độ rộng và lấy trung bình xác suất thay cho bỏ phiếu.
- **Các vị trí kiểm này đã dùng nhiều lần với mạng đóng băng.** Vì vậy H5, H6 là dự đoán về **mạng mới**, không phải về vị trí mới. Bài phải ghi rõ điều này.

## Dữ liệu

Giữ nguyên các danh sách đã chốt, không thêm bớt vùng cắt nào.

| Bộ ảnh | Học | Kiểm chính |
|---|---|---|
| Caltech | 12.617 vùng, 10 vị trí (tập học CCT20) | 53 vị trí mới có từ 20 vùng |
| Serengeti | 15.433 vùng, 178 vị trí | 44 vị trí mới có từ 20 vùng |

Chấm thêm 9 vị trí mới của TRANS Test và 10 vị trí đã biết của CIS Test. Hai tập này chỉ báo, không nằm trong giả thuyết.

## Mô hình

- **Mạng:** DINOv2 ViT-S/14 và ResNet-50, cùng trọng số ban đầu như trong bài, ảnh vào 224 × 224.
- **Cách học, hai bước:** lấy lớp phân loại đã học trên đặc trưng đóng băng, đúng cấu hình của bài, làm điểm xuất phát. Sau đó học lại toàn mạng 5 vòng.
- **Chi tiết:** AdamW, giảm trọng số 0,0001, loạt 64 ảnh. Tốc độ học giảm theo đường cosine về 0, dùng chung cho thân mạng và lớp cuối. Cùng trọng số lớp như công thức (2) của bài. Chỉ lật ngang ngẫu nhiên. ResNet-50 giữ nguyên thống kê BatchNorm. Lấy mạng ở cuối vòng 5, không chọn điểm dừng.
- **Đệm:** 0, 15, 40, 100%, mỗi mức học riêng. Ba seed (0, 1, 2), riêng mức 15% thêm seed 3 làm đối chứng.
- **Chọn tốc độ học:** thử ba mức, chỉ ở đệm 15%, seed 0. ViT-S: 1e-5, 3e-5, 1e-4. ResNet-50: 3e-5, 1e-4, 3e-4. Chấm trên vị trí học để riêng, không dùng vị trí kiểm nào:
  - Caltech để riêng 3 trong 10 vị trí học, chọn bằng mã băm cố định: 51, 108, 38.
  - Serengeti để riêng nhóm 0 trong mười nhóm vị trí học đã chia ở đợt 5 (18 vị trí).
  - Lấy mức có độ chính xác trung bình theo vị trí cao nhất, bằng nhau thì lấy mức nhỏ hơn. Rồi học lại trên đủ dữ liệu và dùng chung mức đó cho cả bốn mức đệm.

## Giả thuyết

Đơn vị là vị trí camera, mỗi vị trí một phiếu, độ chính xác lấy trung bình ba seed.

| | Giả thuyết | Phép kiểm thành phần |
|---|---|---|
| **H5** | Học lại rồi, đệm 100% vẫn kém 15% ở Caltech | 2 phép: ViT-S và ResNet-50, ở 53 vị trí |
| **H6** | Gộp bốn độ rộng tốt hơn chỉ dùng mức 15% | 4 phép: ViT-S và ResNet-50, ở 53 vị trí Caltech và 44 vị trí Serengeti |

**Cách gộp ở H6:** với từng seed, lấy trung bình xác suất của bốn mạng (đệm 0, 15, 40, 100%) rồi chọn loài có xác suất cao nhất. So với mạng 15% cùng seed.

**Phép kiểm:** đổi dấu theo vị trí, hai phía, 200.000 lần.

**Cách đọc:**

- Giả thuyết **đạt** chỉ khi mọi phép kiểm thành phần đều đúng chiều và p dưới 0,05.
- Lấy p lớn nhất trong các phép thành phần làm p của giả thuyết. Có phép nào sai chiều thì p của giả thuyết tính là 1. Sau đó hiệu chỉnh Holm trên hai giả thuyết; p sau hiệu chỉnh phải dưới 0,05.
- Các trường hợp còn lại ghi **không đạt**, và bài nêu riêng từng mạng kèm khoảng tin cậy, không viết là "không có tác dụng".

**Bài sẽ viết gì về H5:**

| Kết quả | Bài viết |
|---|---|
| Đạt | Kết luận ở Caltech đúng cả khi mạng được học lại |
| Không đạt, và cận dưới khoảng 90% lớn hơn −1 điểm ở cả hai mạng | Tác hại của cắt rộng là chuyện của đặc trưng đóng băng, học lại thì hết. Lời khuyên phải đổi theo |
| Còn lại | Viết riêng từng mạng, nêu khoảng tin cậy |

**Chỉ báo, không phải giả thuyết:**

- **Đối chứng của phép gộp:** gộp bốn độ rộng trừ gộp bốn seed cùng mức 15%, để biết lợi ích có phải chỉ do gộp nhiều mạng không.
- **Đệm 100% so với 15% ở Serengeti:** đọc theo quy tắc của đợt 5.
- **So với mạng đóng băng:** mức thay đổi sau khi học lại trừ mức thay đổi khi đóng băng, theo từng vị trí.

Kết quả ra sao cũng báo trong bài. Mọi thay đổi sau thời điểm trên phải ghi thêm ở cuối tệp này, kèm lý do.

## Ghi thêm trước khi chạy (26/12/2026, 05:20, giờ Việt Nam)

Sửa giờ ghi ở đầu tệp từ 04:35 thành 04:33 cho đúng giờ lưu tệp. Notebook đợt 6 chưa chạy trên Kaggle, mới thử bằng dữ liệu giả. Giả thuyết, dữ liệu và cách đọc không đổi.

## Ghi thêm lần hai (26/12/2026, 05:27, giờ Việt Nam)

Lúc ghi chưa có kết quả đợt 6 nào. Notebook mới được bấm chạy một lần trên Kaggle và dừng sau khoảng 20 giây vì chưa bật GPU, trước khi tải dữ liệu.

Khai thêm một kết quả đã biết của **mạng đóng băng**, vừa tính từ dự đoán của các đợt trước, vì nó gần với H6. Bốn độ rộng (0, 15, 40, 100%) cùng bỏ phiếu, hòa thì theo mức 15%, so với riêng mức 15%, trung bình mười seed, điểm phần trăm và khoảng tin cậy 95%:

| | 53 vị trí Caltech | 44 vị trí Serengeti |
|---|---|---|
| ViT-S | +1,40 [+0,99; +1,82] | +1,98 [+1,51; +2,44] |
| ResNet-50 | +0,42 [−0,01; +0,85] | +1,68 [+1,19; +2,17] |

Phép ResNet-50 ở Caltech là chỗ H6 dễ trượt nhất. Giả thuyết, dữ liệu và cách đọc không đổi.
