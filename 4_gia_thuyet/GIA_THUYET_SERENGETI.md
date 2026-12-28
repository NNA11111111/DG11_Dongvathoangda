# DG11: giả thuyết cho BioCLIP 2 trên Snapshot Serengeti, ghi trước khi có kết quả

- **Thời điểm ghi:** 25/12/2026, 16:06 (giờ Việt Nam). Notebook đợt 5 chưa chạy.
- **Tệp này là bản mới.** Tệp `GIA_THUYET_DAT_TRUOC.md` (H1, H2, ngày 24/12/2026) giữ nguyên, không sửa.
- **Muốn có mốc thời gian độc lập:** gửi tệp này cho mentor qua email trước khi mở kết quả.

## Đã biết gì khi ghi

- **Ở Caltech:** BioCLIP 2 được lợi khi cắt rộng (W = +1,94 điểm ở 53 vị trí) và kém đi khi cắt sát khung (−3,10 điểm). H3 và H4 đặt ra từ kết quả này.
- **Ở Serengeti:** mentor đã thử ViT-B, ViT-S và ResNet-50. Đệm 100% làm độ chính xác thay đổi +0,68 / +0,49 / −1,33 điểm ở 57 vị trí (ở Caltech là −3,79 / −5,25 / −4,73). Cắt sát khung làm cả ba mạng giảm 1,0–1,3 điểm. Vì đã biết, ba mạng này chỉ gọi là **kiểm lại**, không phải xác nhận.
- **H4 đoán cùng chiều** với kết quả cắt sát khung mà mentor đã thấy ở ba mạng kia, nên không phải là đoán khi chưa có gợi ý nào.
- **Chưa ai trong nhóm biết kết quả của BioCLIP 2 ở Serengeti.** Nhóm mới đọc các tệp chữ (khung bao, loài, vị trí, cách chia) và kiểm xem ảnh có tải được không, rồi mở chín ảnh để xem khung có nằm đúng con vật. Chưa có đặc trưng hay dự đoán nào.
- **Dữ liệu học có thể trùng:** BioCLIP 2 học 617.800 ảnh bẫy ảnh, chưa biết có ảnh Serengeti không. Phần D của notebook sẽ tìm tên này.

## Dữ liệu

- **Nguồn:** Snapshot Serengeti, kho LILA: khung bao `SnapshotSerengetiBboxes_20190903`, loài từ `consensus_data`, vị trí kiểm lấy theo cách chia `val` có sẵn của LILA.
- **Lấy:** mỗi chuỗi chụp một khung hình, mỗi khung hình tối đa 3 con vật, chỉ lấy chuỗi có một loài; 32 loài có từ 100 vùng học.
- **Học:** 15.433 vùng cắt, 178 vị trí. **Kiểm:** 7.299 vùng cắt, 45 vị trí khác hẳn vị trí học.
- **Phân tích chính:** 44 vị trí kiểm có từ 20 vùng cắt, đếm trên danh sách đầy đủ, trước khi bỏ ảnh không tải được.
- **Mã SHA-256 của danh sách:** `e731fe8e1e87969e8415452d62a17bd4826481707072b1ce2f739d3266561549`. Notebook tự lập lại danh sách; mã khác thì bỏ cả phần này.
- **Ảnh không tải được:** kho thiếu khoảng 2,6% ảnh. Loại ra và ghi số lượng; thiếu quá 6% thì bỏ cả phần này.

## Mô hình

BioCLIP 2 đóng băng, đầu tuyến tính học trên 15.433 vùng cắt, 10 vòng, tốc độ học 0,001, 10 seed, ảnh thu về tối đa 1.024 px. Cùng công thức với bài, chỉ khác số lớp là 32. Không chọn tham số nào trên dữ liệu này.

## Giả thuyết

Đơn vị là vị trí camera, mỗi vị trí một phiếu. Mọi chênh lệch tính so với đệm 15%.

| | Giả thuyết | Đại lượng |
|---|---|---|
| **H3** | Cắt rộng tốt hơn đệm 15% | W, trung bình của ba mức 40, 60, 100% trừ mức 15%, lớn hơn 0 |
| **H4** | Cắt sát khung kém đệm 15% | Mức 0% trừ mức 15%, nhỏ hơn 0 |

**Phép kiểm:** đổi dấu theo vị trí, hai phía, 200.000 lần; hiệu chỉnh Holm trên hai giả thuyết.

**Cách đọc, cho từng giả thuyết:**

- **Đạt:** p sau Holm dưới 0,05 và đúng chiều.
- **Ngược:** p sau Holm dưới 0,05 nhưng ngược chiều.
- **Không được xác nhận:** các trường hợp còn lại. Bài nêu khoảng tin cậy, không viết là "không có tác dụng".

**Nếu dữ liệu học trùng:** phần D thấy ảnh bẫy ảnh mang tên Serengeti thì nhãn của H3, H4 giữ nguyên, nhưng bài khai ngay cạnh kết quả và không gọi đây là dữ liệu mạng chưa từng thấy. Không thấy thì vẫn ghi là chưa loại trừ được.

Kết quả ra sao cũng báo trong bài. Mọi thay đổi sau thời điểm trên phải ghi thêm ở cuối tệp này, kèm lý do.

## Ghi thêm trước khi chạy (25/12/2026, 16:27, giờ Việt Nam)

**Chưa xem gì:** notebook đợt 5 chưa chạy, tệp này chưa gửi cho ai.

**Không đổi:** H3, H4, phép kiểm, danh sách ảnh, cách đọc ba nhãn.

**Đã sửa trong tệp**, theo góp ý khi soát:

- Ghi rõ số của mentor ở Serengeti, vì câu cũ dễ hiểu ngược.
- Khai thêm rằng H4 cùng chiều với kết quả mentor đã thấy ở ba mạng kia.
- Thêm cách xử lý nếu BioCLIP 2 đã học ảnh Serengeti.
- Khai thêm việc đã mở chín ảnh để kiểm khung.
