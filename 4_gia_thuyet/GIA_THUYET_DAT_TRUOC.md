# DG11 đợt C: giả thuyết và cách kiểm định, ghi trước khi có kết quả

- **Thời điểm ghi:** 24/12/2026, 16:47 (giờ Việt Nam).
- **Đã xem gì:** chỉ tệp chú thích (vị trí, loài, hộp, giờ chụp). Chưa mở ảnh nào, chưa có đặc trưng hay dự đoán nào ở các vị trí này.
- **Muốn có mốc thời gian độc lập:** gửi tệp này cho mentor qua email trước khi bấm chạy notebook.

## Dữ liệu

- **Nguồn:** Caltech Camera Traps, kho LILA, tệp `caltech_bboxes_20200316.json`. Ảnh tải lẻ từ cùng kho.
- **Lấy:** mọi hộp ở vị trí camera **không thuộc 20 vị trí của CCT-20**, thuộc 12 lớp có từ 200 vùng cắt trong tập huấn luyện. Ba lớp bị loại vì mạng gần như chưa được học: hươu (44 vùng), cáo (5), lửng (9).
- **Được:** 10.542 vùng cắt, 9.710 ảnh, 63 vị trí, 4.646 chuỗi chụp.
- **Phân tích chính:** 53 vị trí có từ 20 vùng cắt trở lên (10.442 vùng, 4.591 chuỗi).
- **Mã SHA-256 của danh sách:** `14acdcc416cb9790b7bc7a678badf6166da8382b0fe4ae95fe2914910efbe2d1`. Notebook tự lập lại danh sách và dừng nếu mã khác.

## Mô hình

Không đổi gì so với bài: ba mạng đóng băng, đầu tuyến tính huấn luyện trên 12.617 vùng cắt của CCT-20, 10 vòng, 10 seed, đệm tham chiếu 15%. Không huấn luyện, không chọn tham số nào trên dữ liệu mới. Ảnh gốc được thu về tối đa 1.024 px như CCT-20.

## Giả thuyết chính (kiểm riêng cho từng mạng)

Đơn vị là vị trí camera, mỗi vị trí một phiếu. Chênh lệch tính so với đệm 15%.

| | Giả thuyết | Phép kiểm | Coi là xác nhận khi |
|---|---|---|---|
| **H1** | Đệm 40% và 100% kém hơn 15% | Đổi dấu theo vị trí, hai phía, 200.000 lần; hiệu chỉnh Holm trên năm mức 20, 25, 40, 60, 100% | Chênh lệch âm và p sau Holm dưới 0,05, ở cả hai mức |
| **H2** | Đệm 0, 5, 10% không kém 15% quá 1 điểm | Khoảng tin cậy 90% theo phân phối t trên các vị trí | Cận dưới lớn hơn −1 điểm, ở cả ba mức |

Bài chỉ viết "được xác nhận" khi giả thuyết đúng ở cả ba mạng. Đúng ở một hay hai mạng thì ghi rõ mạng nào.

## Phân tích phụ (không dùng để kết luận chính)

- Đệm 20% và 25% so với 15%.
- Tách phần do mất chi tiết, do con vật nhỏ trên khung và do nền thật (đợt B1).
- Gộp mọi vùng cắt, lấy mẫu lại theo chuỗi chụp; macro-F1; đủ 63 vị trí.

## Kiểm chất lượng, làm trước khi xem kết quả

- **Cách thu nhỏ ảnh:** chọn bộ lọc cho ảnh giống ảnh thu nhỏ chính thức nhất, đo trên ảnh CCT-20, không dùng ảnh ở vị trí mới.
- **Phép nối:** trên khoảng 1.000 vùng cắt của TRANS Test, so ảnh tự thu nhỏ với ảnh chính thức. Độ chính xác lệch quá 1 điểm thì phải ghi vào bài.
- **Ảnh không tải được:** loại ra và ghi số lượng. Thiếu quá 1% thì dừng.

Mọi thay đổi sau thời điểm trên phải được ghi thêm ở cuối tệp này, kèm lý do.

## Ghi thêm trước khi có kết quả (24/12/2026, 19:27, giờ Việt Nam)

**Chưa xem gì:** notebook đợt 2 đang chạy, chưa ai mở kết quả hay nhật ký chấm điểm.

**Không đổi:** H1, H2, ngưỡng 1 điểm, phép kiểm, danh sách ảnh, và điều kiện để viết "được xác nhận".

**Làm rõ cách đọc H2**, cho từng mạng và từng mức 0, 5, 10%, theo khoảng tin cậy 90%:

- **Đạt:** cận dưới lớn hơn −1 điểm.
- **Bị bác:** cận trên nhỏ hơn −1 điểm.
- **Chưa đủ dữ liệu:** các trường hợp còn lại. Bài sẽ nêu khoảng tin cậy và không kết luận theo hướng nào.

**Lý do:** nhiều vị trí mới có ít ảnh. Mô phỏng từ dữ liệu CCT-20 cho thấy H2 chỉ đạt ở cả ba mạng khoảng 30% số lần, dù vị trí mới giống hệt TRANS Test.
