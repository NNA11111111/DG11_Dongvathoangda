# DG11: giả thuyết cho đợt 7, ghi trước khi có kết quả

- **Thời điểm ghi:** 26/12/2026, 20:53 (giờ Việt Nam). Notebook đợt 7 chưa viết, chưa có mạng nào học với độ rộng ngẫu nhiên.
- **Tệp này là bản mới.** Ba tệp `GIA_THUYET_DAT_TRUOC.md` (H1, H2), `GIA_THUYET_SERENGETI.md` (H3, H4) và `GIA_THUYET_FINETUNE.md` (H5, H6) giữ nguyên, không sửa.
- **Muốn có mốc thời gian độc lập:** gửi tệp này cho mentor qua email trước khi mở kết quả hay nhật ký chạy.

## Câu hỏi

Gộp nhiều độ rộng thì tốt hơn, nhưng tốn gấp bốn đến chín lần khi dùng. Có cách nào khỏi chọn độ rộng mà vẫn chỉ đưa ảnh qua mạng một lần không? Cách thử: học **một** mạng, mỗi ảnh ở mỗi vòng được cắt với một độ rộng α ngẫu nhiên.

## Đã biết gì khi ghi

Kết quả đợt 6, mạng học lại với một độ rộng cố định, trung bình theo vị trí:

| | 53 vị trí Caltech, mức 15% | 100% − 15% | Serengeti, mức 15% | 100% − 15% |
|---|---|---|---|---|
| ViT-S | 83,41% | −5,51 | 83,81% | +0,48 |
| ResNet-50 | 76,56% | −5,46 | 77,72% | +2,45 |

- Gộp bốn mạng (đệm 0, 15, 40, 100%) hơn mức 15%: ViT-S +0,72 và +2,27 điểm; ResNet-50 +1,51 và +4,25 điểm (Caltech, Serengeti).
- **Chưa thử** học với độ rộng ngẫu nhiên lần nào, ở mạng nào.
- Các vị trí kiểm đã dùng nhiều lần. H7 là dự đoán về **cách học mới**, không phải về vị trí mới. Bài phải ghi rõ.

## Cách học, chốt trước

- **Mạng:** DINOv2 ViT-S/14 và ResNet-50, ở Caltech và Serengeti, ba seed (0, 1, 2).
- **Độ rộng khi học:** mỗi vùng cắt, mỗi vòng lấy một α đều trong [0; 1]. Hai mạng dùng chung các α này. Cách cắt giống hệt mọi đợt trước, chỉ khác giá trị α.
- **Điểm xuất phát:** lớp cuối học trên đặc trưng đóng băng của lượt cắt ngẫu nhiên đầu tiên.
- **Còn lại giữ như phần G của đợt 6:** 5 vòng, AdamW, giảm trọng số 0,0001, loạt 64, cosine về 0, lật ngang ngẫu nhiên, cùng trọng số lớp. Tốc độ học **lấy lại đúng mức đã chọn** ở đợt 6, không dò lại: ViT-S 1e-5 ở cả hai bộ; ResNet-50 1e-4 ở Caltech và 3e-4 ở Serengeti.
- **Kiểm:** ở đệm 0, 15, 40 và 100%, trên 53 vị trí và 9 vị trí Caltech, 44 vị trí Serengeti.

## Giả thuyết

**H7:** mạng học với α ngẫu nhiên, kiểm ở đệm 15%, **không kém** mạng học và kiểm ở 15% quá 1 điểm.

- Bốn phép so: ViT-S và ResNet-50, ở 53 vị trí Caltech và 44 vị trí Serengeti.
- Đơn vị là vị trí camera, mỗi vị trí một phiếu, độ chính xác lấy trung bình ba seed.
- Một phép so đạt khi cận dưới của khoảng tin cậy 90% (phân phối t theo vị trí) lớn hơn −1 điểm.
- H7 **đạt** chỉ khi cả bốn phép so đều đạt. Vì đòi cả bốn cùng đạt nên không cần hiệu chỉnh nhiều phép thử.
- Còn lại là **không đạt**: bài nêu từng phép so kèm khoảng tin cậy, không viết là "kém".

## Các phần khác của đợt 7: thăm dò, chỉ báo

"Rõ" là khoảng tin cậy 95% không chứa 0.

- **M, phần còn lại:** mạng α ngẫu nhiên (kiểm ở 15%) trừ gộp bốn độ rộng; mức thay đổi của nó khi kiểm ở 100% so với 15%.
- **N, ảnh 518 px thêm mức 0, 40, 60%** (ViT-B, ViT-S): đường thay đổi theo độ rộng ở ảnh lớn; mức tốt nhất của ảnh 518 px so với bỏ phiếu chín độ rộng ở ảnh 224 px. Mức tốt nhất nhìn từ chính tập kiểm nên lạc quan, phải ghi rõ.
- **P, dò tốc độ học ở mức 100%:** cùng cách chia để riêng như đợt 6, thêm một mức ở đầu mút (ViT-S 3e-6; ResNet-50 ở Serengeti 1e-3). Mức 100% chọn tốc độ khác thì học lại 100% với ba seed. Câu hỏi: ở 53 vị trí, mức mất ở 100% có còn rõ không. **Không còn rõ thì bài phải sửa câu "vẫn đúng sau khi học lại".** Báo cả kết quả cũ lẫn mới.
- **Q, cắt vuông giữ tỉ lệ; R, làm mờ phần ngoài khung 15%; S, thu nhỏ ảnh học cùng một cách với ảnh kiểm:** chiều của 100% − 15% (với R là so viền mờ với viền xám và với nền thật) có đổi không. Đổi chiều ở mạng nào thì bài nêu mạng đó.
- **S, bỏ lần lượt từng vị trí học của CCT20:** báo độ dao động của 100% − 15% giữa mười lần.

Kết quả ra sao cũng báo trong bài hoặc tệp đọc kèm. Mọi thay đổi sau thời điểm trên phải ghi thêm ở cuối tệp này, kèm giờ và lý do.

## Ghi thêm lúc 22:10 ngày 26/12/2026, trước khi chạy đợt 7

Chưa có kết quả nào của đợt 7. Giả thuyết H7 và mọi cách đọc ở trên giữ nguyên.

- **Q, đọc thêm một nhóm con (thăm dò):** 100% − 15% khi cắt vuông, chỉ tính các vùng mà cửa sổ vuông 100% không bị chặn ở cạnh ngắn của ảnh, tức là 3 × cạnh dài của khung ≤ cạnh ngắn của ảnh. Chỉ lấy vị trí còn từ 20 vùng như vậy: 49 trong 53 vị trí mới, 43 trong 44 vị trí Serengeti, cả 9 vị trí của TRANS Test. Số của cách cắt méo tính trên đúng các vùng đó để so. Kết quả trên mọi vùng vẫn là kết quả chính của phần Q.
- **Lý do:** cửa sổ vuông không được rộng hơn cạnh ngắn của ảnh, nên với con vật to, mức "100%" thật ra hẹp hơn 100%, có vùng trùng luôn với mức 15%. Số vùng bị chặn: 23% ở TRANS Test, 27% ở 53 vị trí mới, 51% ở Serengeti. Bài phải nêu giới hạn này. Ngoài ra 8,2%, 1,7% và 8,0% số vùng có khung dài hơn cạnh ngắn, nên cắt vuông làm mất một phần con vật. Các tỉ lệ này tính từ kích thước khung, không từ kết quả.
- **Chỉ sửa kỹ thuật trong notebook:** đặt trần dung lượng đĩa để ảnh cắt sẵn không làm đầy đĩa. Không đổi ảnh nào, không đổi cách học.
