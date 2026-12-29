# Các bảng số chính

Tệp này do `bang_trong_bai.py` tạo ra, đừng sửa tay.

## Bảng 1. Danh sách vùng cắt và độ chính xác của ViT-B ở α = 0,15

| Tập | Vị trí | Vùng cắt | Ảnh | Chuỗi chụp | Độ chính xác (%) | Macro-F1 (số lớp) |
|---|---|---|---|---|---|---|
| Học, CCT20 | 10 | 12,617 | 12,099 | 5,401 | – | – |
| CIS Test | 10 | 13,264 | 12,696 | 5,701 | 93.88 ± 0.27 | 0.924 (13) |
| TRANS Test | 9 | 18,786 | 18,033 | 7,842 | 86.14 ± 0.26 | 0.770 (12) |
| Caltech, vị trí thêm | 53 | 10,442 | 9,612 | 4,591 | 81.35 ± 0.72 | 0.758 (11) |
| Học, Serengeti | 178 | 15,433 | 12,425 | 12,425 | – | – |
| Kiểm, Serengeti | 44 | 7,284 | 5,548 | 5,548 | 83.73 ± 0.36 | 0.789 (31) |

Gộp mọi vùng cắt, trung bình ± độ lệch chuẩn qua mười lần chạy. Hai tập kiểm cuối chỉ lấy vị trí có từ 20 vùng cắt. Macro-F1 tính trên các lớp có từ 20 vùng kiểm.

## Bảng 2. Đổi độ rộng ở vị trí camera mới

| Mạng | Caltech 53: α = 0,15 (%) | Caltech 53: 0,40 − 0,15 | Caltech 53: 1,00 − 0,15 | Caltech 53: Macro-F1 | Serengeti 44: α = 0,15 (%) | Serengeti 44: 0,40 − 0,15 | Serengeti 44: 1,00 − 0,15 | Serengeti 44: Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| ViT-S | 76.71 | −0.99 ± 1.11 | −5.25 ± 1.78 | −4.99\* | 78.64 | +0.70 ± 0.72 | +1.14 ± 1.21 | +0.15 |
| ViT-B | 82.45 | −0.53 ± 1.07 | −3.79 ± 1.69 | −4.53\* | 82.35 | +0.78 ± 0.57 | +0.85 ± 0.77 | +0.18 |
| ViT-L | 87.04 | −1.01 ± 0.70 | −2.75 ± 1.46 | −3.15\* | 84.82 | +0.19 ± 0.61 | +1.23 ± 0.77 | +1.05\* |
| ResNet-50 | 66.70 | −0.84 ± 1.10 | −4.73 ± 1.73 | −4.07\* | 72.49 | +0.66 ± 0.78 | +0.72 ± 1.28 | −1.02 |
| CLIP ViT-L | 74.75 | −0.01 ± 1.27 | −2.41 ± 1.89 | −0.23 | 74.03 | +1.30 ± 0.68 | +2.21 ± 0.99 | +1.97\* |
| BioCLIP 2 | 84.34 | +1.35 ± 0.81 | +2.22 ± 1.78 | +4.16\* | 77.39 | +1.01 ± 0.71 | +2.25 ± 1.00 | +2.10\* |
| ViT-S, học lại | 83.41 | −1.86 ± 1.04 | −5.51 ± 1.83 | −6.02\* | 83.81 | +0.00 ± 0.73 | +0.48 ± 0.79 | +0.14 |
| ResNet-50, học lại | 76.56 | −1.38 ± 1.62 | −5.46 ± 2.05 | −5.31\* | 77.72 | +1.93 ± 0.65 | +2.45 ± 0.79 | +2.52\* |
| BioCLIP 2, LoRA | 86.61 | – | +0.68 ± 1.26 | +2.58\* | 80.79 | – | +2.58 ± 1.15 | +2.51\* |

Điểm phần trăm, trung bình theo vị trí ± nửa khoảng tin cậy 95%. Macro-F1: đổi từ α = 0,15 lên 1,00, gộp mọi vùng cắt; \* là khoảng tin cậy 95% không chứa 0.

## Bảng 3. Cỡ con vật trong ảnh vào so với nền

| Phép so | Mạng | Caltech, 9 | Caltech, 53 | Serengeti, 44 |
|---|---|---|---|---|
| Cùng vùng cắt (α = 1,00), cạnh khung từ 75 lên 173 điểm ảnh | ViT-B | +6.35 ± 2.87 | +5.17 ± 1.54 | +1.25 ± 0.57 |
| Cùng vùng cắt (α = 1,00), cạnh khung từ 75 lên 173 điểm ảnh | ViT-S | +7.98 ± 3.18 | +7.38 ± 1.57 | +1.19 ± 0.91 |
| Cùng vùng cắt, chỉ phóng từ 224 lên 518, không thêm chi tiết | ViT-B | +6.27 ± 2.61 | +4.42 ± 1.33 | +0.96 ± 0.58 |
| Cùng vùng cắt, chỉ phóng từ 224 lên 518, không thêm chi tiết | ViT-S | +8.31 ± 3.29 | +7.13 ± 1.69 | +1.30 ± 0.84 |
| Cùng vùng cắt ở 518, thêm chi tiết thật | ViT-B | +0.08 ± 0.47 | +0.75 ± 0.85 | +0.29 ± 0.31 |
| Cùng vùng cắt ở 518, thêm chi tiết thật | ViT-S | −0.33 ± 0.91 | +0.25 ± 0.67 | −0.11 ± 0.40 |
| Cùng khoảng 172 điểm ảnh, α từ 0,15 lên 1,00 | ViT-B | +0.01 ± 1.79 | +1.39 ± 1.34 | +2.10 ± 0.69 |
| Cùng khoảng 172 điểm ảnh, α từ 0,15 lên 1,00 | ViT-S | −1.12 ± 1.57 | +2.13 ± 1.52 | +2.33 ± 0.91 |
| Cùng vùng cắt (α = 1,00), cạnh khung từ 75 lên 173 điểm ảnh | ResNet-50 | −3.00 ± 3.27 | −2.71 ± 2.06 | – |
| Cùng vùng cắt, chỉ phóng từ 224 lên 518, không thêm chi tiết | ResNet-50 | −2.18 ± 4.08 | −4.22 ± 1.67 | – |
| Cùng vùng cắt ở 518, thêm chi tiết thật | ResNet-50 | −0.82 ± 1.96 | +1.51 ± 1.39 | – |
| Cùng khoảng 172 điểm ảnh, α từ 0,15 lên 1,00 | ResNet-50 | −11.88 ± 3.43 | −7.44 ± 1.89 | – |

Với mỗi mạng, phép so thứ hai cộng phép so thứ ba bằng phép so thứ nhất. Bài in phép so thứ nhất, thứ hai và thứ tư. ResNet-50 (đợt 10) không chạy ở Serengeti.

## Bảng 4. Tách mức đổi ở α = 1,00

| Bộ ảnh | Bước | ViT-B | ViT-S | ResNet-50 | BioCLIP 2 |
|---|---|---|---|---|---|
| Caltech, 53 | Mất chi tiết | −0.62 ± 0.57 | −0.50 ± 0.66 | −1.08 ± 1.06 | −0.74 ± 0.52 |
| Caltech, 53 | Con vật nhỏ đi | −4.22 ± 1.21 | −4.77 ± 1.64 | −1.90 ± 1.71 | −4.05 ± 0.94 |
| Caltech, 53 | Nền thật | +1.05 ± 1.41 | +0.02 ± 1.77 | −1.75 ± 1.77 | +7.01 ± 1.75 |
| Caltech, 53 | Tổng | −3.79 ± 1.69 | −5.25 ± 1.78 | −4.73 ± 1.73 | +2.22 ± 1.78 |
| Serengeti, 44 | Mất chi tiết | −0.26 ± 0.37 | −0.14 ± 0.46 | −0.22 ± 0.60 | −0.96 ± 0.44 |
| Serengeti, 44 | Con vật nhỏ đi | −2.59 ± 0.87 | −2.19 ± 1.12 | −2.90 ± 0.78 | −2.32 ± 0.65 |
| Serengeti, 44 | Nền thật | +3.69 ± 0.99 | +3.47 ± 0.82 | +3.84 ± 1.34 | +5.53 ± 0.98 |
| Serengeti, 44 | Tổng | +0.85 ± 0.77 | +1.14 ± 1.21 | +0.72 ± 1.28 | +2.25 ± 1.00 |

## Bảng 5. Mức đổi ở α = 1,00 tại Caltech khi đổi vị trí học

| Học ở đâu | Kiểm ở đâu | ViT-B | ViT-S | ResNet-50 | BioCLIP 2 |
|---|---|---|---|---|---|
| Mười vị trí gốc | 53 vị trí | −3.79 ± 1.69 | −5.25 ± 1.78 | −4.73 ± 1.73 | +2.22 ± 1.78 |
| Khoảng 66 vị trí | Đúng 53 vị trí đó | −1.94 ± 1.27 | −2.51 ± 1.43 | −3.58 ± 1.97 | +2.55 ± 1.31 |
| Khoảng 66 vị trí | Cả 73 vị trí | −2.74 ± 1.01 | −3.83 ± 1.26 | −4.78 ± 1.61 | +2.29 ± 0.98 |
| Một bộ mười vị trí bất kỳ | 42 vị trí | −2.69 ± 2.97 | −4.29 ± 3.94 | −2.71 ± 3.98 | +1.87 ± 3.15 |
| Số bộ bị giảm trong 100 bộ rút | 42 vị trí | 100 | 100 | 100 | 6 |
| Thấp nhất đến cao nhất trong 100 bộ | 42 vị trí | −5.5 đến −0.5 | −10.5 đến −1.0 | −7.5 đến −0.1 | −0.8 đến +4.8 |
| Số bộ có mức đổi thấp hơn bộ gốc, trong 100 bộ | 42 vị trí | 18 | 24 | 11 | 52 |

Mạng đóng băng, ảnh 224 px. Dòng thứ tư là khoảng tin cậy cho một bộ mười vị trí bất kỳ, gồm cả sai số do chọn vị trí học và do vị trí kiểm.

## Bảng 6. Các cách chọn hoặc gộp độ rộng

| Nhóm mạng | Cách | Số lượt chạy | Caltech, 9 | Caltech, 53 | Serengeti, 44 |
|---|---|---|---|---|---|
| Bốn mạng đóng băng | Cố định 15% | 1 | 81.39% | 77.55% | 77.72% |
| Bốn mạng đóng băng | Chọn trên vị trí học để riêng | 1 | +0.51 ± 0.37 | +0.96 ± 0.42 | +1.22 ± 0.57 |
| Bốn mạng đóng băng | Chín độ rộng bỏ phiếu | 9 | +1.92 ± 0.53 | +1.47 ± 0.26 | +2.13 ± 0.24 |
| ViT-S và ResNet-50 học lại | Cố định 15% | 1 | 85.91% | 79.98% | 80.76% |
| ViT-S và ResNet-50 học lại | Học với α ngẫu nhiên | 1 | −0.59 ± 0.90 | −0.32 ± 0.77 | +0.28 ± 0.38 |
| ViT-S và ResNet-50 học lại | Học với α ngẫu nhiên, gộp bốn α | 4 | −0.12 ± 0.58 | +0.61 ± 0.81 | +1.98 ± 0.48 |
| ViT-S và ResNet-50 học lại | Gộp bốn mạng, bốn α | 4 | +0.72 ± 0.27 | +1.12 ± 0.58 | +3.26 ± 0.46 |

Dòng cố định 15% ghi độ chính xác; các dòng khác ghi mức hơn so với dòng đó.

## Số phụ. Mức đổi ở α = 1,00 theo cỡ con vật (mục 4.2 của bài)

| Bộ ảnh | Cạnh con vật (điểm ảnh) | Vùng cắt | ViT-B | ViT-S | ResNet-50 | BioCLIP 2 |
|---|---|---|---|---|---|---|
| Caltech, 53 | 0 đến 64 | 1,119 | −0.97 ± 4.56 | −4.01 ± 6.38 | −6.79 ± 7.18 | +4.75 ± 5.95 |
| Caltech, 53 | 64 đến 128 | 3,897 | −4.78 ± 2.65 | −3.89 ± 2.50 | −3.86 ± 2.60 | +4.12 ± 2.51 |
| Caltech, 53 | 128 đến 256 | 3,550 | −4.74 ± 2.63 | −6.23 ± 2.39 | −6.06 ± 2.53 | +1.47 ± 1.65 |
| Caltech, 53 | từ 256 | 1,876 | −2.62 ± 1.57 | −3.51 ± 1.64 | −3.94 ± 2.62 | +0.47 ± 1.00 |
| Serengeti, 44 | 0 đến 64 | 1,111 | +7.06 ± 2.31 | +6.78 ± 2.92 | +7.87 ± 3.66 | +10.99 ± 3.05 |
| Serengeti, 44 | 64 đến 128 | 1,294 | +1.04 ± 1.85 | +0.82 ± 1.97 | −0.59 ± 2.82 | +4.82 ± 1.98 |
| Serengeti, 44 | 128 đến 256 | 1,878 | −0.87 ± 1.21 | −2.15 ± 1.65 | −3.21 ± 1.92 | +1.00 ± 1.10 |
| Serengeti, 44 | từ 256 | 3,001 | −0.51 ± 0.87 | −0.87 ± 0.98 | −0.32 ± 1.24 | −0.34 ± 0.88 |

Cạnh con vật: căn bậc hai của diện tích khung, đo khi cạnh dài của ảnh là 1.024 điểm ảnh. Chỉ tính vị trí có từ 10 vùng cắt thuộc nhóm.
