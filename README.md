# Nên giữ bao nhiêu nền khi cắt ảnh từ bẫy ảnh?

*English: [README_EN.md](README_EN.md)*

Mã nguồn, danh sách vùng cắt và dự đoán của nghiên cứu **"How Much Background Should a Camera-Trap Crop Keep? Evidence from New Camera Sites in Two Collections"**.

**Tác giả:** Nguyen Ngoc Anh¹, Tran Van Triet¹, Huynh Phuong Linh², Huynh Huu Hung¹

¹ Trường Đại học Bách khoa, Đại học Đà Nẵng · ² Trường Đại học Bách khoa, Đại học Quốc gia TP. Hồ Chí Minh

---

## Mục lục

1. [Nghiên cứu này hỏi gì](#1-nghiên-cứu-này-hỏi-gì)
2. [Kết quả chính](#2-kết-quả-chính)
3. [Trong kho có gì](#3-trong-kho-có-gì)
4. [Tính lại mọi con số, không cần GPU](#4-tính-lại-mọi-con-số-không-cần-gpu)
5. [Chạy lại từ đầu trên Kaggle](#5-chạy-lại-từ-đầu-trên-kaggle)
6. [Dữ liệu lấy từ đâu](#6-dữ-liệu-lấy-từ-đâu)
7. [Đọc các tệp kết quả](#7-đọc-các-tệp-kết-quả)
8. [Giả thuyết ghi trước khi chạy](#8-giả-thuyết-ghi-trước-khi-chạy)
9. [Giới hạn cần biết](#9-giới-hạn-cần-biết)
10. [Giấy phép và trích dẫn](#10-giấy-phép-và-trích-dẫn)

---

## 1. Nghiên cứu này hỏi gì

Bẫy ảnh là máy ảnh đặt trong tự nhiên, tự chụp khi có con vật đi qua. Để máy nhận ra loài, người ta thường **cắt vùng có con vật** rồi đưa vào mạng nơ-ron. Khi cắt phải chọn: chừa thêm bao nhiêu nền quanh con vật?

Mỗi nhóm đang chọn một kiểu, từ 0% đến 50%, và ít khi kiểm tra. Nghiên cứu này đo ảnh hưởng của lựa chọn đó ở **vị trí camera mới**, tức là những nơi mạng chưa từng thấy khi học.

**Độ đệm α** là phần nới thêm mỗi bên, tính theo cạnh khung bao con vật. α = 0,15 nghĩa là mỗi bên nới 15%. α = 1,00 thì cửa sổ rộng gấp ba khung bao.

![Bốn độ rộng vùng cắt và viền xám](5_hinh/fig1_windows.png)

*Hàng trên: một con sóc ở Caltech. Hàng dưới: một con đà điểu ở Serengeti. Từ trái sang: α = 0; 0,15; 0,40; 1,00; cột cuối là cửa sổ 1,00 nhưng ngoài phần 15% tô xám.*

## 2. Kết quả chính

- **Với ảnh vào 224 điểm ảnh, đệm 100% thay vì 15% làm các mạng DINOv2 và ResNet-50 giảm 2,75 đến 5,51 điểm phần trăm** ở 53 vị trí mới của Caltech, khi học từ mười vị trí.
- **Đổi vị trí học thì kết luận vẫn đứng, nhưng mức giảm nhỏ hơn.** Học từ khoảng 66 vị trí, ba mạng đóng băng vẫn giảm rõ 1,94 đến 3,58 điểm ở đúng 53 vị trí đó, và BioCLIP 2 vẫn tăng. Rút 100 bộ mười vị trí khác nhau thì bộ nào ba mạng này cũng giảm, nhưng nhiều hay ít còn tùy bộ. Bộ mười vị trí gốc thuộc loại giảm nhiều.
- **Với hai mạng DINOv2 đã kiểm, mức giảm chủ yếu do con vật hiện nhỏ đi trong ảnh vào, không phải do mất chi tiết.** Chỉ phóng vùng cắt từ 224 lên 518 điểm ảnh, không thêm chi tiết nào, đã tăng 4,42 điểm (ViT-B) và 7,13 điểm (ViT-S) ở 53 vị trí mới của Caltech. Thêm chi tiết thật thì không tăng rõ ở nhóm vị trí nào. Với ResNet-50 thì phóng to không giúp, mà còn làm giảm 4,22 điểm.
- **Ở Serengeti, tính trung bình thì đệm 100% không gây giảm rõ,** và sáu trong chín mạng tốt hơn rõ. Con vật nhỏ được lợi 6,8 đến 11,0 điểm, một số con lớn hơn lại bị giảm. Cắt sát con vật, không đệm, thì bảy trong tám mạng kém đi.
- **Độ rộng tốt nhất tùy mạng, bộ ảnh và cỡ con vật,** nên thử trên vị trí để riêng. Không thử được thì chọn trong khoảng 10 đến 25%: bốn mức đã thử ở đoạn này cho kết quả gần như ngang nhau, mỗi mức kém mức tốt nhất khoảng một điểm tính trung bình.
- **Đưa cả khung ảnh vào, không cắt,** kém đệm 15% từ 15,8 đến 23,8 điểm ở 53 vị trí mới của Caltech.

![Độ chính xác thay đổi theo độ rộng](5_hinh/fig2_width.png)

*Mức đổi so với α = 0,15, điểm phần trăm. (a) đến (c): mạng đóng băng ở ba nhóm vị trí mới. (d): mạng được học lại. Vạch đứng là khoảng tin cậy 95% theo vị trí camera.*

Các bảng đầy đủ: [`3_phan_tich/bang_trong_bai.md`](3_phan_tich/bang_trong_bai.md).

## 3. Trong kho có gì

```mermaid
flowchart LR
  A["Ảnh trên LILA BC<br/>(không có trong kho)"] --> B["1_notebook<br/>chạy trên Kaggle, có GPU"]
  B --> C["2_du_lieu_ket_qua<br/>danh sách vùng cắt, dự đoán thô"]
  G["4_gia_thuyet<br/>ghi trước khi chạy"] -.-> B
  C --> D["3_phan_tich<br/>tính số, không cần GPU"]
  D --> E["5_hinh và bang_trong_bai.md"]
```

| Thư mục, tệp | Bên trong | Dung lượng |
|---|---|---|
| [`1_notebook/`](1_notebook) | Chín notebook Kaggle: tải ảnh, cắt, trích đặc trưng, học lớp phân loại, học lại toàn mạng | 2,3 MB |
| [`2_du_lieu_ket_qua/`](2_du_lieu_ket_qua) | Danh sách vùng cắt và dự đoán của từng vùng, từng mạng, từng lần chạy | khoảng 190 MB |
| [`3_phan_tich/`](3_phan_tich) | Mã tính mọi con số từ dự đoán thô, và kết quả đã tính (`so_lieu_*.json`) | 1 MB |
| [`4_gia_thuyet/`](4_gia_thuyet) | Bốn tệp giả thuyết ghi trước khi có kết quả, danh sách vị trí mới | 0,7 MB |
| [`5_hinh/`](5_hinh) | Hình và mã vẽ | 2 MB |
| `kiem_goi.py`, `SHA256SUMS.txt` | Kiểm kho còn nguyên, và chạy lại toàn bộ phân tích | |
| `requirements.txt` | Các thư viện Python cần cài | |

**Không có trong kho:** ảnh gốc (tải từ LILA BC), trọng số mạng (notebook tự tải), đặc trưng trung gian (vài GB, notebook tự tạo).

## 4. Tính lại mọi con số, không cần GPU

Cần Python 3.11 trở lên. Đã chạy thử với Python 3.13 trên Windows.

```bash
git clone https://github.com/NNA11111111/DG11_Dongvathoangda.git
cd DG11_Dongvathoangda
pip install -r requirements.txt

python kiem_goi.py         # vài giây: mọi tệp còn nguyên không
python kiem_goi.py chay    # khoảng hai đến bốn phút: chạy lại hết rồi so với số đã lưu
```

Cả hai lệnh phải in dòng cuối là `ĐẠT`. Lệnh thứ hai làm việc trong một thư mục tạm, không ghi đè gì trong kho.

Muốn xem từng phần thì vào `3_phan_tich` chạy từng tệp. Tệp sau dùng kết quả của tệp trước, nên theo đúng thứ tự này:

| Mã | Tính gì | Dùng đợt chạy |
|---|---|---|
| `so_lieu_bai.py`, `phan_tich_v4.py`, `phan_tich_v5.py` | Ba mạng đóng băng trên CCT20, chín độ rộng, chọn độ rộng bằng cách để riêng vị trí | 1 |
| `phan_tich_v6.py` | 53 vị trí mới, tách nguyên nhân, H1 và H2 | 2 |
| `phan_tich_v7.py`, `phan_tich_v8.py` | BioCLIP 2, khung lệch, khoảng cách ngày | 1 đến 4 |
| `phan_tich_v9.py` | Phép kiểm phát hiện được mức mất nhỏ tới đâu (mô phỏng) | 2 |
| `phan_tich_v10.py` | Serengeti, H3 và H4, khung MegaDetector, CLIP, nền của vị trí khác | 2, 3, 5 |
| `phan_tich_v12.py` | Học lại toàn mạng, H5 và H6, LoRA, ViT-L, gộp độ rộng | 2, 3, 5, 6 |
| `phan_tich_v15.py` | Độ rộng ngẫu nhiên và H7, ảnh 518 px, cắt vuông, viền mờ, bỏ từng vị trí học | 2, 3, 5, 6, 7 |
| `phan_tich_v16.py` | Không đệm ở tám mạng, macro-F1, cho hai bộ ảnh giống nhau rồi so | 2, 3, 5, 6, 7 |
| `phan_tich_v17.py` | Gộp sai số vị trí học, nền thật theo từng loài | như trên |
| `phan_tich_v18.py` | Điểm ảnh trên con vật so với lượng nền, ảnh nguyên khung | như trên |
| `phan_tich_v19.py` | Mức đổi ở đệm 100% theo cỡ con vật | 2, 3, 5 |
| `phan_tich_v20.py` | Phóng ảnh 224 lên 518 điểm ảnh, không thêm chi tiết | 2, 5, 6, 9 |
| `phan_tich_v21.py` | Thua so với độ rộng tốt nhất ở từng mức, ảnh 518 px ở đệm 15%, học với độ rộng ngẫu nhiên rồi kiểm ở 100%, viền mờ, cỡ con vật khi cắt vuông | 2, 3, 5, 6, 7, 9 |
| `phan_tich_dot10.py` | Đổi mười vị trí học ở Caltech, phóng ảnh với ResNet-50 | 2, 3, 5, 6, 7, 10 |
| `bang_trong_bai.py` | In sáu bảng số chính và một bảng phụ | |

Số trong tên tệp chỉ là thứ tự viết, nên có chỗ nhảy số.

**Bảng và hình lấy từ đâu:**

| Trong bài | Mã |
|---|---|
| Bảng 1 | `bang_trong_bai.py` (tính thẳng từ danh sách và dự đoán) |
| Bảng 2 | `phan_tich_v15.py`, cột Macro-F1 từ `phan_tich_v16.py` |
| Bảng 3 | `phan_tich_v18.py`, `phan_tich_v20.py`, dòng ResNet-50 từ `phan_tich_dot10.py` |
| Bảng 4 | `phan_tich_v10.py` |
| Bảng 5 | `phan_tich_dot10.py`, dòng đầu từ `phan_tich_v15.py` |
| Bảng 6 | `phan_tich_v15.py` |
| Hình 1, Hình 2 | `5_hinh/ve_hinh_1.py`, `5_hinh/ve_hinh_2.py` |

## 5. Chạy lại từ đầu trên Kaggle

Mỗi notebook tự tải ảnh và trọng số. Cần tài khoản Kaggle đã xác minh số điện thoại để bật được GPU và Internet.

1. **Create → New Notebook → File → Import Notebook**, chọn một tệp trong `1_notebook/`.
2. Cột phải: **Accelerator** chọn **GPU T4 x2**, **Internet** bật **On**.
3. Riêng đợt 2 và đợt 4: **Add Input → Your Work → Notebooks**, chọn notebook đợt 1 đã chạy xong. Bỏ bước này vẫn chạy được nhưng lâu hơn 2 đến 3 giờ.
4. **Save Version → Save & Run All (Commit)**.
5. Chạy xong, vào tab **Output**, tải đúng một tệp zip.

| Notebook | Làm gì | Ra tệp | Thời gian trên 2 GPU T4 |
|---|---|---|---|
| `dot1_mang_dong_bang` | DINOv2 ViT-B, ViT-S và ResNet-50 đóng băng, chín độ rộng và ba kiểu nền, trên CCT20 | `DG11_ket_qua.zip` | 3 đến 6 giờ (ước tính) |
| `dot2_vi_tri_moi` | Kiểm ở 53 vị trí mới của Caltech, tách ba nguyên nhân | `DG11_dot2.zip` | 3 đến 4 giờ (ước tính) |
| `dot3_bioclip2` | Lặp lại với BioCLIP 2 | `DG11_dot3.zip` | 2 đến 4 giờ (ước tính) |
| `dot4_khung_lech_khoang_cach_ngay` | Khung bao bị lệch, ảnh kiểm cách ảnh học bao nhiêu ngày | `DG11_dot4.zip` | 1,5 đến 2 giờ (ước tính) |
| `dot5_serengeti_megadetector` | Snapshot Serengeti, khung MegaDetector, CLIP, nền ghép từ nơi khác, ảnh 518 px | `DG11_dot5.zip` | gần 8 giờ |
| `dot6_hoc_lai_toan_mang` | Học lại ViT-S và ResNet-50, LoRA cho BioCLIP 2, ViT-L | `DG11_dot6.zip` | 5 đến 6 giờ |
| `dot7_do_rong_ngau_nhien` | Học với độ rộng ngẫu nhiên, cắt vuông, viền mờ, bỏ từng vị trí học | `DG11_dot7.zip` | gần 6 giờ |
| `dot9_phong_anh` | Phóng chính vùng cắt đệm 100% từ 224 lên 518 px, để tách "con vật hiện to hơn" khỏi "nhiều chi tiết hơn" | `DG11_dot9.zip` | khoảng một giờ |
| `dot10_doi_vi_tri_hoc` | Đổi mười vị trí học ở Caltech (100 bộ rút ngẫu nhiên, và học từ khoảng 66 vị trí), phóng ảnh với ResNet-50 | `DG11_dot10.zip` | khoảng 45 phút |

Không có đợt 8: đợt này đã soạn nhưng không chạy. Phần đổi vị trí học của nó chuyển sang đợt 10.

Môi trường đã chạy: torch 2.11.0, timm 1.0.28, numpy 2.1.3, scipy 1.16.3.

So với bản đã chạy, các notebook ở đây chỉ sửa vài câu trong phần giới thiệu và chú thích. Không dòng lệnh nào đổi cách tính.

## 6. Dữ liệu lấy từ đâu

| Bộ ảnh | Dùng làm gì | Số vùng cắt | Nguồn |
|---|---|---|---|
| **CCT20** (một phần của Caltech Camera Traps) | Học ở 10 vị trí, kiểm ở 9 vị trí mới | 48.103 | [LILA BC](https://lila.science/datasets/caltech-camera-traps) |
| **Caltech Camera Traps**, ngoài CCT20 | Kiểm thêm ở 53 vị trí mới | 10.542 (10.442 ở vị trí có từ 20 vùng) | [LILA BC](https://lila.science/datasets/caltech-camera-traps) |
| **Snapshot Serengeti** | Học ở 178 vị trí, kiểm ở 44 vị trí mới, 32 loài | 22.732 | [LILA BC](https://lila.science/datasets/snapshot-serengeti) |

Cả hai bộ ghi giấy phép [CDLA-Permissive 1.0](https://cdla.io/permissive-1-0/). Danh sách vùng cắt trong kho lập từ tệp chú thích của hai bộ này. Dùng dữ liệu thì xin trích:

- S. Beery, G. Van Horn, P. Perona, "Recognition in Terra Incognita," ECCV 2018.
- A. Swanson và cộng sự, "Snapshot Serengeti, high-frequency annotated camera trap images of 40 mammalian species in an African savanna," *Scientific Data*, 2015. https://doi.org/10.1038/sdata.2015.26

Tệp ảnh mẫu `mau*.png` trong các gói zip và hai hình trên có ảnh cắt từ hai bộ này, chỉ có con vật.

## 7. Đọc các tệp kết quả

### Mở ra thử

```python
import io, json, zipfile
import numpy as np

z = zipfile.ZipFile('2_du_lieu_ket_qua/DG11_dot2.zip')
moi = json.loads(z.read('kq/ds_moi.json'))                        # 10.542 vùng cắt ở vị trí mới
lop = sorted({r['cat'] for r in json.loads(z.read('kq/ds.json'))})   # 15 lớp của CCT20
nhan = np.array([lop.index(r['cat']) for r in moi])
du_doan = np.load(io.BytesIO(z.read('kq/moi_b_p15.npy')))         # ViT-B, đệm 15%: 10 lần chạy × 10.542 vùng
print((du_doan == nhan).mean())                                   # khoảng 0,81
```

### Tên tệp dự đoán

Tên có dạng `<tập>_<mạng>_<kiểu cắt>.npy`. Mỗi hàng là một lần chạy, mỗi cột là một vùng cắt theo đúng thứ tự trong danh sách. Giá trị là số thứ tự của lớp trong danh sách lớp đã sắp xếp.

**Tập:**

| Ký hiệu | Vùng cắt | Danh sách |
|---|---|---|
| `pred`, `pred2` | 35.486 vùng kiểm của CCT20 | `ds.json`, bỏ các dòng `split = train` |
| `p5`, `p6`, `p7`, `p9`, `p10` | 18.786 vùng của TRANS Test (9 vị trí mới) | `ds.json`, `split = trans_test` |
| `f5` | 16.700 vùng kiểm còn lại của CCT20 | `ds_phu.json` |
| `moi`, `m5`, `m6`, `m7`, `m9`, `m10` | 10.542 vùng ở vị trí mới của Caltech | `ds_moi.json` |
| `e5`, `e6`, `e7`, `e9` | 7.299 vùng kiểm của Serengeti | `ds_ser.json`, `split = kiem` |
| `u5`, `v5` | TRANS Test và vị trí mới, dùng khung MegaDetector | `ds_gonm.json`, `ds_moim.json` |
| `s7` | Vị trí mới, ảnh học thu nhỏ cùng cách với ảnh kiểm | `ds_moi.json` |
| `b7` | Vị trí mới, bỏ lần lượt từng vị trí học: 10 lần bỏ × 3 lần chạy × 10.542 vùng | `ds_moi.json` |
| `t10r` | Đổi vị trí học, 100 lần rút mười vị trí: 100 lần × 5.057 vùng ở 42 vị trí kiểm cố định | `ds_vt.json`, chỉ các vị trí `kiem_rut` trong `vt_chia.json` |
| `t10c` | Đổi vị trí học, năm lần chia năm phần: 5 lần chia × 3 lần chạy × 29.867 vùng của 83 vị trí | `ds_vt.json` |
| `noi` | 1.000 vùng để so hai cách thu nhỏ ảnh | `ds_noi.json` |
| `dolr` | Thử bốn tốc độ học, 10 và 30 vòng | |

**Mạng:**

| Ký hiệu | Mạng |
|---|---|
| `b`, `s`, `v` | DINOv2 ViT-B/14, ViT-S/14, ViT-L/14 |
| `r` | ResNet-50 |
| `l`, `c` | CLIP ViT-L/14 (LAION-2B), BioCLIP 2 |
| `x`, `y`, `z` | ViT-B/14, ViT-S/14 và ResNet-50 với ảnh vào 518 px |

Riêng `t10r` và `t10c` dùng danh sách 12 lớp, lấy từ `ds_vt_du.json`. Tệp `vt_chia.json` ghi mười vị trí học của từng lần rút (`rut`), 42 vị trí kiểm (`kiem_rut`) và cách chia năm phần (`phan`).

**Kiểu cắt:**

![Các kiểu cắt](5_hinh/mau_kieu_cat.png)

| Ký hiệu | Nghĩa |
|---|---|
| `p0` đến `p100` | Đệm α = 0 đến 1,00 |
| `d40`, `d60`, `d100` | Cửa sổ 15% nhưng giảm độ phân giải bằng lúc nằm trong cửa sổ rộng |
| `k40`, `k60`, `k100` | Cửa sổ rộng, ngoài phần 15% tô xám |
| `m100` | Cửa sổ 100%, ngoài phần 15% làm mờ |
| `h100` | Cửa sổ 100% thu về 224 px rồi phóng lên 518 px, không thêm chi tiết |
| `n100`, `s100`, `t100` | Cửa sổ 100%, nền ghép từ vị trí khác; từ cùng vị trí, chuỗi khác; như `s100` nhưng lật ngang |
| `q15`, `q100` | Cửa sổ vuông, giữ tỉ lệ con vật |
| `g25`, `b25` | Đệm 25%, ngoài khung bao tô xám hoặc làm mờ |
| `full` | Cả khung ảnh, không cắt |

**Mạng học lại** (đợt 6 và 7) nằm trong tệp `.npz`: `ft_` học với một độ rộng, `ng_` học với độ rộng ngẫu nhiên, `lai_` học lại với tốc độ học khác. Phần đuôi là bộ ảnh (`cal` hoặc `ser`), độ rộng và số thứ tự lần chạy. Khóa `nhan_moi`, `nhan_gtt`, `nhan_ser` là dự đoán ở 63 vị trí thêm của Caltech, TRANS Test và Serengeti; khóa `moi`, `gtt`, `ser` là điểm số từng lớp. Ở tệp `ng_`, tên khóa có thêm độ rộng lúc kiểm, ví dụ `nhan_moi_p15`.

### Danh sách vùng cắt

Mỗi dòng trong `ds*.json` là một vùng:

| Khóa | Nghĩa |
|---|---|
| `id`, `img` | Mã khung bao và tên tệp ảnh trong bộ gốc |
| `W`, `H` | Cỡ ảnh gốc |
| `box` | Khung bao: x, y, rộng, cao, tính bằng điểm ảnh của ảnh gốc |
| `cat` | Loài |
| `split` | Tập học hay tập kiểm |
| `loc` | Vị trí camera |
| `date`, `seq` | Giờ chụp và mã chuỗi chụp |

### Tệp số đã tính

Trong `so_lieu_*.json`: `tb` là trung bình, `kt95` và `kt90` là khoảng tin cậy, `p` và `p_holm` là giá trị p trước và sau hiệu chỉnh Holm, `giam` là số vị trí bị giảm. `c9`, `c53`, `ser` là 9 vị trí mới của CCT20, 53 vị trí mới thêm và 44 vị trí Serengeti.

Trong mỗi gói zip, `kq/tk*.json` là thống kê do notebook tự tính. Mã ở `3_phan_tich` tính lại độc lập từ dự đoán thô rồi so với các tệp này.

## 8. Giả thuyết ghi trước khi chạy

Bảy giả thuyết được viết ra trước khi có kết quả. Bốn tệp trong [`4_gia_thuyet/`](4_gia_thuyet) giữ nguyên từng chữ. Chúng không được đăng ký ở kho công khai trước khi chạy, nên người ngoài không kiểm được ngày.

| | Giả thuyết | Kết quả | Tệp |
|---|---|---|---|
| H1 | Caltech, vị trí mới: đệm 40% và 100% đều kém 15% | **Không đạt** (100% kém rõ, 40% thì không) | `GIA_THUYET_DAT_TRUOC.md` |
| H2 | Caltech, vị trí mới: đệm 0, 5, 10% không kém 15% quá 1 điểm | **Không đạt** (10% đạt ở cả ba mạng) | `GIA_THUYET_DAT_TRUOC.md` |
| H3 | Serengeti: BioCLIP 2 được lợi khi cắt rộng | Đạt | `GIA_THUYET_SERENGETI.md` |
| H4 | Serengeti: BioCLIP 2 kém đi khi không đệm | Đạt | `GIA_THUYET_SERENGETI.md` |
| H5 | Caltech: học lại toàn mạng rồi, đệm 100% vẫn kém 15% | Đạt | `GIA_THUYET_FINETUNE.md` |
| H6 | Gộp bốn độ rộng hơn một độ rộng 15% | Đạt | `GIA_THUYET_FINETUNE.md` |
| H7 | Học với độ rộng ngẫu nhiên không kém độ rộng 15% quá 1 điểm | **Không đạt** (ba trong bốn phép so đạt) | `GIA_THUYET_DOT_7.md` |

Các phép so ở ảnh 518 px, kể cả đợt 9, nghĩ ra sau khi đã có kết quả, nên chỉ là thăm dò. Phép thử đổi vị trí học ở đợt 10 cũng nghĩ ra sau. Riêng cách đọc kết quả đợt 9 và đợt 10 thì chốt trước khi chạy, ghi ở ô đầu của mỗi notebook.

## 9. Giới hạn cần biết

- **Ở Caltech, chỉ mạng đóng băng ở đệm 15% và 100% được thử với vị trí học khác** (đợt 10). Phần học lại mạng, ảnh 518 px và gộp độ rộng vẫn dựa trên mười vị trí học gốc.
- **Chỉ học từ mười vị trí thì mức giảm tùy bộ nào.** Tính cả sai số do chọn vị trí học, khoảng tin cậy cho một bộ bất kỳ chỉ không chứa 0 ở ViT-S.
- **Phóng ảnh lấy lại được điểm chỉ thấy ở hai mạng DINOv2.** Các mạng này từng được học với ảnh 518 px, còn ResNet-50 ở đây học với ảnh 176 px. Ảnh phóng to cũng chia thành nhiều mảnh hơn, nên chưa tách được cỡ con vật khỏi số mảnh.
- **Chỉ có hai bộ ảnh**, khác nhau về loài, máy ảnh và số vị trí học. Chưa có ảnh rừng Việt Nam.
- **Khung bao do người vẽ**, hoặc là khung máy khớp với khung người vẽ. Chưa tính con vật bị máy bỏ sót hay khung báo nhầm.
- **Chưa thử** SpeciesNet, DINOv3, cắt ngẫu nhiên theo kiểu thường dùng khi học, và ảnh nguyên khung ở Serengeti.
- **Vì sao hai bộ ảnh cho kết quả khác nhau** thì phần lớn vẫn chưa giải thích được.

## 10. Giấy phép và trích dẫn

Kho này **chưa kèm giấy phép sử dụng lại**. Muốn dùng mã hay số liệu, xin mở một Issue để hỏi nhóm tác giả. Ảnh và chú thích gốc theo giấy phép của LILA BC ghi ở mục 6.

Bài báo đang chuẩn bị nộp, thông tin trích dẫn sẽ thêm sau khi được đăng.
