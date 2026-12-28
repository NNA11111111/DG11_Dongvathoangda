# Hình minh họa các kiểu cắt, lấy từ ảnh mẫu trong DG11_dot7.zip.   python ve_hinh_mau.py  ->  mau_kieu_cat.png
import io, zipfile, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from pathlib import Path; from PIL import Image
O = Path(__file__).resolve().parent; I = np.asarray(Image.open(io.BytesIO(zipfile.ZipFile(O.parent / '2_du_lieu_ket_qua/DG11_dot7.zip').read('kq/mau7.png'))).convert('RGB'))
COT = ('p15\nđệm 15%', 'p100\nđệm 100%', 'q15\nvuông, 15%', 'q100\nvuông, 100%', 'k100\nviền xám', 'm100\nviền mờ'); THU = (0, 2, 1, 3, 4, 5); HANG = (4, 6, 9, 13)   # cột và hàng lấy trong mau7.png
f, A = plt.subplots(len(HANG), 6, figsize=(7.2, 5.1)); f.subplots_adjust(left=.004, right=.996, top=.9, bottom=.006, wspace=.03, hspace=.03)
for a, h in zip(A, HANG):
    for b, c in zip(a, THU): b.imshow(I[224 * h:224 * (h + 1), 224 * c:224 * (c + 1)]); b.axis('off')
[a.set_title(t, fontsize=9) for a, t in zip(A[0], COT)]; f.savefig(O / 'mau_kieu_cat.png', dpi=110, facecolor='white')
