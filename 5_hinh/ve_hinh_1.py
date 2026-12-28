# Hình 1: vùng cắt thật đưa vào mạng, lấy từ ảnh mẫu trong DG11_dot5.zip.   python ve_hinh_1.py  ->  fig1_windows.png
import io, json, zipfile, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
from PIL import Image
O = Path(__file__).resolve().parent; K = O.parent / '2_du_lieu_ket_qua'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6, 'axes.edgecolor': '#666666', 'xtick.color': '#444444', 'ytick.color': '#444444', 'xtick.major.width': .6, 'ytick.major.width': .6})

# ---- Hình 1: hàng 6 của mau_moim (sóc, vị trí 24, Caltech), hàng 8 của mau_ser (đà điểu, vị trí M13, Serengeti); cửa sổ 100% của cả hai không chạm mép ảnh
Z = zipfile.ZipFile(K / 'DG11_dot5.zip'); o = lambda t, h: [np.asarray(Image.open(io.BytesIO(Z.read(f'kq/{t}.png'))).convert('RGB'))[224 * h:224 * (h + 1), 224 * c:224 * (c + 1)] for c in range(5)]
f, A = plt.subplots(2, 5, figsize=(3.25, 1.42)); f.subplots_adjust(left=.052, right=.998, top=.872, bottom=.004, wspace=.045, hspace=.045)
for h, (t, k, ten) in enumerate((('mau_moim', 5, '(a) Caltech'), ('mau_ser', 7, '(b) Serengeti'))):
    for c, x in enumerate(o(t, k)):
        a = A[h, c]; a.imshow(x, interpolation='lanczos'); a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
        if c == 3:   # vẽ khung và hai cửa sổ hẹp lên cửa sổ rộng nhất
            for p, net, mau in ((0, '-', '#1f6fd6'), (.15, '-', 'white'), (.4, (0, (3, 2)), 'white')): e = 224 * (1 - p) / 3; a.add_patch(Rectangle((e, e), 224 * (1 + 2 * p) / 3, 224 * (1 + 2 * p) / 3, fill=False, ec=mau, lw=.8, ls=net))
        if h == 0: a.set_title(('α = 0', '0.15', '0.40', '1.00', '1.00, gray')[c], fontsize=8.5, pad=3)
    A[h, 0].set_ylabel(ten, fontsize=8, labelpad=2)
f.savefig(O / 'fig1_windows.png', dpi=600, facecolor='white')
