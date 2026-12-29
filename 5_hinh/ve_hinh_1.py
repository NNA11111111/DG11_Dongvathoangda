# Hình 1.   python ve_hinh_1.py  ->  fig1_windows.png
#   (a) vùng cắt thật đưa vào mạng, từ ảnh mẫu trong DG11_dot5.zip.   (b), (c) một ca mà ViT-B đóng băng đúng cả mười lần chạy ở một độ rộng và sai cả mười lần ở độ rộng kia, từ DG11_dot11.zip.
#   Hai ca ở hàng dưới là ảnh đầu tiên của mỗi nhóm theo thứ tự rút ngẫu nhiên (3_phan_tich/chon_vi_du_dot11.py), không chọn tay. Bốn ô dưới được tăng sáng cùng một cách (gamma 0,6) cho dễ nhìn khi in.
import io, json, zipfile, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from matplotlib.patches import Rectangle
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
O = Path(__file__).resolve().parent; K = O.parent / '2_du_lieu_ket_qua'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman'], 'mathtext.fontset': 'stix', 'font.size': 9})

# ---- hàng (a): hàng 6 của mau_moim (sóc, vị trí 24, Caltech); cửa sổ 100% không chạm mép ảnh. Vẽ kèm hàng 8 của mau_ser rồi chỉ lấy nửa trên, để giữ đúng cỡ ô
Z = zipfile.ZipFile(K / 'DG11_dot5.zip'); o = lambda t, h: [np.asarray(Image.open(io.BytesIO(Z.read(f'kq/{t}.png'))).convert('RGB'))[224 * h:224 * (h + 1), 224 * c:224 * (c + 1)] for c in range(5)]
f, A = plt.subplots(2, 5, figsize=(3.25, 1.42)); f.subplots_adjust(left=.052, right=.998, top=.872, bottom=.004, wspace=.045, hspace=.045)
for h, (t, k, ten) in enumerate((('mau_moim', 5, '(a) Caltech'), ('mau_ser', 7, '(b) Serengeti'))):
    for c, x in enumerate(o(t, k)):
        a = A[h, c]; a.imshow(x, interpolation='lanczos'); a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
        if c == 3:   # vẽ khung và hai cửa sổ hẹp lên cửa sổ rộng nhất
            for p, net, mau in ((0, '-', '#1f6fd6'), (.15, '-', 'white'), (.4, (0, (3, 2)), 'white')): e = 224 * (1 - p) / 3; a.add_patch(Rectangle((e, e), 224 * (1 + 2 * p) / 3, 224 * (1 + 2 * p) / 3, fill=False, ec=mau, lw=.8, ls=net))
        if h == 0: a.set_title(('α = 0', '0.15', '0.40', '1.00', '1.00, gray')[c], fontsize=8.5, pad=3)
    A[h, 0].set_ylabel(ten, fontsize=8, labelpad=2)
b = io.BytesIO(); f.savefig(b, dpi=600, facecolor='white'); tren = Image.open(b).convert('RGB')

# ---- hàng (b), (c)
z = np.load(io.BytesIO(zipfile.ZipFile(K / 'DG11_dot11.zip').read('kq/hinh/hinh11.npz'))); T = json.loads(str(z['thong_tin'])); chu = findfont('Times New Roman'); F = lambda c: ImageFont.truetype(chu, c)
TEN = dict(topi='topi', gazelleGrants='Grant’s gazelle', rodent='rodent', opossum='opossum'); W, a, khe, giua, H0 = 1950, 420, 12, 60, 470; y = H0 + 16; ra = Image.new('RGB', (W, y + 64 + 62 + a), 'white'); ra.paste(tren.crop((0, 0, W, H0)), (0, 0)); d = ImageDraw.Draw(ra); x0 = (W - (4 * a + 2 * khe + giua)) // 2
viet = lambda t, x, y, c, mau='black': d.text((x - d.textlength(t, font=F(c)) / 2, y), t, font=F(c), fill=mau); sang = lambda q: Image.fromarray((255 * (q / 255.) ** .6).round().astype(np.uint8)).resize((a, a), Image.BICUBIC)
for k, n in enumerate('AB'):
    i = next(i for i, r in enumerate(T) if r['nhom'] == n); x = x0 + k * (2 * a + khe + giua); viet(('(b) Caltech', '(c) Serengeti')[k], x + a + khe / 2, y, 60); ten = [TEN[T[i]['loai']], TEN[T[i]['doan_sai']]][::1 if k == 0 else -1]
    for j, v in enumerate(('p15', 'p100')): ra.paste(sang(z[f'anh_{v}'][i]), (x + j * (a + khe), y + 126)); viet(f'{("0.15", "1.00")[j]}: {ten[j]}', x + j * (a + khe) + a / 2, y + 62, 54, '#b00000' if j != k else 'black')
ra.save(O / 'fig1_windows.png', dpi=(600, 600))
