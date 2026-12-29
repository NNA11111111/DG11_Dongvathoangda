# Đợt 1: độ chính xác của ba mạng đóng băng trên CCT20, chín độ rộng.   python so_lieu_bai.py  ->  so_lieu_bai.json
import json, sys, collections, numpy as np
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8')
O_DAY = Path(__file__).resolve().parent; K = (Path(sys.argv[1]) if len(sys.argv) > 1 else O_DAY.parent / '2_du_lieu_ket_qua' / 'dot1') / 'kq'; B = 2000
MANG = 'bsr'; P = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; V = P + ['g25', 'b25', 'full']; TAP = ('cis_val', 'trans_val', 'cis_test', 'trans_test')
LOP = {1: 'opossum', 3: 'raccoon', 5: 'squirrel', 6: 'bobcat', 7: 'skunk', 8: 'dog', 9: 'coyote', 10: 'rabbit', 11: 'bird', 16: 'cat', 21: 'badger', 33: 'car', 34: 'deer', 51: 'fox', 99: 'rodent'}   # mã lớp của Caltech Camera Traps
doc = lambda t: json.loads((K / t).read_text(encoding='utf-8'))
ds = doc('ds.json'); cl = sorted({r['cat'] for r in ds}); assert set(cl) == set(LOP); te = [r for r in ds if r['split'] != 'train']
y = np.array([cl.index(r['cat']) for r in te]); sp, lo, sq, im = [np.array([str(r[k]) for r in te]) for k in ('split', 'loc', 'seq', 'img')]; gio = np.array([int(r['date'][11:13]) for r in te]); dem = (gio >= 19) | (gio < 6)
PR = {(m, v): np.load(K / f'pred_{m}_{v}.npy') for m in MANG for v in V}; OK = {k: p == y for k, p in PR.items()}; TK = {m: doc(f'tk_{m}.json') for m in MANG}; LLO = {m: doc(f'llo_{m}.json') for m in MANG}
ra = {}

# 1. Dữ liệu
ra['du_lieu'] = {s: dict(vung=len(R), khung=len({r['img'] for r in R}), chuoi=len({r['seq'] for r in R}), vi_tri=len({r['loc'] for r in R}), lop={LOP[c]: n for c, n in collections.Counter(r['cat'] for r in R).most_common()})
                 for s in ('train',) + TAP for R in [[r for r in ds if r['split'] == s]]}
tr = [r for r in ds if r['split'] == 'train']; s0 = {r['seq'] for r in tr}; ra['trung_chuoi_voi_train'] = {s: int(len(set(sq[sp == s]) & s0)) for s in TAP}
ra['lop_mot_vi_tri_train'] = {LOP[c]: [next(iter(L)), sum(r['cat'] == c for r in tr)] for c in cl if len(L := {r['loc'] for r in tr if r['cat'] == c}) == 1}
def phu(r, a):   # tỉ lệ diện tích khung hình mà cửa sổ cắt chiếm
    x, y_, w, h = r['box']; return max(0, min(r['W'], x + w + a * w) - max(0, x - a * w)) * max(0, min(r['H'], y_ + h + a * h) - max(0, y_ - a * h)) / (r['W'] * r['H'])
A = {a: np.array([phu(r, a) for r in ds]) for a in (0, .15, 1)}; ra['dien_tich'] = {str(a): dict(trung_vi=100 * float(np.median(z)), ca_khung=100 * float((z > .99).mean())) for a, z in A.items()}
n_im = collections.Counter(r['img'] for r in ds); ra['vung_o_khung_nhieu_con'] = 100 * sum(n for n in n_im.values() if n > 1) / len(ds)

# 2. Độ chính xác, macro-F1 (chỉ các lớp có từ 20 vùng cắt trong tập đó)
def f1(p, t, C): return 100 * np.mean([2 * ((p == c) & (t == c)).sum() / max(1, (p == c).sum() + (t == c).sum()) for c in C])
ra['acc'] = {m: {v: {s: [100 * OK[m, v][:, sp == s].mean(1).mean(), 100 * OK[m, v][:, sp == s].mean(1).std(ddof=1)] for s in TAP} for v in V} for m in MANG}; ra['f1'] = {}
for s in TAP:
    k = sp == s; C = [c for c in range(len(cl)) if (y[k] == c).sum() >= 20]; ra['f1'][s] = dict(so_lop=len(C), **{m: float(np.mean([f1(p, y[k], C) for p in PR[m, 'p15'][:, k]])) / 100 for m in MANG})

# 3. Bootstrap theo cụm, dùng chung mẫu cho mọi phép so trên cùng một tập
def cum(t, g):
    _, i = np.unique(g[sp == t], return_inverse=True); r = np.random.default_rng(0); n = np.bincount(i)
    return i, np.concatenate([r.multinomial(len(n), np.full(len(n), 1 / len(n)), size=200) for _ in range(B // 200)])
CUM = {(t, k): cum(t, g) for t in ('cis_test', 'trans_test') for k, g in (('chuoi', sq), ('vi_tri', lo))}
def bs(tu, mau, t, k): i, W = CUM[t, k]; nguyen = lambda x: np.rint(np.bincount(i, weights=x)).astype(np.int64); return 10 * (W @ nguyen(10 * tu)) / (W @ nguyen(mau))   # mười lần chạy nên 10 * tu là số nguyên; tính bằng số nguyên thì mọi máy ra cùng một kết quả
def ci(x): return [float(z) for z in np.percentile(x, [2.5, 97.5])]
def so(m, a, b, t):
    k = sp == t; d = OK[m, a][:, k].mean(0) - OK[m, b][:, k].mean(0); x = bs(d, np.ones(k.sum()), t, 'chuoi'); L = [d[lo[k] == l].mean() for l in np.unique(lo[k])]
    return dict(d=100 * float(d.mean()), chuoi=ci(x), vi_tri=ci(bs(d, np.ones(k.sum()), t, 'vi_tri')), p_chuoi=float(max(2 * min((x <= 0).mean(), (x >= 0).mean()), 1 / B)), p_seed=float(stats.ttest_rel(OK[m, a][:, k].mean(1), OK[m, b][:, k].mean(1)).pvalue), duong=[int(sum(z > 0 for z in L)), len(L)])
def holm(D):
    for k in ('p_chuoi', 'p_seed'):
        c = 0
        for i, n in enumerate(sorted(D, key=lambda n: D[n][k])): c = max(c, min(1, (len(D) - i) * D[n][k])); D[n][k + '_holm'] = c
    return D
ra['so_p15'] = {m: {t: {v: dict(d=z['d'], chuoi=z['seq'][:2], khung=z['frame'][:2], p_chuoi=z['p_seq_holm'], p_seed=z['p_run_holm'], ro=z['p_seq_holm'] < .05 and z['p_run_holm'] < .05) for v, z in TK[m]['diff'][t].items()} for t in ('cis_test', 'trans_test')} for m in MANG}
ra['so_p15_vi_tri'] = {m: {v: so(m, v, 'p15', 'trans_test') for v in V if v != 'p15'} for m in MANG}
ra['nen'] = {m: holm({f'{v}_{t}': so(m, v, 'p25', t) for v in ('g25', 'b25') for t in ('cis_test', 'trans_test')}) for m in MANG}   # Holm trong 4 phép so của mỗi mạng

# 4. Chọn độ rộng
ra['llo'] = {m: {v: TK[m]['sel'][v]['site'] for v in P} for m in MANG}; ra['chon'] = {m: TK[m]['chosen'] for m in MANG}; ra['chon_cis_val'] = {m: {t: so(m, ra['chon'][m]['site'], ra['chon'][m]['cis_val'], t) for t in ('cis_test', 'trans_test')} for m in MANG}
r = np.random.default_rng(7); ra['chon_lap_lai'] = {}
for m in MANG:
    X = np.array([[100 * np.mean(z) for z in LLO[m][v].values()] for v in P]); w = r.multinomial(X.shape[1], np.full(X.shape[1], 1 / X.shape[1]), size=10000); ra['chon_lap_lai'][m] = {P[k]: n / 100 for k, n in collections.Counter((X @ w.T).argmax(0)).most_common()}
ra['llo_vi_tri_120'] = {m: [min(q := [100 * float(np.mean(LLO[m][v]['120'])) for v in P]), max(q)] for m in MANG}

# 5. Ảnh ban đêm (19:00 đến trước 06:00), mức đệm 15%: sai số đêm trừ sai số ngày
ra['dem'] = {t: dict(ti_le=100 * float(dem[sp == t].mean())) for t in ('cis_test', 'trans_test')}
for t in ra['dem']:
    k = sp == t; N = dem[k].astype(float)
    for m in MANG: e = 1 - OK[m, 'p15'][:, k].mean(0); ra['dem'][t][m] = dict(dem=100 * float(e[N == 1].mean()), ngay=100 * float(e[N == 0].mean()), chenh=100 * float(e[N == 1].mean() - e[N == 0].mean()), chuoi=ci(bs(e * N, N, t, 'chuoi') - bs(e * (1 - N), 1 - N, t, 'chuoi')), vi_tri=ci(bs(e * N, N, t, 'vi_tri') - bs(e * (1 - N), 1 - N, t, 'vi_tri')))
(O_DAY / 'so_lieu_bai.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8')
if __name__ == '__main__':
    for k in ('du_lieu', 'trung_chuoi_voi_train', 'lop_mot_vi_tri_train', 'dien_tich', 'vung_o_khung_nhieu_con', 'f1', 'nen', 'chon_cis_val', 'chon_lap_lai', 'llo_vi_tri_120', 'dem'): print(k, json.dumps(ra[k], ensure_ascii=False, default=float))
