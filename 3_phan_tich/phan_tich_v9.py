# Khả năng phát hiện của phép kiểm (mô phỏng).   python phan_tich_v9.py  ->  so_lieu_v9.json
import io, itertools, json, sys, zipfile, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; Z = {k: zipfile.ZipFile(O.parent / '2_du_lieu_ket_qua' / f'DG11_dot{k}.zip') for k in (2, 3)}; f = float; J = lambda k, t: json.loads(Z[k].read('kq/' + t)); A = lambda k, t: np.load(io.BytesIO(Z[k].read('kq/' + t)))
R, Q = pd.DataFrame(J(3, 'ds.json')), pd.DataFrame(J(3, 'ds_moi.json')); CL = sorted(R['cat'].unique()); ma = lambda d: d['cat'].map({c: i for i, c in enumerate(CL)}).to_numpy(); T = R[R.split != 'train'].reset_index(drop=True); g53 = (Q.groupby('loc').id.transform('size') >= 20).to_numpy(); ND = {'moi': (ma(Q), g53, 'moi', Q), 'trans_test': (ma(T), (T.split == 'trans_test').to_numpy(), 'pred2', T)}; M4 = 'bsrc'; du = lambda t, m, v: A(3 if m == 'c' else 2, f'{ND[t][2]}_{m}_{v}.npy')
ra = {'f1': {}, 'f1_acc': {}}
def F1(p, y, C):   # macro-F1 của một seed, trên các lớp có từ 20 vùng cắt trong tập
    n = np.bincount(y * 15 + p, minlength=225).reshape(15, 15); tp = np.diag(n); return np.mean([2 * tp[c] / (n[c].sum() + n[:, c].sum()) for c in C])
for t, (y, k, _, d) in ND.items():
    C = [c for c in range(15) if (y[k] == c).sum() >= 20]; ra['f1'][t] = {'so_lop': len(C)}
    for m in M4:
        g = {v: np.array([F1(p[k].astype(int), y[k], C) for p in du(t, m, v)]) * 100 for v in ('p15', 'p40', 'p100')}; ra['f1'][t][m] = {v: f((g[v] - g['p15']).mean()) for v in ('p40', 'p100')} | {'p15': f(g['p15'].mean())}
# sức phát hiện của phép kiểm H1: dịch các chênh lệch 40% quan sát được để trung bình đúng bằng −1 hoặc −2 điểm, lấy mẫu lại 53 vị trí, chạy đúng quy trình đổi dấu + Holm trên năm mức
loc = Q['loc'].to_numpy(); y, k, _, _ = ND['moi']; RONG = ['p20', 'p25', 'p40', 'p60', 'p100']; vt = lambda m, v: 100 * pd.Series(((du('moi', m, v) == y).mean(0) - (du('moi', m, 'p15') == y).mean(0))[k]).groupby(loc[k]).mean().to_numpy(); r = np.random.default_rng(7); S = (r.integers(0, 2, size=(2000, 53)) * 2 - 1).astype(np.float64); ra['suc_manh'] = {}
for m in 'bsr':
    D = np.stack([vt(m, v) for v in RONG]); ra['suc_manh'][m] = {}
    for h in (1, 2):
        X = D.copy(); X[2] += -h - X[2].mean(); n = 0
        for _ in range(1000):
            E = X[:, r.integers(0, 53, 53)].astype(np.float64); p = ((np.abs(E @ S.T) >= np.abs(E.sum(1))[:, None] - 1e-3).sum(1) + 1) / 2001; o = np.argsort(p); c = np.maximum.accumulate(np.minimum(1, p[o] * (5 - np.arange(5)))); n += c[list(o).index(2)] < .05 and E[2].mean() < 0
        ra['suc_manh'][m][str(h)] = n / 10
# khung bị mép ảnh cắt làm đổi tỉ lệ: méo ở 15% so với 100%
def ti_le(d, p): b = np.array(d.box.tolist()); w, h = d.W.to_numpy(), d.H.to_numpy(); x1, y1, x2, y2 = b[:, 0] - p * b[:, 2], b[:, 1] - p * b[:, 3], b[:, 0] + (1 + p) * b[:, 2], b[:, 1] + (1 + p) * b[:, 3]; q = (np.minimum(w, x2) - np.maximum(0, x1)) / (np.minimum(h, y2) - np.maximum(0, y1)); return q
a, b = ti_le(R, .15), ti_le(R, 1); ra['meo'] = {'dai_hon_1.5': {'p15': f(100 * (np.maximum(a, 1 / a) > 1.5).mean()), 'p100': f(100 * (np.maximum(b, 1 / b) > 1.5).mean())}, 'doi_hon_15%': f(100 * (np.maximum(a / b, b / a) > 1.15).mean())}
(O / 'so_lieu_v9.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8'); print(json.dumps(ra, ensure_ascii=False, indent=1))
