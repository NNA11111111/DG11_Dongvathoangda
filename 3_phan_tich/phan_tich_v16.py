# Phép tính thêm: không đệm ở tám mạng, macro-F1 kèm khoảng tin cậy, mạng α ngẫu nhiên gộp bốn độ rộng, cho hai bộ ảnh giống nhau rồi so.   python phan_tich_v16.py  ->  so_lieu_v16.json
import collections, io, json, sys, zipfile, numpy as np, pandas as pd
from pathlib import Path; from scipy import stats
O = Path(__file__).resolve().parent; Z = {k: zipfile.ZipFile(O.parent / '2_du_lieu_ket_qua' / f'DG11_dot{k}.zip') for k in (2, 3, 5, 6, 7)}; J = lambda k, t: json.loads(Z[k].read(f'kq/{t}')); A = lambda k, t: np.load(io.BytesIO(Z[k].read(f'kq/{t}'))); ra = {}
DS = J(5, 'ds.json'); TE = [r for r in DS if r['split'] != 'train']; i9 = np.array([r['split'] == 'trans_test' for r in TE]); RS = J(5, 'ds_ser.json'); CL = np.array(sorted({r['cat'] for r in DS})); LS = np.array(sorted({r['cat'] for r in RS if r['split'] == 'train'}))
X = dict(c9=[r for r in TE if r['split'] == 'trans_test'], c53=J(5, 'ds_moi.json'), ser=[r for r in RS if r['split'] == 'kiem']); assert X['c53'] == J(7, 'ds_moi.json'); L = dict(c9=CL, c53=CL, ser=LS); IT = dict(c9=1, c53=20, ser=20); KEY = dict(c9='gtt', c53='moi', ser='ser'); T3 = ('c9', 'c53', 'ser'); BO = lambda t: 'ser' if t == 'ser' else 'cal'
y = {t: np.searchsorted(L[t], [r['cat'] for r in X[t]]) for t in T3}; lo = {t: np.array([str(r['loc']) for r in X[t]]) for t in T3}; giu = {t: pd.Series(lo[t]).groupby(lo[t]).transform('size').to_numpy() >= IT[t] for t in T3}
def bang5(k, m, v, t): a = A(k, f'{dict(c9="p", c53="m", ser="e")[t]}{str(k)[0]}_{m}_{v}.npy'); return a[:, i9] if t == 'c9' and a.shape[1] == len(TE) else a
def du(m, v, t):   # dự đoán (seed, vùng), chỉ số lớp. m thường: đóng băng; S, R, C: học lại; x, y: ảnh 518 px
    if m in 'SRC': return np.stack([A(6, f'ft_{m.lower()}_{BO(t)}_{v}_{s}.npz')[f'nhan_{KEY[t]}'] for s in range(3)]).astype(int)
    if m == 'v' or t == 'ser' and m in 'lxy': return bang5(6, m, v, t).astype(int)
    if m in 'lxy' or t == 'ser': return bang5(5, m, v, t).astype(int)
    if t == 'c53': return A(3 if m == 'c' else 2, f'moi_{m}_{v}.npy').astype(int)
    return A(3 if m == 'c' else 2, f'pred2_{m}_{v}.npy')[:, i9].astype(int)
def vt(t, d, mask=None, it=None): k = giu[t] if mask is None else mask; s = pd.Series(100 * np.asarray(d, float)[k]).groupby(lo[t][k]); return s.mean()[s.size() >= (it or IT[t])]
def tom(D): D = np.asarray(D, float); n = len(D); tb, se = D.mean(), D.std(ddof=1) / n ** .5; a, b = stats.t.ppf([.975, .95], n - 1); return dict(tb=float(tb), kt95=[float(tb - a * se), float(tb + a * se)], kt90=[float(tb - b * se), float(tb + b * se)], n=n)
ch = lambda m, a, b, t: (du(m, a, t) == y[t]).mean(0) - (du(m, b, t) == y[t]).mean(0); P4 = ('p0', 'p15', 'p40', 'p100')

# ---- không đệm so với 15%, tám mạng (LoRA không chạy ở mức 0); mức 60% ở 53 vị trí
ra['khong_dem'] = {t: {m: tom(vt(t, ch(m, 'p0', 'p15', t))) for m in 'sbvrlcSR'} for t in T3}; ra['p60'] = {m: tom(vt('c53', ch(m, 'p60', 'p15', 'c53'))) for m in 'bsrc'}
# ---- Bảng 4: một mạng học với α ngẫu nhiên, lấy trung bình xác suất ở bốn độ rộng lúc kiểm; so với mức 15% và với gộp bốn mạng
def gop4(m, t, ng): return np.stack([sum((A(7, f'ng_{m.lower()}_{BO(t)}_{s}.npz')[f'{KEY[t]}_{v}'] if ng else A(6, f'ft_{m.lower()}_{BO(t)}_{v}_{s}.npz')[KEY[t]]).astype(np.float32) for v in P4).argmax(1) for s in range(3)])
ra['nn_gop'] = {}
for t in T3:
    Q = {m: dict(nn=vt(t, (gop4(m, t, 1) == y[t]).mean(0)), bon=vt(t, (gop4(m, t, 0) == y[t]).mean(0)), co=vt(t, (du(m, 'p15', t) == y[t]).mean(0))) for m in 'SR'}; tb2 = lambda k: (Q['S'][k] + Q['R'][k]) / 2; ra['nn_gop'][t] = dict(hon_15=tom(tb2('nn') - tb2('co')), hon_bon=tom(tb2('nn') - tb2('bon')), bon_hon_15=tom(tb2('bon') - tb2('co')))
# ---- macro-F1: đổi từ 15% lên 100%; khoảng 95% bằng 2.000 lần rút lại vị trí camera. hiem: loài có dưới 200 vùng học
def f1_vt(t, m, g):
    k = giu[t]; l = pd.factorize(lo[t][k])[0]; n = l.max() + 1; yy = y[t][k]; K = len(L[t]); hoc = collections.Counter(np.searchsorted(L[t], [r['cat'] for r in (RS if t == 'ser' else DS) if r['split'] == 'train']).tolist()); ct = np.bincount(yy, minlength=K); C = ct >= 20; H = C & np.array([hoc[c] < 200 for c in range(K)]); W = np.vstack([np.ones(n), *[np.bincount(g.integers(0, n, n), minlength=n) for _ in range(2000)]]); N = np.zeros((n, K)); np.add.at(N, (l, yy), 1); F = {}
    for v in ('p15', 'p100'):
        o = 0
        P_ = du(m, v, t)
        for p in P_[:, k]: tp, pr = np.zeros((n, K)), np.zeros((n, K)); np.add.at(pr, (l, p), 1); np.add.at(tp, (l, yy), p == yy); o = o + 200 * (W @ tp) / np.maximum(1, W @ pr + W @ N)
        F[v] = o / len(P_)
    d = F['p100'] - F['p15']; co = W @ N > 0; q = lambda M: np.where(co & M, d, 0).sum(1) / np.maximum(1, (co & M).sum(1)); r = lambda M: (lambda z: dict(tb=float(z[0]), kt95=[float(i) for i in np.percentile(z[1:], [2.5, 97.5])]))(q(M)); return dict(f1_15=float(F['p15'][0][C].mean()), doi=r(C), lop=int(C.sum()), **(dict(hiem=r(H), so_hiem=int(H.sum())) if H.any() else {}))
ra['f1'] = {t: {m: f1_vt(t, m, np.random.default_rng(1)) for m in 'sbvrlcSRC'} for t in ('c53', 'ser')}
# ---- vì sao hai bộ khác nhau: mép ảnh, cỡ con vật, ban đêm; rồi cho hai bộ giống nhau về số con, cỡ con vật, ngày đêm và mép ảnh
def mo_ta(t):
    R = X[t]; b = np.array([r['box'] for r in R], float); W, H = [np.array([r[k] for r in R], float) for k in 'WH']; gio = np.array([int(r['date'][11:13]) for r in R]); im = collections.defaultdict(list); [im[r['img']].append(i) for i, r in enumerate(R)]; cx, cy = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2; ban = np.zeros(len(R), bool)
    for z in im.values():
        for i in z: ban[i] = any(j != i and abs(cx[j] - cx[i]) <= 1.5 * b[i, 2] and abs(cy[j] - cy[i]) <= 1.5 * b[i, 3] for j in z)
    x0, y0, x1, y1 = np.maximum(0, b[:, 0] - b[:, 2]), np.maximum(0, b[:, 1] - b[:, 3]), np.minimum(W, b[:, 0] + 2 * b[:, 2]), np.minimum(H, b[:, 1] + 2 * b[:, 3])
    return pd.DataFrame(dict(loc=lo[t], ban=ban, dem=(gio < 6) | (gio >= 19), tron=(b[:, 0] >= b[:, 2]) & (b[:, 0] + 2 * b[:, 2] <= W) & (b[:, 1] >= b[:, 3]) & (b[:, 1] + 2 * b[:, 3] <= H), co=np.digitize(np.sqrt(b[:, 2] * b[:, 3]) * 1024 / np.maximum(W, H), [64, 128, 256]), con_lai=(x1 - x0) * (y1 - y0) / (9 * b[:, 2] * b[:, 3]), ti_le=100 * b[:, 2] * b[:, 3] / (W * H), **{m: 100 * ch(m, 'p100', 'p15', t) for m in 'bsrc'}))
M_ = {t: mo_ta(t) for t in ('c53', 'ser')}; ra['mo_ta'] = {t: dict(cat=100 * float((~M.tron[giu[t]]).mean()), con_lai=100 * float(M.con_lai[giu[t]].mean()), ti_le=float(M.ti_le[giu[t]].median()), dem=100 * float(M.dem[giu[t]].mean()), khong_cat={m: tom(vt(t, M[m] / 100, M.tron.to_numpy())) for m in 'bsrc'}) for t, M in M_.items()}
g = np.random.default_rng(3); C, S = [M_[t][giu[t] & ~M_[t].ban.to_numpy()] for t in ('c53', 'ser')]; cot = ['co', 'dem', 'tron']; bsrc = list('bsrc')
def tong(D): D = D.assign(o=D.co * 4 + D.dem * 2 + D.tron); l, _ = pd.factorize(D['loc']); n = l.max() + 1; T_, N_ = np.zeros((n, 16, 4)), np.zeros((n, 16)); np.add.at(T_, (l, D.o.to_numpy(int)), D[bsrc].to_numpy()); np.add.at(N_, (l, D.o.to_numpy(int)), 1); return T_, N_
(TC, NC), (TS, NS) = tong(C), tong(S)
def lech(a, b): nc, ns = a @ NC, b @ NS; k = (nc >= 30) & (ns >= 30); w = (nc + ns)[k] / (nc + ns)[k].sum(); f = lambda T_, N_, z: np.einsum('l,lok->ok', z, T_)[k] / N_[k][:, None]; return w @ (f(TS, ns, b) - f(TC, nc, a))
d0 = lech(np.ones(len(NC)), np.ones(len(NS))); B = np.array([lech(np.bincount(g.integers(0, len(NC), len(NC)), minlength=len(NC)).astype(float), np.bincount(g.integers(0, len(NS), len(NS)), minlength=len(NS)).astype(float)) for _ in range(2000)]); ra['can_bang'] = {m: dict(tb=float(d0[i]), kt95=[float(z) for z in np.percentile(B[:, i], [2.5, 97.5])]) for i, m in enumerate('bsrc')}

(O / 'so_lieu_v16.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8')
if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8'); s = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['tb'], *q['kt95'])
    for t in T3: print('không đệm − 15%', t, {m: s(q) for m, q in ra['khong_dem'][t].items()}); print('   α ngẫu nhiên gộp bốn độ rộng', {k: s(q) for k, q in ra['nn_gop'][t].items()})
    print('60% − 15%, 53 vị trí', {m: s(q) for m, q in ra['p60'].items()})
    for t in ra['f1']: print('macro-F1', t, {m: ('%.1f' % q['f1_15'], s(q['doi']), s(q['hiem']) if 'hiem' in q else '') for m, q in ra['f1'][t].items()})
    print({t: {k: round(v, 1) for k, v in q.items() if k != 'khong_cat'} | {m: s(z) for m, z in q['khong_cat'].items()} for t, q in ra['mo_ta'].items()}); print('cân hai bộ', {m: s(q) for m, q in ra['can_bang'].items()})
