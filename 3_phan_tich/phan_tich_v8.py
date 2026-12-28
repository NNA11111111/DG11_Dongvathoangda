# Các phép so thêm ở đợt 1 đến 4.   python phan_tich_v8.py  ->  so_lieu_v8.json
import hashlib, io, json, sys, zipfile, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; Z = {k: zipfile.ZipFile(O.parent / '2_du_lieu_ket_qua' / f'DG11_dot{k}.zip') for k in (2, 3, 4)}; f = float; J = lambda k, t: json.loads(Z[k].read('kq/' + t)); A = lambda k, t: np.load(io.BytesIO(Z[k].read('kq/' + t)))
P = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; M3, M4 = 'bsr', 'bsrc'; DOT = dict(b=2, s=2, r=2, c=3); NEW = 'trans_test'
R, Q = pd.DataFrame(J(3, 'ds.json')), pd.DataFrame(J(3, 'ds_moi.json')); CL = sorted(R['cat'].unique()); ma = lambda d: d['cat'].map({c: i for i, c in enumerate(CL)}).to_numpy(); T, TR = [R[k].reset_index(drop=True) for k in (R.split != 'train', R.split == 'train')]; g53 = (Q.groupby('loc').id.transform('size') >= 20).to_numpy()
CAT = P + ['k40', 'k60', 'k100', 'd40', 'd60', 'd100']; ND = {'moi': (Q, g53, 'moi'), NEW: (T, (T.split == NEW).to_numpy(), 'pred2'), 'cis_test': (T, (T.split == 'cis_test').to_numpy(), 'pred2')}; OK = {(a, m, v): (A(DOT[m], f'{a}_{m}_{v}.npy') == y).mean(0) for a, y in (('moi', ma(Q)), ('pred2', ma(T))) for m in M4 for v in CAT}
def vt(t, m, *cap): d, k, a = ND[t]; return 100 * pd.Series(sum(s * OK[a, m, v] for s, v in cap)[k]).groupby(d['loc'].to_numpy()[k]).mean().to_numpy()
def tom(D): n = len(D); h = stats.t.ppf(.975, n - 1) * stats.sem(D); return dict(tb=f(D.mean()), nua=f(h), kt95=[f(D.mean() - h), f(D.mean() + h)])
def hai(a, b, B=20000):   # so thẳng hai nhóm vị trí: Welch và hoán vị nhãn nhóm
    w = stats.ttest_ind(a, b, equal_var=False); c = w.confidence_interval(); x = np.r_[a, b]; g = np.random.default_rng(5); n = len(a); d = a.mean() - b.mean(); q = np.array([(lambda z: z[:n].mean() - z[n:].mean())(g.permutation(x)) for _ in range(B)]); return dict(hieu=f(d), kt95=[f(c.low), f(c.high)], p=f(w.pvalue), p_hoan_vi=f(((np.abs(q) >= abs(d) - 1e-9).sum() + 1) / (B + 1)))
ra = {}; ra['hai_nhom'] = {'p40': {m: hai(vt('moi', m, (1, 'p40'), (-1, 'p15')), vt(NEW, m, (1, 'p40'), (-1, 'p15'))) for m in M3}, 'nen40': {m: hai(vt('moi', m, (1, 'p40'), (-1, 'k40')), vt(NEW, m, (1, 'p40'), (-1, 'k40'))) for m in M3}}
ra['co_nho'] = {t: {a: {m: tom(vt(t, m, (1, 'k' + a), (-1, 'd' + a))) for m in M4} for a in ('40', '60', '100')} for t in ('moi', NEW)}
tb = {t: {m: {v: vt(t, m, (1, v)).mean() for v in P} for m in M4} for t in ('moi', NEW)}; ra['mat_nhieu_nhat'] = {t: {v: f(max(max(tb[t][m].values()) - tb[t][m][v] for m in M4)) for v in P} for t in tb}
S7 = json.loads((O / 'so_lieu_v7.json').read_text(encoding='utf-8')); L = S7['quy_tac']; tbm = lambda t, k, ms: np.mean([vt(t, m, (1, L[k]['chon'][m])) for m in ms], 0)
ra['quy_tac_so'] = {f'{a}-{b}|{n}': {t: tom(tbm(t, a, ms) - tbm(t, b, ms)) for t in ('moi', NEW)} for a, b, ms, n in (('bo_vi_tri', 'co_dinh', M3, 'ba mạng đầu'), ('cis_test', 'bo_vi_tri', M4, 'bốn mạng'))}
# tỉ lệ lỗi tăng ở mức 100%: cùng ngày, cách từ 14 ngày, để riêng vị trí; và lấy mẫu lại vị trí khi chọn độ rộng
l = TR['loc'].to_numpy(); ra['loi_tang'], ra['chon_lai'] = {}, {}
def npz(k, t):
    with np.load(io.BytesIO(Z[k].read('kq/' + t))) as z: return {a: z[a] for a in z.files}
U = sorted(set(l)); W = np.random.default_rng(1).integers(0, 10, size=(4000, 10))
for m in M4:
    z = npz(DOT[m], f'trong_{m}.npz'); X = {c: z[c][:, :, 0, 0].astype(float).mean(1) for c in ('cung_ngay', 'khac_vi_tri')}; v_ = np.array([[x[l == u].mean() for u in U] for x in X['khac_vi_tri']]); q = v_[:, W].mean(2).argmax(0); ra['chon_lai'][m] = dict(tu_40=f(100 * (q >= 6).mean()), pho_bien={P[i]: f(100 * n / 4000) for i, n in enumerate(np.bincount(q, minlength=9)) if n})
    if m == 'c': continue
    X['cach_14'] = npz(4, f'ngay_{m}.npz')['cach_14'].astype(float) / 5; e = {c: [np.array([(1 - x[i])[l == u].sum() for u in U]) for i in (3, 8)] for c, x in X.items()}; r = lambda c, w=slice(None): e[c][1][w].sum(-1) / e[c][0][w].sum(-1) - 1; d = r('cach_14', W) - r('khac_vi_tri', W); ra['loi_tang'][m] = {**{c: f(100 * r(c)) for c in e}, 'hieu14_vi_tri': f(100 * (r('cach_14') - r('khac_vi_tri'))), 'kt95': [f(100 * x) for x in np.percentile(d, [2.5, 97.5])], 'chon14': P[int(X['cach_14'].mean(1).argmax())]}
# độ chồng khít của khung lệch, có cắt về trong ảnh như notebook
def chong(r):
    z = np.clip(np.random.default_rng(int(hashlib.sha1(str(r['id']).encode()).hexdigest()[:15], 16)).normal(size=4), -2.5, 2.5) * .10; x, y, w, h = r['box']; w2, h2 = w * np.exp(z[2]), h * np.exp(z[3]); x2, y2 = x + w / 2 + z[0] * w - w2 / 2, y + h / 2 + z[1] * h - h2 / 2; a1, b1, a2, b2 = max(0, x2), max(0, y2), min(r['W'], x2 + w2), min(r['H'], y2 + h2); g = max(0, min(x + w, a2) - max(x, a1)) * max(0, min(y + h, b2) - max(y, b1)); return g / (w * h + (a2 - a1) * (b2 - b1) - g)
ra['iou'] = [f(z) for z in np.percentile([chong(r) for r in T[ND[NEW][1]][['id', 'box', 'W', 'H']].to_dict('records')], [10, 50, 90])]
d, k, _ = ND['moi']; ra['ngay_dem'] = {}
for t in ('moi', NEW):
    d, k, a = ND[t]; g = pd.to_datetime(d.date).dt.hour.to_numpy(); D = OK[a, 'c', 'p40'] - OK[a, 'c', 'p15']; ra['ngay_dem'][t] = {n: tom((100 * pd.Series(D[k & s]).groupby(d['loc'].to_numpy()[k & s]).mean()).to_numpy()) for n, s in (('ngày 6-18h', (g >= 6) & (g < 18)), ('đêm', (g < 6) | (g >= 18)))}
ra['nua_b60'] = tom(vt(NEW, 'b', (1, 'p60'), (-1, 'p15')))['nua']; (O / 'so_lieu_v8.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8')
r2 = lambda x: round(x, 3) if isinstance(x, float) else {k: r2(v) for k, v in x.items()} if isinstance(x, dict) else [r2(v) for v in x] if isinstance(x, list) else x
for k, v in ra.items(): print(k, r2(v))
