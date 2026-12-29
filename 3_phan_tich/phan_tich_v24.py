# Phép tính thêm: đệm theo cỡ con vật, học ở một độ rộng rồi kiểm ở độ rộng khác, cửa sổ vuông theo độ dẹt của khung.   python phan_tich_v24.py  ->  so_lieu_v24.json
import io, json, sys, zipfile, numpy as np, pandas as pd; from pathlib import Path; from scipy import stats
O = Path(__file__).resolve().parent; Z = {k: zipfile.ZipFile(O.parent / '2_du_lieu_ket_qua' / f'DG11_dot{k}.zip') for k in '23457'}; J = lambda k, t: json.loads(Z[k].read(f'kq/{t}.json')); A = lambda k, t: np.load(io.BytesIO(Z[k].read(f'kq/{t}'))); co_ = lambda k, t: f'kq/{t}' in Z[k].namelist()
P9 = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; M4 = 'bsrc'; D, S = J('2', 'ds'), J('5', 'ds_ser'); TE = [r for r in D if r['split'] != 'train']; i9 = np.array([r['split'] == 'trans_test' for r in TE]); L = {'cal': sorted({r['cat'] for r in D}), 'ser': sorted({r['cat'] for r in S if r['split'] == 'train'})}
R = dict(c53=J('2', 'ds_moi'), c9=[r for r in TE if r['split'] == 'trans_test'], ser=[r for r in S if r['split'] == 'kiem']); HOC = dict(cal=[r for r in D if r['split'] == 'train'], ser=[r for r in S if r['split'] == 'train']); IT = dict(c53=20, c9=1, ser=20); BO = dict(c53='cal', c9='cal', ser='ser')
Y = {t: np.array([L[BO[t]].index(r['cat']) for r in q]) for t, q in R.items()}; lo = {t: np.array([str(r['loc']) for r in q]) for t, q in R.items()}; canh = lambda q: np.array([(r['box'][2] * r['box'][3]) ** .5 * 1024 / max(r['W'], r['H']) for r in q])
def du(m, v, t):
    if t == 'ser': return A('5', f'e5_{m}_{v}.npy')
    k = '3' if m == 'c' else '2'
    if t == 'c53': return A(k, f'moi_{m}_{v}.npy')
    n = f'pred2_{m}_{v}.npy'; return (A(k, n) if co_(k, n) else A('4', f'cu/pred_{m}_{v}.npy'))[:, i9]
dg = lambda m, v, t: (du(m, v, t).astype(int) == Y[t]).mean(0)
def vt(t, d, k=None, it=None): k = np.ones(len(lo[t]), bool) if k is None else k; q = pd.Series(100 * np.asarray(d, float)[k]).groupby(lo[t][k]).agg(['mean', 'size']); return q.loc[q['size'] >= (IT[t] if it is None else it), 'mean']
def tom(x): n, tb, se = len(x), x.mean(), x.std(ddof=1) / len(x) ** .5; a, b = stats.t.ppf([.975, .95], n - 1); return dict(tb=float(tb), kt95=[float(tb - a * se), float(tb + a * se)], kt90=[float(tb - b * se), float(tb + b * se)], n=int(n))
ra = {}
# ---- 1. bốn nhóm cỡ như ở phần theo cỡ của bài (cạnh khung ở ảnh 1.024 px)
MOC = [0, 64, 128, 256, 1e9]; NH = lambda q: np.digitize(canh(q), MOC[1:-1]); CH = {}
for bo, kq in (('cal', None), ('ser', None)):
    lh = np.array([str(r['loc']) for r in HOC[bo]]); nh = NH(HOC[bo]); CH[bo] = {}
    for m in M4:
        z = A('5', f'ser_{m}.npz') if bo == 'ser' else A('3' if m == 'c' else '2', f'trong_{m}.npz'); X = z['trong'].mean(1) if bo == 'ser' else z['khac_vi_tri'][:, :, 0, 0].astype(float).mean(1); V = [str(v) for v in z['kieu']] if bo == 'ser' else P9; assert X.shape == (9, len(lh))
        def tot(k, it): g = pd.DataFrame(X.T[k], columns=V).groupby(lh[k]); w = g.mean()[g.size() >= it]; return w.mean().idxmax()
        CH[bo][m] = dict(chung=tot(np.ones(len(lh), bool), 20), nhom=[tot(nh == i, 10) for i in range(4)])
ra['theo_co'] = dict(chon=CH)
for t in R:
    nh = NH(R[t]); T, C, F = {}, {}, {}
    for m in M4: q = CH[BO[t]][m]; B = {v: dg(m, v, t) for v in {*q['nhom'], q['chung'], 'p15', 'p100'}}; T[m] = vt(t, np.choose(nh, [B[v] for v in q['nhom']])); C[m] = vt(t, B[q['chung']]); F[m] = vt(t, B['p15']); ra['theo_co'].setdefault(t, {})[m] = dict(hon_chung=tom(T[m] - C[m]), hon_15=tom(T[m] - F[m]))
    tb = lambda q: sum(q.values()) / 4; ra['theo_co'][t]['bon_mang'] = dict(hon_chung=tom(tb(T) - tb(C)), hon_15=tom(tb(T) - tb(F)), chung_hon_15=tom(tb(C) - tb(F)))
# ---- 2. học ở a, kiểm ở b
TV = P9 + ['m10']; ra['lech_do_rong'] = {}
for m in 'bsr': c = A('4', f'cheo_{m}.npz')['dung'][:, :, i9] / 10; f = lambda a, b: vt('c9', c[P9.index(a), TV.index(b)]); ra['lech_do_rong'][m] = {f'hoc {a}, kiểm {b}': tom(f(a, b) - f('p15', 'p15')) for a, b in [('p15', v) for v in P9 if v != 'p15'] + [('p100', 'p15'), ('p100', 'p100'), ('p40', 'p15')]}; ra['lech_do_rong'][m]['ở 100%: học 15% trừ học 100%'] = tom(f('p15', 'p100') - f('p100', 'p100'))
# ---- 3. cửa sổ vuông: khung dẹt (cạnh dài từ 1,5 lần cạnh ngắn) và khung gần vuông
ra['vuong'] = {}
for t, dau in (('c53', 'm'), ('ser', 'e')):
    w, h = np.array([r['box'][2:] for r in R[t]], float).T; tl = np.maximum(w, h) / np.minimum(w, h); ra['vuong'][t] = dict(ti_le_giua=float(np.median(tl)), phan_det=float(100 * (tl >= 1.5).mean()), dien_tich_cat=float(np.median(tl)))
    for m in M4: Q = {v: (A('7', f'{dau}7_{m}_{v}.npy').astype(int) == Y[t]).mean(0) for v in ('q15', 'q100')}; d = Q['q100'] - Q['q15'] - dg(m, 'p100', t) + dg(m, 'p15', t); a, b = vt(t, d, tl >= 1.5, 10), vt(t, d, tl < 1.5, 10); c = a.index.intersection(b.index); ra['vuong'][t][m] = dict(det=tom(a), gan_vuong=tom(b), hieu=tom(a[c] - b[c]))
(O / 'so_lieu_v24.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8'); sys.stdout.reconfigure(encoding='utf-8'); s = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['tb'], *q['kt95'])
print('1. đệm theo cỡ con vật; chọn trên vị trí học để riêng:', CH); [print('  ', t, {m: {k: s(q) for k, q in z.items()} for m, z in ra['theo_co'][t].items() if m == 'bon_mang'}, '| từng mạng, hơn một độ rộng chung:', {m: s(ra['theo_co'][t][m]['hon_chung']) for m in M4}) for t in R]
print('2. học và kiểm lệch độ rộng, 9 vị trí, so với học 15% kiểm 15%'); [print('  ', m, {k: s(q) for k, q in z.items()}) for m, z in ra['lech_do_rong'].items()]
print('3. cửa sổ vuông giảm thêm bao nhiêu so với cắt theo khung'); [print('  ', t, 'tỉ lệ cạnh ở giữa %.2f, khung dẹt %.0f%%' % (q['ti_le_giua'], q['phan_det']), {m: {k: s(v) for k, v in q[m].items()} for m in M4}) for t, q in ra['vuong'].items()]
