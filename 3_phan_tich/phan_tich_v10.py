# Đợt 5: Serengeti, khung MegaDetector, CLIP, nền của vị trí khác, ảnh 518 px, nguồn ảnh học của BioCLIP 2.   python phan_tich_v10.py  ->  so_lieu_v10.json
import io, itertools, json, sys, zipfile, collections, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; G = O.parent
Z = {k: zipfile.ZipFile(O.parent / '2_du_lieu_ket_qua' / f'DG11_dot{k}.zip') for k in (2, 3, 5)}
J = lambda k, t: json.loads(Z[k].read('kq/' + t)); A = lambda k, t: np.load(io.BytesIO(Z[k].read('kq/' + t)))
P9 = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; RONG = P9[4:]; W3 = ['p40', 'p60', 'p100']; M4 = 'bsrc'; ra = {}; E0 = 1e-9
RG = np.random.default_rng(10).choice(np.array([1, -1], np.int8), size=(200000, 53)).astype(np.float32)

def doi_dau(x):
    n = len(x)
    if n <= 12: return float((np.abs(np.array(list(itertools.product((1, -1), repeat=n))) @ x) >= abs(x.sum()) - 1e-9).mean())
    return float((np.sum(np.abs(RG[:, :n] @ x.astype(np.float32)) >= abs(x.sum()) - 1e-4) + 1) / 200001)
def tom(x, p=True):
    x = np.asarray(x, float); n = len(x); se = stats.sem(x); a, b = stats.t.ppf([.975, .95], n - 1)
    q = dict(tb=float(x.mean()), nua=float(a * se), kt95=[float(x.mean() - a * se), float(x.mean() + a * se)], kt90=[float(x.mean() - b * se), float(x.mean() + b * se)], giam=int((x < -E0).sum()), tang=int((x > E0).sum()), n=n)
    return dict(q, p=doi_dau(x)) if p else q
def holm(q, ks):
    c = 0
    for i, k in enumerate(sorted(ks, key=lambda k: q[k]['p'])): c = max(c, min(1, (len(ks) - i) * q[k]['p'])); q[k]['p_holm'] = c
def welch(a, b): r = stats.ttest_ind(a, b, equal_var=False); k = r.confidence_interval(.95); return dict(tb=float(a.mean() - b.mean()), kt95=[float(k.low), float(k.high)], p=float(r.pvalue))
def con_khac(X):   # số con khác có tâm khung nằm trong cửa sổ 100%
    H = collections.defaultdict(list); [H[r['img']].append(r) for r in X]; o = []
    for r in X: x, y, w, h = r['box']; o.append(sum(x - w < q['box'][0] + q['box'][2] / 2 < x + 2 * w and y - h < q['box'][1] + q['box'][3] / 2 < y + 2 * h for q in H[r['img']] if q['id'] != r['id']))
    return np.array(o)

# ---- khung dữ liệu: mỗi dòng một vùng cắt, mỗi cột một kiểu cắt (tỉ lệ đúng trên 10 seed)
DS = J(5, 'ds.json'); CL = sorted({r['cat'] for r in DS}); T = [r for r in DS if r['split'] != 'train']; Q = J(5, 'ds_moi.json'); R = J(5, 'ds_ser.json'); TR, S = [[r for r in R if r['split'] == s] for s in ('train', 'kiem')]; LS = np.array(sorted({r['cat'] for r in TR}))
def khung(X, lop, tep, kieu):
    y = np.array([r['cat'] for r in X]); b = np.array([r['box'] for r in X], float); D = dict(loc=[str(r['loc']) for r in X], cat=y, ban=con_khac(X), co=np.sqrt(b[:, 2] * b[:, 3]) * 1024 / np.array([max(r['W'], r['H']) for r in X]), gio=[int(r['date'][11:13]) for r in X])
    D |= {m + v: 100 * (np.array(lop)[tep(m, v)] == y).mean(0) for m, v in kieu}; F = pd.DataFrame(D); F['dem'] = (F.gio < 6) | (F.gio >= 19); return F
KT = ['k100', 'd100', 'k40', 'd40', 'k60', 'd60']; co = lambda k, t: ('kq/' + t) in Z[k].namelist()
def cu(k, dau): return lambda m, v: A(k(m), f'{dau}_{m}_{v}.npy')
def pred_cu(m, v):   # CIS/TRANS Test: chín mức ở đợt 1 (ba mạng đầu), đợt 3 (BioCLIP 2); điều kiện tách ở đợt 2/3
    if m == 'c': return A(3, f'pred2_c_{v}.npy')
    p = G / '2_du_lieu_ket_qua' / 'dot1' / 'kq' / f'pred_{m}_{v}.npy'; return np.load(p) if p.exists() else A(2, f'pred2_{m}_{v}.npy')
kq_moi = lambda m, v: A(3 if m == 'c' else 2, f'moi_{m}_{v}.npy')
C53 = khung(Q, CL, kq_moi, [(m, v) for m in M4 for v in P9 + ['k100', 'd100']]); CT = khung(T, CL, pred_cu, [(m, v) for m in M4 for v in P9 + ['k100', 'd100']]); CT['split'] = [r['split'] for r in T]; C9 = CT[CT.split == 'trans_test'].reset_index(drop=True)
SE = khung(S, LS, lambda m, v: A(5, f'e5_{m}_{v}.npy'), [(m, v) for m in M4 for v in P9 + ['k100', 'd100']]); bs = np.array([r['ban'] for r in S]); assert (SE.ban <= bs).all(); print('số con đi kèm: danh sách đếm trên mọi khung của ảnh; đếm trên vùng đã chọn thì thiếu ở', int((SE.ban < bs).sum()), 'vùng'); SE['ban'] = bs
def vt(F, a, b=None, it=20): g = F.groupby('loc'); x = g[a].mean() - (g[b].mean() if b else 0); return x[g.size() >= it]
TAP = {'c9': (C9, 1), 'c53': (C53, 20), 'ser': (SE, 20)}; loc = lambda F, it: F[F['loc'].map(F.groupby('loc').size()) >= it]
for m in M4:
    for F, _ in TAP.values(): F[m + 'W'] = F[[m + v for v in W3]].mean(axis=1) - F[m + 'p15']; F[m + 'M'] = F[m + 'p100'] - F[m + 'p15']; F['0'] = 0.

# ---- E và phần tương ứng ở Caltech
for t, (F, it) in TAP.items():
    ra[t] = {'n': int((F.groupby('loc').size() >= it).sum())}
    for m in M4:
        q = {v: tom(vt(F, m + v, m + 'p15', it)) for v in P9 if v != 'p15'}; holm(q, RONG)
        ra[t][m] = dict(acc={v: float(vt(F, m + v, None, it).mean()) for v in P9}, so_p15=q, W=tom(vt(F, m + 'W', None, it)), tach={n: tom(vt(F, m + a, m + b, it), 0) for n, a, b in (('chi_tiet', 'd100', 'p15'), ('co_nho', 'k100', 'd100'), ('nen', 'p100', 'k100'), ('tong', 'p100', 'p15'))}, gop={v: float((F[m + v] - F[m + 'p15']).mean()) for v in P9})
s = ra['ser']; g = {'H3': dict(s['c']['W']), 'H4': dict(s['c']['so_p15']['p0'])}; holm(g, ['H3', 'H4']); s['gia_thuyet'] = g; assert g['H3']['p_holm'] < .05 and g['H3']['tb'] > 0 and g['H4']['p_holm'] < .05 and g['H4']['tb'] < 0
X = loc(SE, 20); two = lambda q, F, c: tom(q(F), 0)
s['hon_mang'] = {m: tom(vt(SE.assign(z=SE.cW - SE[m + 'W']), 'z')) for m in 'bsr'}; s['hon_acc'] = {v: {m: tom(vt(SE, 'c' + v, m + v)) for m in 'bsr'} for v in ('p15', 'p100')}
# bầy đàn: trong từng vị trí có từ 10 vùng mỗi loại
n0, n1 = [X[k].groupby('loc').size() for k in (X.ban == 0, X.ban > 0)]; L2 = [l for l in X['loc'].unique() if min(n0.get(l, 0), n1.get(l, 0)) >= 10]; L2.sort(); s['bay_dan'] = {'n': len(L2)}
for m in M4:
    for c in 'MW': a, b = [X[k].groupby('loc')[m + c].mean()[L2] for k in (X.ban == 0, X.ban > 0)]; s['bay_dan'].setdefault(m, {})[c] = dict(mot_minh=tom(a, 0), co_con_khac=tom(b, 0), hieu=tom(a - b, 0))
s['co_con_khac'] = {t: float(100 * (F.ban > 0).mean()) for t, (F, _) in TAP.items()}; s['dem'] = {t: float(100 * F.dem.mean()) for t, (F, _) in TAP.items()}
# con vật một mình: Serengeti so với 53 vị trí Caltech, vị trí có từ 10 vùng loại đó
XC = loc(C53, 20); mm = lambda F: F[F.ban == 0]; hieu = lambda f, c='M': {m: welch(vt(f(X), m + c, None, 10), vt(f(XC), m + c, None, 10)) for m in M4}   # chỉ các vị trí của phân tích chính (44 và 53)
s['hon_caltech'] = {'moi_vung': {m: welch(vt(SE, m + 'M'), vt(C53, m + 'M')) for m in M4}, 'mot_minh': hieu(mm), 'ngay': hieu(lambda F: mm(F)[~mm(F).dem]), 'dem': hieu(lambda F: mm(F)[mm(F).dem])}
s['hon_caltech_nen'] = {m: welch(vt(SE, m + 'p100', m + 'k100'), vt(C53, m + 'p100', m + 'k100')) for m in M4}; s['hon_caltech_nho'] = {m: welch(vt(SE, m + 'k100', m + 'd100'), vt(C53, m + 'k100', m + 'd100')) for m in M4}
s['hon_caltech_nen_mm'] = {m: welch(vt(mm(X), m + 'p100', m + 'k100', 10), vt(mm(XC), m + 'p100', m + 'k100', 10)) for m in M4}
s['theo_co'] = {t: {f'{a}-{b}': {m: tom(vt(k, m + 'M', None, 10), 0) for m in M4} | {'vung': len(k)} for a, b in ((0, 64), (64, 128), (128, 256), (256, 2000)) for k in [mm(F)[(mm(F).co >= a) & (mm(F).co < b)]]} for t, F in (('ser', X), ('c53', XC))}
s['co_giua'] = {t: float(F.co.median()) for t, (F, _) in TAP.items()}
# số vị trí học và chọn độ rộng bằng vị trí để riêng
ytr = np.array([r['cat'] for r in TR]); ltr = np.array([str(r['loc']) for r in TR]); y = np.array([r['cat'] for r in S]); s['so_vi_tri_hoc'], s['chon'], s['trong'] = {}, {}, {}
for m in M4:
    z = A(5, f'ser_{m}.npz'); V = [str(v) for v in z['kieu']]; D = {o: 100 * (LS[z[o]] == y).mean(2) for o in ('nhom', 'luot')}; H = {'p100': [], 'W': []}
    for g4 in range(4):
        gi = [set(pd.Series(ytr[np.array([r[o] for r in TR]) == g4]).value_counts().loc[lambda n: n >= 10].index) for o in ('nhom', 'luot')]; k = np.isin(y, list(gi[0] & gi[1])) & SE['loc'].isin(X['loc'].unique()).to_numpy()
        for t in H: H[t].append(pd.concat([pd.Series(((D[o][g4][V.index('p100')] if t == 'p100' else np.mean([D[o][g4][V.index(v)] for v in W3], 0)) - D[o][g4][V.index('p15')])[k]).groupby(SE['loc'].to_numpy()[k]).mean() for o in ('nhom', 'luot')], axis=1, keys=['it', 'nhieu']))
    s['so_vi_tri_hoc'][m] = {t: {n: tom(pd.concat([f_(h) for h in H[t]], axis=1).dropna().mean(axis=1), 0) for n, f_ in (('it', lambda h: h['it']), ('nhieu', lambda h: h['nhieu']), ('hieu', lambda h: h['it'] - h['nhieu']))} for t in H}
    o = pd.DataFrame(100 * z['trong'].mean(1).T, columns=V); nl = pd.Series(ltr).value_counts(); w = o.groupby(ltr).mean()[nl.sort_index().ge(20).to_numpy()].mean(); s['trong'][m] = {v: float(w[v]) for v in V}; s['chon'][m] = w.idxmax()
ch = s['chon']; s['chon_hon'] = {n: tom(np.mean([vt(SE, m + ch[m], m + 'p15') for m in ms], 0)) for n, ms in (('bon', M4), ('ba', 'bsr'))}; s['chon_acc'] = float(np.mean([vt(SE, m + ch[m]).mean() for m in M4])); s['co_dinh_acc'] = float(np.mean([vt(SE, m + 'p15').mean() for m in M4])); s['co_dinh_moi'] = {v: float(np.mean([vt(SE, m + v).mean() for m in M4])) for v in P9}
# Bảng 1: Serengeti, ViT-B ở 15%, gộp mọi vùng
P = LS[A(5, 'e5_b_p15.npy')]; a = 100 * (P == y).mean(1); lp = [c for c in LS if (y == c).sum() >= 20]
def f1(P, y, lp): return float(np.mean([np.mean([2 * ((p == c) & (y == c)).sum() / ((p == c).sum() + (y == c).sum()) for c in lp]) for p in P]))
kb = SE['loc'].isin(X['loc'].unique()).to_numpy(); s['bang1'] = {n: dict(vi_tri=len({r['loc'] for r in x}), vung=len(x), anh=len({r['img'] for r in x}), chuoi=len({r['seq'] for r in x}), loai=len({r['cat'] for r in x})) for n, x in (('hoc', TR), ('kiem', S), ('kiem44', [r for r, k in zip(S, kb) if k]))}
lk = [c for c in LS if (y[kb] == c).sum() >= 20]; a = 100 * (P[:, kb] == y[kb]).mean(1); s['bang1']['kiem44'] |= dict(acc=float(a.mean()), sd=float(a.std(ddof=1)), f1=f1(P[:, kb], y[kb], lk), so_lop=len(lk))
s['f1'] = {}
for m in M4: f_ = {v: 100 * f1(LS[A(5, f'e5_{m}_{v}.npy')][:, kb], y[kb], lk) for v in ('p0', 'p15', 'p100')}; s['f1'][m] = {v: f_[v] - f_['p15'] for v in f_} | {'acc15': f_['p15']}
# ---- F: khung MegaDetector
s = ra['may'] = {}
for t, may, dau, F0, X0, it in (('c53', J(5, 'ds_moim.json'), 'v5', C53, Q, 20), ('c9', [r for r in J(5, 'ds_gonm.json') if r['split'] == 'trans_test'], 'u5', C9, [r for r in T if r['split'] == 'trans_test'], 1)):
    kieu = [(m, v) for m in M4 for v in P9 if co(5, f'{dau}_{m}_{v}.npy')]; F = khung(may, CL, lambda m, v: A(5, f'{dau}_{m}_{v}.npy'), kieu); vi = {str(r['id']): i for i, r in enumerate(X0)}; T0 = F0.iloc[[vi[str(r['id'])] for r in may]].reset_index(drop=True); s[t] = {'khop': [len(may), len(X0)], 'n': int((F.groupby('loc').size() >= it).sum()), 'chong': float(np.median([r['chong'] for r in may]))}
    for m in M4:
        for D in (F, T0): D[m + 'W'] = D[[m + v for v in W3 if m + v in D and (m, v) in kieu]].mean(axis=1) - D[m + 'p15']
        s[t][m] = {v: dict(may=tom(vt(F, m + v, m + 'p15', it)), tay=tom(vt(T0, m + v, m + 'p15', it), 0), hieu=tom(vt(F, m + v, m + 'p15', it) - vt(T0, m + v, m + 'p15', it), 0)) for v in P9 if (m, v) in kieu and v != 'p15'} | ({'W': dict(may=tom(vt(F, m + 'W', None, it)), tay=tom(vt(T0, m + 'W', None, it), 0))} if m == 'c' else {})
s['hoc'] = [len([r for r in J(5, 'ds_gonm.json') if r['split'] == 'train']), sum(r['split'] == 'train' for r in DS)]
# ---- A, B, C
yq = np.array([r['cat'] for r in Q]); yt = np.array([r['cat'] for r in T]); ts = (CT.split == 'trans_test').to_numpy(); lay = lambda dau, m, v, y_: 100 * (np.array(CL)[A(5, f'{dau}_{m}_{v}.npy')] == y_).mean(0); names = [n for n in Z[5].namelist()]
def cot(m, v):   # (53 vị trí, 9 vị trí); tệp p5_ chỉ gồm TRANS Test hay cả các tập của CCT-20 thì tự nhận theo độ dài
    a = A(5, f'm5_{m}_{v}.npy'); b = A(5, f'p5_{m}_{v}.npy'); yb = yt if b.shape[1] == len(yt) else yt[ts]; B = 100 * (np.array(CL)[b] == yb).mean(0); return 100 * (np.array(CL)[a] == yq).mean(0), B[ts] if len(B) == len(yt) else B
for m, vs in [('l', P9 + ['k100', 'd100', 'n100', 's100', 't100']), ('x', ['p15', 'p100']), ('y', ['p15', 'p100'])] + [(m, ['n100', 's100', 't100']) for m in M4]:
    for v in vs: C53[m + v], C9[m + v] = cot(m, v)
hai = lambda a, b: {'c53': tom(vt(C53, a, b)), 'c9': tom(vt(C9, a, b, 1))}
for F in (C53, C9): F['lW'] = F[['l' + v for v in W3]].mean(axis=1) - F.lp15; F['clW'] = F.cW - F.lW
ra['clip'] = {'W': hai('lW', None), 'bio_hon': hai('clW', None), 'nen': hai('lp100', 'lk100'), 'nho': hai('lk100', 'ld100'), 'so_p15': {v: hai('l' + v, 'lp15') for v in P9 if v != 'p15'}}
ra['nen_la'] = {m: {'la-xam': hai(m + 'n100', m + 'k100'), 'dung-la': hai(m + 't100', m + 'n100'), 'that-xam': hai(m + 'p100', m + 'k100'), 'cung_cam-xam': hai(m + 's100', m + 'k100')} for m in M4 + 'l'}
ra['518'] = {}
for a, b, n in (('x', 'b', 'ViT-B'), ('y', 's', 'ViT-S')):
    for F in (C53, C9): F[a + 'do'] = (F[a + 'p100'] - F[a + 'p15']) - (F[b + 'p100'] - F[b + 'p15'])
    ra['518'][b] = {'100': hai(a + 'p100', a + 'p15'), 'do_duoc': hai(a + 'do', None)}
D5 = J(5, 'nguon.json'); ra['nguon'] = {k: D5[k] for k in ('so_dong', 'trung_ten', 'serengeti', 'khong_ghi_publisher')} | {'bay_anh': sum(D5['bay_anh'].values())}
(O / 'so_lieu_v10.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8')

# ---- in, và so với tệp thống kê của notebook
q_ = lambda q: f"{q['tb']:+.2f} [{q['kt95'][0]:+.2f}; {q['kt95'][1]:+.2f}]"; s = ra['ser']; N = {'b': 'ViT-B', 's': 'ViT-S', 'r': 'ResNet-50', 'c': 'BioCLIP 2'}
for t in TAP:
    print(f'\n== {t}, {ra[t]["n"]} vị trí')
    for m in M4: z = ra[t][m]; print(' ', N[m], f"15%: {z['acc']['p15']:.2f}% | W {q_(z['W'])} dương {z['W']['tang']}"); [print('     ', v, q_(q), 'giảm', q['giam'], 'tăng', q['tang'], 'cận 90 %+.2f' % q['kt90'][0], 'p %.4f' % q['p'], 'Holm %.4f' % q['p_holm'] if 'p_holm' in q else '', '| gộp %+.2f' % z['gop'][v]) for v, q in z['so_p15'].items()]; print('      tách', {k: q_(q) for k, q in z['tach'].items()})
print('\nH3, H4', {k: (q_(v), v['p_holm'], v['tang'], v['giam']) for k, v in s['gia_thuyet'].items()}); print('BioCLIP 2 hơn mạng khác, W', {m: q_(q) for m, q in s['hon_mang'].items()}); print('BioCLIP 2 hơn mạng khác, độ chính xác', {v: {m: q_(q) for m, q in z.items()} for v, z in s['hon_acc'].items()})
print('bầy đàn', s['bay_dan']['n'], {m: {k: q_(q) for k, q in s['bay_dan'][m]['M'].items()} for m in M4}); print('có con khác %', s['co_con_khac'], 'đêm %', s['dem'], 'cỡ giữa', s['co_giua'])
for k in ('moi_vung', 'mot_minh', 'ngay', 'dem'): print('Serengeti − Caltech 53,', k, {m: q_(q) for m, q in s['hon_caltech'][k].items()})
print('nền thật, Serengeti − Caltech', {m: q_(q) for m, q in s['hon_caltech_nen'].items()}, '| một mình', {m: q_(q) for m, q in s['hon_caltech_nen_mm'].items()}); print('nhỏ đi, Serengeti − Caltech', {m: q_(q) for m, q in s['hon_caltech_nho'].items()})
for t in s['theo_co']: [print('cỡ', t, k, z['vung'], {m: q_(z[m]) + f" ({z[m]['n']})" for m in M4}) for k, z in s['theo_co'][t].items()]
print('số vị trí học', {m: {t: {k: q_(q) for k, q in z.items()} for t, z in w.items()} for m, w in s['so_vi_tri_hoc'].items()}); print('chọn', s['chon'], {k: q_(q) for k, q in s['chon_hon'].items()}, s['chon_acc'], s['co_dinh_acc']); print('mức cố định', s['co_dinh_moi']); print('bảng 1', s['bang1']); print('F1', s['f1'])
for t in ('c53', 'c9'): print('khung máy', t, ra['may'][t]['khop'], ra['may'][t]['n'], 'chồng %.2f' % ra['may'][t]['chong']); [print('  ', N[m], {v: q_(q['may']) + ' | tay ' + q_(q['tay']) + ' | cận 90 %+.2f' % q['may']['kt90'][0] for v, q in ra['may'][t][m].items()}) for m in M4]
print('A', {k: {t: q_(q) for t, q in v.items()} for k, v in ra['clip'].items() if k != 'so_p15'}); print('B', {m: {k: {t: q_(q) for t, q in v.items()} for k, v in w.items()} for m, w in ra['nen_la'].items()}); print('C', {m: {k: {t: q_(q) for t, q in v.items()} for k, v in w.items()} for m, w in ra['518'].items()}); print('D', ra['nguon'])
K, K2 = J(5, 'tk5_ef.json'), J(5, 'tk5.json'); n = lech = 0
def so(a, b, ten, e=1e-6):
    global n, lech; n += 1
    if abs(a - b) > e: lech += 1; print('LỆCH', ten, a, b)
for m in M4:
    for v in s[m]['so_p15']: z, w = s[m]['so_p15'][v], K['E'][m]['so_p15'][v]; so(z['tb'], w['tb'], (m, v)); so(z['kt95'][0], w['kt95'][0], (m, v)); so(z['p'], w['p'], (m, v, 'p'), .006); so(z['giam'], w['giam'][0], ('đếm', m, v), 0)
    for a, b in (('chi_tiet', 'chi_tiet'), ('co_nho', 'nho_giua_xam'), ('nen', 'nen_that')): so(s[m]['tach'][a]['tb'], K['E'][m]['tach'][b]['tb'], (m, a))
    so(s['bay_dan'][m]['M']['hieu']['tb'], K['E'][m]['bay_dan']['p100']['hieu']['tb'], (m, 'bầy')); so(s['so_vi_tri_hoc'][m]['p100']['hieu']['tb'], K['E'][m]['so_vi_tri_hoc']['p100']['hieu']['tb'], (m, 'số vị trí')); assert s['chon'][m] == K['E'][m]['chon']['chon']; [so(s['trong'][m][v], K['E'][m]['chon']['theo_vi_tri'][v], (m, v, 'chọn')) for v in P9]
    for t, u in (('c53', 'moi'), ('c9', 'trans_test')):
        for v in K['F'][m]['so_p15']: [so(ra['may'][t][m][v][x]['tb'], K['F'][m]['so_p15'][v][u][x]['tb'], (t, m, v, x)) for x in ('may', 'tay', 'hieu')]
print('so với tk5_ef.json:', n, 'số, lệch', lech)
