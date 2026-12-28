# Đợt 6: học lại toàn mạng, LoRA, ViT-L, CLIP ở Serengeti; gộp nhiều độ rộng.   python phan_tich_v12.py  ->  so_lieu_v12.json
import collections, io, itertools, json, sys, zipfile, numpy as np, pandas as pd
from functools import lru_cache
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; G = O.parent; Z = {k: zipfile.ZipFile(O.parent / '2_du_lieu_ket_qua' / f'DG11_dot{k}.zip') for k in (2, 3, 5, 6)}; ten = {k: set(z.namelist()) for k, z in Z.items()}
J = lambda k, t: json.loads(Z[k].read('kq/' + t)); A = lambda k, t: np.load(io.BytesIO(Z[k].read('kq/' + t))); P9 = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; P5 = ['p0', 'p15', 'p40', 'p60', 'p100']; P4 = ['p0', 'p15', 'p40', 'p100']; W3 = ['p40', 'p60', 'p100']
RG = np.random.default_rng(12).choice(np.array([1, -1], np.int8), size=(200000, 53)).astype(np.float32)
def doi_dau(x):
    n = len(x)
    if n <= 12: return float((np.abs(np.array(list(itertools.product((1, -1), repeat=n))) @ x) >= abs(x.sum()) - 1e-9).mean())
    return float((np.sum(np.abs(RG[:, :n] @ x.astype(np.float32)) >= abs(x.sum()) - 1e-4) + 1) / 200001)
def tom(x, p=False):
    x = np.asarray(x, float); n = len(x); se = stats.sem(x); a, b = stats.t.ppf([.975, .95], n - 1)
    q = dict(tb=float(x.mean()), kt95=[float(x.mean() - a * se), float(x.mean() + a * se)], kt90=[float(x.mean() - b * se), float(x.mean() + b * se)], giam=int((x < -1e-9).sum()), tang=int((x > 1e-9).sum()), n=n); return dict(q, p=doi_dau(x)) if p else q
def welch(a, b): k = stats.ttest_ind(a, b, equal_var=False).confidence_interval(.95); return dict(tb=float(a.mean() - b.mean()), kt95=[float(k.low), float(k.high)])
# ---- danh sách vùng
DS = J(5, 'ds.json'); CL = np.array(sorted({r['cat'] for r in DS})); TE = [r for r in DS if r['split'] != 'train']; Q = J(5, 'ds_moi.json'); RS = J(5, 'ds_ser.json'); LS = np.array(sorted({r['cat'] for r in RS if r['split'] == 'train'})); SK = [r for r in RS if r['split'] == 'kiem']
i9, ic = [np.array([r['split'] == s for r in TE]) for s in ('trans_test', 'cis_test')]; X = dict(c53=Q, c9=[r for r in TE if r['split'] == 'trans_test'], cis=[r for r in TE if r['split'] == 'cis_test'], ser=SK); it = dict(c53=20, c9=1, cis=1, ser=20); KEY = dict(c53='moi', c9='gtt', cis='cis', ser='ser')
assert [r['id'] for r in Q] == [r['id'] for r in J(6, 'ds_moi.json')] and [r['id'] for r in SK] == [r['id'] for r in J(6, 'ds_ser.json') if r['split'] == 'kiem'] and [r['id'] for r in X['c9']] == [r['id'] for r in J(6, 'ds_gtt.json')] and [r['id'] for r in X['cis']] == [r['id'] for r in J(6, 'ds_cis.json')]
F = {}
for t, x in X.items():
    lop = LS if t == 'ser' else CL; b = np.array([r['box'] for r in x], float); WH = np.array([[r['W'], r['H']] for r in x], float); H = collections.defaultdict(list); [H[r['img']].append(r) for r in x]; con = [sum(r['box'][0] - r['box'][2] < q['box'][0] + q['box'][2] / 2 < r['box'][0] + 2 * r['box'][2] and r['box'][1] - r['box'][3] < q['box'][1] + q['box'][3] / 2 < r['box'][1] + 2 * r['box'][3] for q in H[r['img']] if q['id'] != r['id']) for r in x]
    F[t] = pd.DataFrame(dict(loc=[str(r['loc']) for r in x], seq=[r['seq'] for r in x], y=np.searchsorted(lop, [r['cat'] for r in x]), ban=[r['ban'] for r in x] if t == 'ser' else con, tron=(b[:, 0] >= b[:, 2]) & (b[:, 0] + 2 * b[:, 2] <= WH[:, 0]) & (b[:, 1] >= b[:, 3]) & (b[:, 1] + 2 * b[:, 3] <= WH[:, 1])))
    F[t]['giu'] = F[t]['loc'].map(F[t].groupby('loc').size()) >= it[t]
to = {tuple(z) for z in json.loads((O / 'co_anh_serengeti.json').read_text(encoding='utf-8'))['dot_anh_to']}; dot = lambda r: (r['loc'], *np.array(r['img'].split('/'))[[0, 2]]); F['ser']['to'] = [dot(r) in to for r in SK]
def vt(t, a, mask=None, k=None):   # trung bình từng vị trí của các vị trí chính; mask lọc vùng, k là số vùng ít nhất sau khi lọc
    f = F[t]; m = f.giu.to_numpy() if mask is None else f.giu.to_numpy() & np.asarray(mask); s = pd.Series(np.asarray(a, float)[m] * 100).groupby(f['loc'].to_numpy()[m]); return s.mean()[s.size() >= (k or 1)]
# ---- nhãn đoán (seed × vùng), đánh số theo lớp của từng bộ
@lru_cache(None)
def nh(m, v, t):
    if m in 'SRC': n = [f'ft_{m.lower()}_{"ser" if t == "ser" else "cal"}_{v}_{s}.npz' for s in range(3)]; return np.array([A(6, x)[f'nhan_{KEY[t]}'] for x in n if 'kq/' + x in ten[6]])
    if m in 'xyvl' and f'kq/e6_{m}_{v}.npy' in ten[6] and t == 'ser': return A(6, f'e6_{m}_{v}.npy')
    if m == 'v': return A(6, f'{"m6" if t == "c53" else "p6"}_v_{v}.npy')
    if m in 'xyl': a = A(5, f'{"m5" if t == "c53" else "p5"}_{m}_{v}.npy'); return a if a.shape[1] == len(X[t]) else a[:, i9]
    if t == 'ser': return A(5, f'e5_{m}_{v}.npy')
    k = 3 if m == 'c' else 2
    if t == 'c53': return A(k, f'moi_{m}_{v}.npy')
    p = G / '2_du_lieu_ket_qua' / 'dot1' / 'kq' / f'pred_{m}_{v}.npy'; a = np.load(p) if m != 'c' and p.exists() else A(k, f'pred2_{m}_{v}.npy'); return a[:, i9 if t == 'c9' else ic]
xs = lambda m, v, s, t: A(6, f'ft_{m.lower()}_{"ser" if t == "ser" else "cal"}_{v}_{s}.npz')[KEY[t]].astype(np.float32)
def dung(m, v, t, seed=None): a = nh(m, v, t) == F[t].y.to_numpy(); return a[:seed].mean(0)
def ch(m, v, t, u='p15'): n = min(len(nh(m, v, t)), len(nh(m, u, t))); return dung(m, v, t, n) - dung(m, u, t, n)   # cùng số seed ở hai mức
def phieu(M):   # M[0] là mức 15%; cứ hòa ở số phiếu cao nhất thì theo M[0]
    n = M[0].size; D = np.zeros((n, 32), np.int8); a = np.arange(n); [np.add.at(D, (a, x), 1) for x in M]; hoa = (D == D.max(1, keepdims=True)).sum(1) > 1; return np.where(hoa, M[0], D.argmax(1))
muc = lambda m, t: P9 if m in 'bsrc' or (m == 'l' and t != 'ser') else P5; sau = lambda V: ['p15'] + [v for v in V if v != 'p15']
@lru_cache(None)
def bau(m, t, kieu, v0='p15'):   # tỉ lệ đúng trên 10 seed của: 'rong' các độ rộng cùng seed; 'seed' cùng số seed khác nhau ở một độ rộng v0
    y = F[t].y.to_numpy(); V = sau(muc(m, t)); return np.mean([phieu([nh(m, v, t)[s] for v in V] if kieu == 'rong' else [nh(m, v0, t)[(s + j) % 10] for j in range(len(V))]) == y for s in range(10)], 0)
@lru_cache(None)
def gop(m, t): y = F[t].y.to_numpy(); return np.mean([sum(xs(m, v, s, t) for v in P4).argmax(1) == y for s in range(3)], 0)
@lru_cache(None)
def gop4(m, t): return (sum(xs(m, 'p15', s, t) for s in range(4)).argmax(1) == F[t].y.to_numpy()).astype(float)
ra = {'n': {t: int(F[t][F[t].giu]['loc'].nunique()) for t in X}}; assert ra['n'] == dict(c53=53, c9=9, cis=10, ser=44)
# ---- Bảng 2: mọi mạng
B = ra['bang2'] = {}
for m in 'sbvrlcSRC':
    B[m] = {}
    for t in ('c53', 'c9', 'ser'):
        n_ = min(len(nh(m, 'p100', t)), len(nh(m, 'p15', t))); q = B[m][t] = dict(acc=float(vt(t, dung(m, 'p15', t, n_)).mean()), m100=tom(vt(t, ch(m, 'p100', t))), seed=n_)
        if m in 'SR': g, g0, q['muc'] = gop(m, t), gop4(m, t), 4
        elif m != 'C': g, g0, q['muc'] = bau(m, t, 'rong'), bau(m, t, 'seed'), len(muc(m, t))
        else: continue
        q |= dict(gop=tom(vt(t, g) - vt(t, dung(m, 'p15', t))), hon_seed=tom(vt(t, g) - vt(t, g0)), seed_gop=tom(vt(t, g0) - vt(t, dung(m, 'p15', t))))
# ---- G: H5, H6 và phần chỉ báo
ra['G'] = {m: {t: {v: tom(vt(t, ch(m, v, t)), 1) for v in ('p0', 'p40', 'p100')} | {'so_dong_bang': {v: tom(vt(t, ch(m, v, t)) - vt(t, ch(m.lower(), v, t))) for v in ('p0', 'p40', 'p100')}, 'acc': float(vt(t, dung(m, 'p15', t)).mean()), 'acc_cu': float(vt(t, dung(m.lower(), 'p15', t)).mean())} for t in X} for m in 'SR'}
tp = {'H5': [vt('c53', ch(m, 'p100', 'c53')) for m in 'SR'], 'H6': [vt(t, gop(m, t)) - vt(t, dung(m, 'p15', t)) for m in 'SR' for t in ('c53', 'ser')]}; ph = {}
for h, dau in (('H5', -1), ('H6', 1)): ph[h] = 1. if any(dau * x.mean() <= 0 for x in tp[h]) else max(doi_dau(x.to_numpy()) for x in tp[h])
a, b = sorted(ph, key=ph.get); hm = {a: min(1, 2 * ph[a])}; hm[b] = max(hm[a], ph[b]); ra['gia_thuyet'] = {h: dict(p=ph[h], p_holm=hm[h], dat=hm[h] < .05) for h in ph}
ra['mot_minh_hoc_lai'] = {m: welch(*[vt(t, ch(m, 'p100', t), F[t].ban == 0, 10) for t in ('ser', 'c53')]) for m in 'SR'}; ra['hon_caltech_hoc_lai'] = {m: welch(*[vt(t, ch(m, 'p100', t)) for t in ('ser', 'c53')]) for m in 'SRC'}
ra['lora'] = {t: tom(vt(t, ch('C', 'p100', t)) - vt(t, ch('c', 'p100', t))) for t in ('c53', 'c9', 'ser')}; ra['lora_seed'] = [float((vt('ser', (nh('C', 'p100', 'ser')[s] == F['ser'].y.to_numpy()) * 1. - (nh('C', 'p15', 'ser')[s] == F['ser'].y.to_numpy()))).mean()) for s in range(2)]
# ---- H: ảnh 518 px; con vật cùng số điểm ảnh ở (15%, 224) và (100%, 518)
ra['518'] = {b_: {t: dict(m100=tom(vt(t, ch(a_, 'p100', t))), cung_co=tom(vt(t, dung(a_, 'p100', t)) - vt(t, dung(b_, 'p15', t)))) for t in ('c53', 'c9', 'ser')} for a_, b_ in (('x', 'b'), ('y', 's'))}
# ---- I, K: W và so với BioCLIP 2
Wm = lambda m, t: np.mean([ch(m, v, t) for v in W3], 0); ra['W'] = {m: {t: tom(vt(t, Wm(m, t))) for t in ('c53', 'c9', 'ser')} for m in 'bsrvlc'}; ra['bio_hon'] = {m: {t: tom(vt(t, Wm('c', t)) - vt(t, Wm(m, t))) for t in ('c53', 'c9', 'ser')} for m in 'vl'}
ra['vitl'] = {t: {v: tom(vt(t, ch('v', v, t))) for v in ('p0', 'p40', 'p60', 'p100')} for t in ('c53', 'c9', 'ser')}; ra['acc'] = {m: {t: {v: float(vt(t, dung(m, v, t)).mean()) for v in P5} for t in ('c53', 'ser')} for m in 'bsvrlc'}
# ---- Bảng 4: các cách chọn độ rộng, trung bình bốn mạng của bài
V8, V10, V7 = [json.loads((O / f'so_lieu_{t}.json').read_text(encoding='utf-8')) for t in ('v8', 'v10', 'v7')]; CH = {k: V7['quy_tac'][k]['chon'] for k in ('bo_vi_tri', 'cis_val', 'trans_val')}; M4 = 'bsrc'; tb4 = lambda f: np.mean([f(m) for m in M4], 0); q4 = ra['bang4'] = {}
for t in ('c53', 'c9', 'ser'):
    de = V10['ser']['chon'] if t == 'ser' else CH['bo_vi_tri']; C15, CD, CP = [tb4(f) for f in (lambda m: vt(t, dung(m, 'p15', t)), lambda m: vt(t, dung(m, de[m], t)), lambda m: vt(t, bau(m, t, 'rong')))]; q4[t] = dict(chon=de, co_dinh=float(C15.mean()), de_rieng=float(CD.mean()), phieu=float(CP.mean()), de_hon_15=tom(CD - C15), phieu_hon_15=tom(CP - C15), phieu_hon_de=tom(CP - CD), phieu_hon_seed=tom(CP - tb4(lambda m: vt(t, bau(m, t, 'seed')))), phieu_hon_seed_chon=tom(CP - tb4(lambda m: vt(t, bau(m, t, 'seed', de[m])))))
    if t != 'ser': q4[t] |= {k: float(tb4(lambda m: vt(t, dung(m, CH[k][m], t))).mean()) for k in ('trans_val', 'cis_val')} | {'de_hon_' + k: tom(CD - tb4(lambda m: vt(t, dung(m, CH[k][m], t)))) for k in ('trans_val', 'cis_val')}
# ---- các phép kiểm độ bền
f, s = F['c53'], F['ser']; nS = lambda t: F[t].groupby('loc').seq.transform('nunique') >= 20; bo8 = ~s['loc'].isin(set(s[s.to]['loc']))
ra['ben'] = {'tron': {t: {m: tom(vt(t, ch(m, 'p100', t), F[t].tron, 10)) for m in M4} for t in ('c53', 'ser')}, 'chuoi20': {t: {m: tom(vt(t, ch(m, 'p100', t), nS(t))) for m in M4} for t in ('c53', 'ser')}, 'bo_anh_to': {m: tom(vt('ser', ch(m, 'p100', 'ser'), bo8)) for m in M4} | {'W_c': tom(vt('ser', Wm('c', 'ser'), bo8))}, 'nen_mot_minh': {m: tom(vt('ser', dung(m, 'p100', 'ser') - (A(5, f'e5_{m}_k100.npy') == s.y.to_numpy()).mean(0), s.ban == 0, 10)) for m in M4}}
ra['anh_to'] = dict(vung=sum(dot(r) in to for r in RS), tong=len(RS), vi_tri_kiem=int(s[s.to]['loc'].nunique()), chinh=int(s[s.to & s.giu]['loc'].nunique()))
D = {(m, v): A(3 if m == 'c' else 2, f'dolr_{m}_{v}.npy').astype(float)[..., len(TE):] / 10 for m in M4 for v in ['p15'] + W3}; ra['toc_do'] = {m: {n: [float(min(z)), float(max(z))] for n, z in (('m100', [vt('c53', D[m, 'p100'][e, l] - D[m, 'p15'][e, l]).mean() for e in range(2) for l in range(4)]), ('W', [vt('c53', np.mean([D[m, v][e, l] for v in W3], 0) - D[m, 'p15'][e, l]).mean() for e in range(2) for l in range(4)]))} for m in M4}
def f1(m, v, t):
    k = F[t].giu.to_numpy(); y = F[t].y.to_numpy()[k]; lp = [c for c in np.unique(y) if (y == c).sum() >= 20]; P = nh(m, v, t)[:, k]; return np.array([np.mean([2 * ((p == c) & (y == c)).sum() / ((p == c).sum() + (y == c).sum()) for p in P]) for c in lp]) * 100
ra['f1'] = {t: {m: dict(tb=float((f1(m, 'p100', t) - f1(m, 'p15', t)).mean()), kem=int(((f1(m, 'p100', t) - f1(m, 'p15', t)) < 0).sum()), lop=len(f1(m, 'p15', t))) for m in M4} for t in ('c53', 'ser')}
ra['lr'] = {f'{m}_{b_}': {float(z['lr']): float(z['diem']) for l in ten[6] if l.startswith(f'kq/lr_{m}_{b_}_') for z in [J(6, l[3:])]} for m in 'sr' for b_ in ('cal', 'ser')}; ra['dau'] = {l[7:-5]: J(6, l[3:]) for l in sorted(ten[6]) if l.startswith('kq/dau_')}; ra['dau_lech'] = max(abs(z['dot_6'] - z['dot_truoc']) for z in ra['dau'].values())
for h, z in J(6, 'tk6.json')['gia_thuyet'].items(): ra['gia_thuyet'][h] |= dict(p_tinh_lai=hm[h], p=z['p'], p_holm=z['p_holm'])   # bài báo p của notebook (lượt đổi dấu đã chạy lúc mở kết quả); p tính lại chỉ để kiểm
(O / 'so_lieu_v12.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8')
# ---- in
q_ = lambda q: f"{q['tb']:+.2f} [{q['kt95'][0]:+.2f}; {q['kt95'][1]:+.2f}]"
def di(z, d=0, n=''):
    if isinstance(z, dict) and 'kt95' in z: print(' ' * d + n, q_(z), f"giảm {z['giam']} tăng {z['tang']} / {z['n']}" if 'n' in z else '', 'p %.4f' % z['p'] if 'p' in z else '')
    elif isinstance(z, dict): print(' ' * d + n); [di(w, d + 2, str(k)) for k, w in z.items()]
    else: print(' ' * d + n, z)
for k, z in ra.items(): di(z, 0, k) if k != 'dau' else None
# ---- so với tệp thống kê của notebook
K = J(6, 'tk6.json'); sai = []; dem = 0; to_ = 0.   # notebook lấy nhãn sau khi làm tròn xác suất về float16, ở đây lấy nhãn lưu trước khi làm tròn, nên lệch vài phần trăm điểm
def so(n, a, b, e=.03): global dem, to_; dem += 1; to_ = max(to_, abs(a - b)); abs(a - b) > e and sai.append((n, a, b))
for m in 'SR':
    for t in X:
        k = K['G_' + m.lower()][KEY[t]]
        for v in ('p0', 'p40', 'p100'): [so((m, t, v), ra['G'][m][t][v]['kt95'][i], k['so_p15'][v]['kt95'][i]) for i in (0, 1)]; so((m, t, v, 'đb'), ra['G'][m][t]['so_dong_bang'][v]['tb'], k['so_dong_bang'][v]['tb'])
        if t != 'cis': so((m, t, 'gộp'), B[m][t]['gop']['tb'], k['gop']['tb']); so((m, t, 'đc'), B[m][t]['hon_seed']['tb'], k['doi_chung']['tb'])
for h in ph: so(h, hm[h], K['gia_thuyet'][h]['p_holm'], .004)
for m, n in (('x', 'b'), ('y', 's')): so('H', ra['518'][n]['ser']['cung_co']['tb'], K['H_' + m]['cung_co']['tb']); so('H', ra['518'][n]['ser']['m100']['tb'], K['H_' + m]['mat_518']['tb'])
for t in ('c53', 'c9', 'ser'): so('K', ra['W']['v'][t]['tb'], K['K_v'][KEY[t]]['W']['tb']); so('L', B['C'][t]['m100']['tb'], K['L'][KEY[t]]['p100']['tb'])
so('I', ra['W']['l']['ser']['tb'], K['I_l']['ser']['W']['tb']); print('so với tk6.json:', dem, 'số, lệch nhiều nhất %.3f điểm, quá 0,03:' % to_, len(sai), sai[:6])
