# Đợt 3 (BioCLIP 2) và đợt 4 (khung lệch, khoảng cách ngày), tính lại từ dự đoán thô rồi so với tk2_c.json, tk4_*.json của notebook.   python phan_tich_v7.py  ->  so_lieu_v7.json
import hashlib, io, itertools, json, sys, zipfile, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; ZP = {k: zipfile.ZipFile(O.parent / '2_du_lieu_ket_qua' / f'DG11_dot{k}.zip') for k in (2, 3, 4)}; f = float
raw = lambda k, t: ZP[k].read('kq/' + t); doc = lambda k, t: json.loads(raw(k, t)); npy = lambda k, t: np.load(io.BytesIO(raw(k, t)))
def npz(k, t):
    with np.load(io.BytesIO(raw(k, t))) as z: return {a: z[a] for a in z.files}
P = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; HEP, RONG = P[:3], P[4:]; M3, M4 = 'bsr', 'bsrc'; DOT = dict(b=2, s=2, r=2, c=3)
R, Q = pd.DataFrame(doc(3, 'ds.json')), pd.DataFrame(doc(3, 'ds_moi.json')); assert raw(3, 'ds_moi.json') == raw(2, 'ds_moi.json') or doc(3, 'ds_moi.json') == doc(2, 'ds_moi.json'); assert doc(3, 'ds.json') == doc(4, 'ds.json') == doc(2, 'ds.json')
CL = sorted(R['cat'].unique()); ma = lambda d: d['cat'].map({c: i for i, c in enumerate(CL)}).to_numpy(); T, TR = [R[k].reset_index(drop=True) for k in (R.split != 'train', R.split == 'train')]; yT, yQ = ma(T), ma(Q)
g53 = (Q.groupby('loc').id.transform('size') >= 20).to_numpy(); NHOM = {'moi': (Q, g53), 'trans_test': (T, (T.split == 'trans_test').to_numpy()), 'cis_test': (T, (T.split == 'cis_test').to_numpy())}
CAT = P + [a + b for a in 'kd' for b in ('40', '60', '100')]; OK = {}
for m in M4:
    for v in CAT: OK['moi', m, v] = (npy(DOT[m], f'moi_{m}_{v}.npy') == yQ).mean(0); OK['cu', m, v] = (npy(DOT[m], f'pred2_{m}_{v}.npy') == yT).mean(0)
bo = lambda t: 'moi' if t == 'moi' else 'cu'
def tb_vt(x, k, l): return 100 * pd.Series(x[k]).groupby(l[k]).mean().to_numpy()
def vt(t, m, *cap): d, k = NHOM[t]; return tb_vt(sum(s * OK[bo(t), m, v] for s, v in cap), k, d['loc'].to_numpy())
DAU, RUT = {}, {}
def tom(D):
    n = len(D); lo95, hi95 = stats.t.interval(.95, n - 1, D.mean(), stats.sem(D)); lo90, hi90 = stats.t.interval(.90, n - 1, D.mean(), stats.sem(D))
    if n not in DAU: DAU[n] = np.array(list(itertools.product((1, -1), repeat=n)), np.float64) if n <= 14 else np.random.default_rng(11).integers(0, 2, size=(200000, n)).astype(np.float64) * 2 - 1
    h = np.abs(DAU[n] @ D) >= abs(D.sum()) - 1e-6; p = h.mean() if n <= 14 else (h.sum() + 1) / (len(h) + 1); return dict(tb=f(D.mean()), kt95=[f(lo95), f(hi95)], kt90=[f(lo90), f(hi90)], p=f(p), giam=[int((D < -1e-9).sum()), n])
def holm(p):
    o = sorted(p, key=p.get); c = 0; r = {}
    for i, k in enumerate(o): c = max(c, min(1, (len(o) - i) * p[k])); r[k] = f(c)
    return r
def boot(s, x, B=2000):
    u, i = np.unique(s, return_inverse=True); n = np.bincount(i).astype(np.float64); z = np.bincount(i, weights=x).astype(np.float64)
    if len(u) not in RUT: RUT[len(u)] = np.random.default_rng(3).multinomial(len(u), np.full(len(u), 1 / len(u)), size=B).astype(np.float64)
    W = RUT[len(u)]; return [f(q) for q in np.percentile(100 * (W @ z) / (W @ n), [2.5, 97.5])]
ra = {}

# 1. BioCLIP 2: độ rộng, tách nguyên nhân, đường cong theo tốc độ học
ra['bio'] = {'so_vi_tri': int(Q['loc'][g53].nunique())}
for t in NHOM:
    q = {v: tom(vt(t, 'c', (1, v), (-1, 'p15'))) for v in P if v != 'p15'}; [q[v].update(p_holm=p) for v, p in holm({v: q[v]['p'] for v in RONG}).items()]; d, k = NHOM[t]
    k_ = np.ones(len(d), bool) if t == 'moi' else k   # số gộp tính trên đủ 63 vị trí, như bản v6
    for v in q: x = (OK[bo(t), 'c', v] - OK[bo(t), 'c', 'p15'])[k_]; q[v].update(gop=f(100 * x.mean()), chuoi95=boot(d['seq'].to_numpy()[k_], x))
    for v in HEP: a, b = q[v]['kt90']; q[v]['doc'] = 'dat' if a > -1 else 'bac' if b < -1 else 'chua_du'
    ra['bio'][t] = dict(so_p15=q, acc={v: f(vt(t, 'c', (1, v)).mean()) for v in P}, acc_gop={v: f(100 * OK[bo(t), 'c', v][k].mean()) for v in P}, tach={a: {n: tom(vt(t, 'c', *z)) for n, z in dict(tong=((1, 'p' + a), (-1, 'p15')), chi_tiet=((1, 'd' + a), (-1, 'p15')), co_nho=((1, 'k' + a), (-1, 'd' + a)), nen=((1, 'p' + a), (-1, 'k' + a))).items()} for a in ('40', '60', '100')})
# khác biệt với ba mạng kia, so cặp theo vị trí: (BioCLIP 2 mất/được) − (mạng m mất/được)
ra['khac_mang'] = {t: {m: {v: tom(vt(t, 'c', (1, v), (-1, 'p15')) - vt(t, m, (1, v), (-1, 'p15'))) for v in ('p40', 'p100')} for m in M3} for t in ('moi', 'trans_test')}
G = {v: npy(3, f'dolr_c_{v}.npy').astype(float) / 10 for v in P}; nc = len(T); ra['do_nhay'] = {v: {t: [f(min(z)), f(max(z))] for t, a, d, k in (('moi', slice(nc, None), Q, g53), ('trans_test', slice(0, nc), T, NHOM['trans_test'][1])) for z in [[tb_vt(G[v][e, r, a] - G['p15'][e, r, a], k, d['loc'].to_numpy()).mean() for e in (0, 1) for r in range(4)]]} for v in ('p0', 'p10', 'p40', 'p60', 'p100')}
# phép nối
N = pd.DataFrame(doc(3, 'ds_noi.json')); key = {(a, b): i for i, (a, b) in enumerate(zip(T.split, T.id))}; J = np.array([key[a, b] for a, b in zip(N.split, N.id)]); a, b = [{v: g(v) for v in ('p0', 'p15', 'p40', 'p100')} for g in (lambda v: (npy(3, f'noi_c_{v}.npy') == ma(N)).mean(0), lambda v: OK['cu', 'c', v][J])]
ra['noi'] = dict(lech=f(100 * (a['p15'] - b['p15']).mean()), kt95=boot(N.seq.to_numpy(), a['p15'] - b['p15']), hieu={v: dict(gop=f(100 * ((a[v] - a['p15']) - (b[v] - b['p15'])).mean()), kt95=boot(N.seq.to_numpy(), (a[v] - a['p15']) - (b[v] - b['p15']))) for v in ('p0', 'p40', 'p100')})
# theo cỡ hộp, ngày/đêm, loài (gộp vùng cắt): kết quả ngược chiều có do một nhóm ảnh không
def canh(d): b = np.array(d.box.tolist()); return b[:, 2:].max(1) * 1024 / np.maximum(d.W, d.H).clip(lower=1024).to_numpy()
ra['nhom'] = {}
for t in ('moi', 'trans_test'):
    d, k = NHOM[t]; c = canh(d); g = pd.to_datetime(d.date).dt.hour.to_numpy(); q = np.quantile(c[k], [1 / 3, 2 / 3]); S = {'hộp nhỏ': c <= q[0], 'hộp vừa': (c > q[0]) & (c <= q[1]), 'hộp lớn': c > q[1], '7-17h': (g >= 7) & (g < 17), '19-5h': (g >= 19) | (g < 5)} | {f'lớp {z}': (d['cat'] == z).to_numpy() for z in CL}
    ra['nhom'][t] = {n: dict(vung=int((k & s).sum()), **{m: {v: f(100 * (OK[bo(t), m, v] - OK[bo(t), m, 'p15'])[k & s].mean()) for v in ('p40', 'p100')} for m in M4}) for n, s in S.items() if (k & s).sum() >= 100}

# 2. Cách chọn độ rộng, thêm BioCLIP 2
l = TR['loc'].to_numpy(); Z = {m: npz(DOT[m], f'trong_{m}.npz') for m in M4}; ra['giu_lai'] = {}
for m in M4:
    r = ra['giu_lai'][m] = {}
    for c in ('cung_ngay', 'khac_ngay', 'khac_vi_tri'): x = Z[m][c][:, :, 0, 0].astype(float).mean(1); w = np.array([tb_vt(z, np.ones(len(l), bool), l).mean() for z in x]); r[c] = dict(chon=P[int(x.mean(1).argmax())], chon_vt=P[int(w.argmax())], so_15={v: f(100 * (x[i] - x[3]).mean()) for i, v in enumerate(P)}, vt100=tom(tb_vt(x[8] - x[3], np.ones(len(l), bool), l)), vt60=tom(tb_vt(x[7] - x[3], np.ones(len(l), bool), l)))
LLO = {m: json.loads((O.parent / '2_du_lieu_ket_qua' / 'dot1' / 'kq' / f'llo_{m}.json').read_text()) for m in M3}; llo = lambda m: ra['giu_lai'][m]['khac_vi_tri']['chon_vt'] if m == 'c' else max(P, key=lambda v: np.mean([np.mean(z) for z in LLO[m][v].values()])); A9 = lambda m, v, s: OK['cu', m, v][(T.split == s).to_numpy()].mean()
luat = dict(bo_vi_tri=llo, cis_val=lambda m: max(P, key=lambda v: A9(m, v, 'cis_val')), trans_val=lambda m: max(P, key=lambda v: A9(m, v, 'trans_val')), co_dinh=lambda m: 'p15', cis_test=lambda m: max(P, key=lambda v: A9(m, v, 'cis_test')))
ra['quy_tac'] = {k: dict(chon={m: h(m) for m in M4}, chin={m: f(vt('trans_test', m, (1, h(m))).mean()) for m in M4}, moi={m: f(vt('moi', m, (1, h(m))).mean()) for m in M4}) for k, h in luat.items()}; [q.update(tb_chin=f(np.mean(list(q['chin'].values()))), tb_moi=f(np.mean(list(q['moi'].values())))) for q in ra['quy_tac'].values()]; ra['llo_hai_cach'] = {m: [llo(m), ra['giu_lai'][m]['khac_vi_tri']['chon_vt']] for m in M3}

# 3. Khung lệch ngẫu nhiên (đợt 4)
def chong(r):   # độ chồng khít giữa khung vẽ tay và khung lệch, cùng công thức với notebook
    z = np.clip(np.random.default_rng(int(hashlib.sha1(str(r['id']).encode()).hexdigest()[:15], 16)).normal(size=4), -2.5, 2.5) * .10; x, y, w, h = r['box']; w2, h2 = w * np.exp(z[2]), h * np.exp(z[3]); x2, y2 = x + w / 2 + z[0] * w - w2 / 2, y + h / 2 + z[1] * h - h2 / 2; g = max(0, min(x + w, x2 + w2) - max(x, x2)) * max(0, min(y + h, y2 + h2) - max(y, y2)); return g / (w * h + w2 * h2 - g)
iou = np.array([chong(r) for r in T[NHOM['trans_test'][1]][['id', 'box']].to_dict('records')]); ra['iou'] = [f(z) for z in np.percentile(iou, [10, 50, 90])]
E = ['e0', 'e10', 'e15', 'e25', 'e40']; TV = P + ['m10']; ra['lech'] = {}; lo = T['loc'].to_numpy()
for m in M3:
    goc = npy(4, f'goc_{m}.npy'); assert (goc == npy(4, f'pred_{m}_p15.npy')).all() if f'kq/pred_{m}_p15.npy' in ZP[4].namelist() else True; C = npz(4, f'cheo_{m}.npz')['dung'] / 10; L = npz(4, f'lech_{m}.npz'); ra['lech'][m] = {}
    for t in ('trans_test', 'cis_test'):
        k = NHOM[t][1]; r = ra['lech'][m][t] = {}
        for c in ('chi_thu', 'ca_hai'):
            X = {e: L[c][i] / 10 for i, e in enumerate(E)}; s = {e: tom(tb_vt(X[e] - X['e15'], k, lo)) for e in E if e != 'e15'}; [s[e].update(p_holm=p) for e, p in holm({e: s[e]['p'] for e in ('e25', 'e40')}).items()]; r[c] = dict(acc={e: f(tb_vt(X[e], k, lo).mean()) for e in E}, so_15=s, mat={e: tom(tb_vt(X[e] - C[P.index('p' + e[1:]), P.index('p' + e[1:])], k, lo)) for e in E})
        r['cheo15'] = {b: tom(tb_vt(C[3, j] - C[3, 3], k, lo)) for j, b in enumerate(TV) if b != 'p15'}
# 4. Khoảng cách ngày (đợt 4)
ra['ngay'] = {}; sq = TR['seq'].to_numpy(); tat = np.ones(len(TR), bool); GN = ('ke_ben', 'cach_1', 'cach_7', 'cach_14')
for m in M3:
    D = npz(4, f'ngay_{m}.npz'); mo = doc(4, f'ngay_{m}.json'); X = {c: D[c].astype(float) / 5 for c in GN}; r = ra['ngay'][m] = {}
    for c in GN: r[c] = dict(cach=f(np.median(mo[c]['cach_ngay_trung_vi'])), so_anh=[min(mo[c]['so_anh_hoc']), max(mo[c]['so_anh_hoc'])], lop_mat=mo[c]['lop_mat'], chon=P[int(X[c].mean(1).argmax())], acc15=f(100 * X[c][3].mean()), so_15={v: f(100 * (X[c][i] - X[c][3]).mean()) for i, v in enumerate(P)}, loi_tang=f(100 * ((1 - X[c][8].mean()) / (1 - X[c][3].mean()) - 1)))
    r['hieu14'] = {v: dict(gop=f(100 * d.mean()), kt95=boot(sq, d), vt=tom(tb_vt(d, tat, l))) for i, v in ((6, 'p40'), (7, 'p60'), (8, 'p100')) for d in [(X['ke_ben'][i] - X['ke_ben'][3]) - (X['cach_14'][i] - X['cach_14'][3])]}
    r['phan_trung'] = all((npz(4, f'ngay_{z}.npz')['phan'] == D['phan']).all() for z in M3)
# so với notebook
xau = 0; tk = doc(3, 'tk2_c.json')
for t in NHOM:
    for v, q in ra['bio'][t]['so_p15'].items(): z = tk['so_p15'][t][v]; xau = max(xau, abs(z['tb'] - q['tb']), abs(z['gop'] - q['gop']), *[abs(a - b) for a, b in zip(z['kt95'] + z['kt90'], q['kt95'] + q['kt90'])]); assert abs(z['p'] - q['p']) < .004, (t, v, z['p'], q['p'])
    for a in ('40', '60', '100'): xau = max(xau, *[abs(tk['tach'][t][a][k]['tb'] - ra['bio'][t]['tach'][a][k]['tb']) for k in ('tong', 'chi_tiet', 'co_nho', 'nen')])
for m in M3:
    tk = doc(4, f'tk4_{m}.json')
    for t in ('trans_test', 'cis_test'):
        for c in ('chi_thu', 'ca_hai'): xau = max(xau, *[abs(a - b) for e, q in ra['lech'][m][t][c]['so_15'].items() for z in [tk[t][c]['so_15'][e]] for a, b in zip([z['tb']] + z['kt95'] + z['kt90'], [q['tb']] + q['kt95'] + q['kt90'])], *[abs(tk[t][c]['mat_vi_lech'][e]['tb'] - ra['lech'][m][t][c]['mat'][e]['tb']) for e in E])
    for c in GN: assert tk['ngay'][c]['chon'] == ra['ngay'][m][c]['chon']; xau = max(xau, *[abs(q['gop'] - ra['ngay'][m][c]['so_15'][v]) for v, q in tk['ngay'][c]['so_15'].items()])
    xau = max(xau, *[abs(q['gop'] - ra['ngay'][m]['hieu14'][v]['gop']) for v, q in tk['ngay_hieu']['cach_14'].items()])
ra['lech_voi_notebook'] = f(xau); (O / 'so_lieu_v7.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8')
F = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['tb'], *q['kt95']); print('lệch lớn nhất so với notebook %.1e' % xau)
for t in NHOM: print('BioCLIP 2', t, 'p15 %.2f' % ra['bio'][t]['acc']['p15'], {v: (F(q), 'Holm %.4f' % q['p_holm'] if 'p_holm' in q else 'k90 %+.2f %s' % (q['kt90'][0], q['doc']), q['giam'][0]) for v, q in ra['bio'][t]['so_p15'].items()}); print('   tách 100', {k: F(q) for k, q in ra['bio'][t]['tach']['100'].items()})
print('khác mạng', {t: {m: {v: (F(q), round(q['p'], 4)) for v, q in z.items()} for m, z in y.items()} for t, y in ra['khac_mang'].items()}); print('IoU', ra['iou']); print('độ nhạy', ra['do_nhay']); print('nối', ra['noi'])
for t in ra['nhom']: print(t); [print('  ', n, q['vung'], {m: tuple(round(q[m][v], 1) for v in ('p40', 'p100')) for m in M4}) for n, q in ra['nhom'][t].items()]
print('giữ lại c', {c: (q['chon'], q['chon_vt'], {v: round(x, 2) for v, x in q['so_15'].items()}, F(q['vt60']), F(q['vt100'])) for c, q in ra['giu_lai']['c'].items()}); print('LLO hai cách', ra['llo_hai_cach']); [print(k, q['chon'], {t: {m: round(x, 2) for m, x in q[t].items()} for t in ('chin', 'moi')}) for k, q in ra['quy_tac'].items()]
for m in M3:
    for t in ('trans_test', 'cis_test'): print('lệch', m, t, {c: {e: (F(q), 'k90 %+.2f' % q['kt90'][0], 'p %.3f' % q['p'], q['giam'][0]) for e, q in ra['lech'][m][t][c]['so_15'].items()} for c in ('chi_thu', 'ca_hai')}, 'mất e15', F(ra['lech'][m][t]['chi_thu']['mat']['e15']), 'm10', F(ra['lech'][m][t]['cheo15']['m10']))
    print('ngày', m, {c: (round(q['cach'], 1), q['chon'], round(q['acc15'], 2), {v: round(q['so_15'][v], 2) for v in ('p40', 'p60', 'p100')}, 'lỗi +%.0f%%' % q['loi_tang'], q['so_anh'], max(q['lop_mat'])) for c, q in ra['ngay'][m].items() if c in GN}, {v: (round(q['gop'], 2), [round(x, 2) for x in q['kt95']], F(q['vt']), round(q['vt']['p'], 3)) for v, q in ra['ngay'][m]['hieu14'].items()})
