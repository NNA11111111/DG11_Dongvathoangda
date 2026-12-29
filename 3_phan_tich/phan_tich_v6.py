# Đợt 2 (53 vị trí mới, tách nguyên nhân, tập kiểm định, tốc độ học), tính lại từ dự đoán thô rồi so với tk2_*.json của notebook.   python phan_tich_v6.py  ->  so_lieu_v6.json
import hashlib, itertools, json, sys, tempfile, zipfile, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; TAM = tempfile.TemporaryDirectory(); zipfile.ZipFile(O.parent / '2_du_lieu_ket_qua' / 'DG11_dot2.zip').extractall(TAM.name); K = Path(TAM.name) / 'kq';   # giải nén tạm, chạy xong tự xóa
def doc_npz(t):   # đọc rồi đóng tệp, để Windows xóa được thư mục tạm
    with np.load(K / t) as z: return {k: z[k] for k in z.files}
doc = lambda t: json.loads((K / t).read_text(encoding='utf-8')); M = 'bsr'; P = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; HEP, RONG = P[:3], P[4:]; f = float
R, Q, N = [pd.DataFrame(doc(t)) for t in ('ds.json', 'ds_moi.json', 'ds_noi.json')]; CL = sorted(R['cat'].unique()); ma = lambda d: d['cat'].map({c: i for i, c in enumerate(CL)}).to_numpy(); T = R[R.split != 'train'].reset_index(drop=True); TR = R[R.split == 'train'].reset_index(drop=True); ra = {}
assert hashlib.sha256(json.dumps(doc('ds_moi.json'), sort_keys=True, separators=(',', ':')).encode()).hexdigest() == '14acdcc416cb9790b7bc7a678badf6166da8382b0fe4ae95fe2914910efbe2d1', 'danh sách khác bản đã chốt'
OK = {('moi', m, v[0].stem.split('_')[2]): (np.load(v[0]) == ma(Q)).mean(0) for m in M for v in [(p,) for p in K.glob(f'moi_{m}_*.npy')]} | {('cu', m, p.stem.split('_')[2]): (np.load(p) == ma(T)).mean(0) for m in M for p in K.glob(f'pred2_{m}_*.npy')}
g53 = Q.groupby('loc').id.transform('size') >= 20; NHOM = {'moi': (Q, g53.to_numpy()), 'trans_test': (T, (T.split == 'trans_test').to_numpy()), 'cis_test': (T, (T.split == 'cis_test').to_numpy())}; bo = lambda t: 'moi' if t == 'moi' else 'cu'
def vt(t, m, *cap):   # tổng có dấu các kiểu cắt, trung bình trong từng vị trí
    d, k = NHOM[t]; x = sum(s * OK[bo(t), m, v] for s, v in cap); return 100 * pd.Series(x[k]).groupby(d['loc'][k].to_numpy()).mean().to_numpy()
DAU = {}   # bảng dấu dùng chung cho mọi phép kiểm có cùng số vị trí
def tom(D):
    n = len(D); lo95, hi95 = stats.t.interval(.95, n - 1, D.mean(), stats.sem(D)); lo90, hi90 = stats.t.interval(.90, n - 1, D.mean(), stats.sem(D))
    if n <= 14: p = np.mean([abs(np.dot(s, D)) >= abs(D.sum()) - 1e-9 for s in itertools.product((1, -1), repeat=n)])
    else:
        if n not in DAU: DAU[n] = np.random.default_rng(11).integers(0, 2, size=(200000, n)).astype(np.float64) * 2 - 1
        S = DAU[n]; p = (np.count_nonzero(np.abs(S @ D) >= abs(D.sum()) - 1e-9) + 1) / 200001
    return dict(tb=f(D.mean()), kt95=[f(lo95), f(hi95)], kt90=[f(lo90), f(hi90)], p=f(p), giam=[int((D < -1e-9).sum()), n])
def holm(p): o = sorted(p, key=p.get); c = 0; r = {}; [r.__setitem__(k, f(c := max(c, min(1, (len(o) - i) * p[k])))) for i, k in enumerate(o)]; return r
RUT = {}   # các lượt lấy mẫu lại chuỗi chụp, dùng chung khi cùng số chuỗi
def boot(d, k, x, B=4000):
    u, i = np.unique(d['seq'][k], return_inverse=True); n = np.bincount(i); z = np.bincount(i, weights=x[k])
    if len(u) not in RUT: RUT[len(u)] = np.random.default_rng(3).multinomial(len(u), np.full(len(u), 1 / len(u)), size=B).astype(np.float64)
    W = RUT[len(u)]; return [f(q) for q in np.percentile(100 * (W @ z) / (W @ n), [2.5, 97.5])]

# 1. Giả thuyết ghi trước
ra['moi'] = {'so_vi_tri': int(Q['loc'][g53].nunique()), 'vung': int(g53.sum())}
for m in M:
    q = {v: tom(vt('moi', m, (1, v), (-1, 'p15'))) for v in P if v != 'p15'}; [q[v].update(p_holm=p) for v, p in holm({v: q[v]['p'] for v in RONG}).items()]
    for v in q: x = OK['moi', m, v] - OK['moi', m, 'p15']; q[v].update(gop=f(100 * x.mean()), chuoi95=boot(Q, np.ones(len(Q), bool), x))
    c = {v: tom(vt('moi', m, (1, v), (-1, 'p15'))) for v in ('g25', 'b25', 'full')}; [c[v].update(p_holm=p) for v, p in holm({v: c[v]['p'] for v in c}).items()]
    for v in HEP: a, b = q[v]['kt90']; q[v]['doc'] = 'dat' if a > -1 else 'bac' if b < -1 else 'chua_du'
    ra['moi'][m] = dict(so_p15=q, doi_chung=c, acc={v: f(vt('moi', m, (1, v)).mean()) for v in P}, H1={v: q[v]['tb'] < 0 and q[v]['p_holm'] < .05 for v in ('p40', 'p100')}, H2={v: q[v]['doc'] for v in HEP}, acc_gop={v: f(100 * OK['moi', m, v].mean()) for v in P})
y53, k53 = ma(Q), g53.to_numpy(); H = np.load(K / 'moi_b_p15.npy')[:, k53]; yy = y53[k53]; c20 = [c for c in range(len(CL)) if (yy == c).sum() >= 20]; ac = 100 * (H == yy).mean(1)
F1 = lambda p: np.mean([2 * ((p == c) & (yy == c)).sum() / ((p == c).sum() + (yy == c).sum()) for c in c20])
ra['bang1'] = dict(vi_tri=int(Q['loc'][g53].nunique()), vung=int(k53.sum()), anh=int(Q.img[g53].nunique()), chuoi=int(Q.seq[g53].nunique()), acc=f(ac.mean()), sd=f(ac.std(ddof=1)), f1=f(np.mean([F1(p) for p in H])), so_lop=len(c20))
# 2. Tách nguyên nhân
ra['tach'] = {t: {m: {a: dict(tong=tom(vt(t, m, (1, 'p' + a), (-1, 'p15'))), chi_tiet=tom(vt(t, m, (1, 'd' + a), (-1, 'p15'))), co_nho=tom(vt(t, m, (1, 'k' + a), (-1, 'd' + a))), nen=tom(vt(t, m, (1, 'p' + a), (-1, 'k' + a)))) for a in ('40', '60', '100')} for m in M} for t in NHOM}
# 3. Ba cách giữ lại ảnh kiểm định trong tập huấn luyện
ra['giu_lai'] = {}
for m in M:
    Z = doc_npz(f'trong_{m}.npz'); D = {c: Z[c][:, :, 0, 0].astype(float).mean(1) for c in ('cung_ngay', 'khac_ngay', 'khac_vi_tri')}; A = np.ones(len(TR), bool); l = TR['loc'].to_numpy(); s = lambda x: 100 * pd.Series(x).groupby(l).mean().to_numpy(); ra['giu_lai'][m] = {}
    for c, x in D.items(): e = 1 - x.mean(1); ra['giu_lai'][m][c] = dict(chon=P[int(x.mean(1).argmax())], acc15=f(100 * x[3].mean()), mat100=f(100 * (x[8] - x[3]).mean()), kt95=boot(TR, A, x[8] - x[3]), mat100_vt=tom(s(x[8] - x[3])), loi_tang=f(100 * (e[8] / e[3] - 1)))
    for a, b in (('khac_vi_tri', 'cung_ngay'), ('khac_ngay', 'cung_ngay'), ('khac_vi_tri', 'khac_ngay')):
        x = (D[a][8] - D[a][3]) - (D[b][8] - D[b][3]); ra['giu_lai'][m][f'{a}-{b}'] = dict(gop=f(100 * x.mean()), kt95=boot(TR, A, x), vt=tom(s(x)))
t = pd.to_datetime(TR.date).astype('int64').to_numpy() / 1e9 / 86400 if pd.to_datetime(TR.date).dtype == 'datetime64[ns]' else pd.to_datetime(TR.date).to_numpy().astype('datetime64[s]').astype(float) / 86400; ph = doc_npz('trong_b.npz'); l = TR['loc'].to_numpy()
def cach(phan): d = np.full(len(TR), np.nan); [d.__setitem__(i, np.min(np.abs(t[(l == l[i]) & (phan != phan[i])] - t[i]))) for i in range(0, len(TR), 5)]; return d
ra['giu_lai']['cach_ngay'] = {c: dict(trung_vi=f(np.nanmedian(d := cach(ph[c + '_phan']))), tren7=f(100 * np.nanmean(d[~np.isnan(d)] > 7))) for c in ('cung_ngay', 'khac_ngay')}
# 4. Phép nối
key = {(a, b): i for i, (a, b) in enumerate(zip(T.split, T.id))}; J = np.array([key[a, b] for a, b in zip(N.split, N.id)]); yn = ma(N); ra['noi'] = {'n': len(N)}
for m in M:
    a, b = {v: (np.load(K / f'noi_{m}_{v}.npy') == yn).mean(0) for v in P}, {v: OK['cu', m, v][J] for v in P}; A = np.ones(len(N), bool); ra['noi'][m] = dict(tu=f(100 * a['p15'].mean()), chinh=f(100 * b['p15'].mean()), lech=f(100 * (a['p15'] - b['p15']).mean()), kt95=boot(N, A, a['p15'] - b['p15']), do_rong={v: dict(tu=f(100 * (a[v] - a['p15']).mean()), chinh=f(100 * (b[v] - b['p15']).mean()), hieu95=boot(N, A, (a[v] - a['p15']) - (b[v] - b['p15']))) for v in ('p0', 'p10', 'p40', 'p100')})
# 5. Độ nhạy: 8 cấu hình (số vòng x tốc độ học), và quy tắc chọn trên 53 vị trí
ra['do_nhay'] = {}; nc = len(T)
for m in M:
    G = {v: np.load(K / f'dolr_{m}_{v}.npy').astype(float) / 10 for v in P}; h = lambda e, r, v: 100 * pd.Series((G[v][e, r, nc:] - G['p15'][e, r, nc:])[g53.to_numpy()]).groupby(Q['loc'][g53].to_numpy()).mean().mean(); k = NHOM['trans_test'][1]; h9 = lambda e, r, v: 100 * pd.Series((G[v][e, r, :nc] - G['p15'][e, r, :nc])[k]).groupby(T['loc'][k].to_numpy()).mean().mean()
    ra['do_nhay'][m] = {v: {t: [f(min(z)), f(max(z))] for t, H in (('moi', h), ('trans_test', h9)) for z in [[H(e, r, v) for e in (0, 1) for r in range(4)]]} for v in ('p0', 'p10', 'p40', 'p100')}
L = {m: json.loads((O.parent / '2_du_lieu_ket_qua' / 'dot1' / 'kq' / f'llo_{m}.json').read_text()) for m in M}; A9 = lambda m, v, s: OK['cu', m, v][(T.split == s).to_numpy()].mean(); luat = dict(bo_vi_tri=lambda m: max(P, key=lambda v: np.mean([np.mean(z) for z in L[m][v].values()])), cis_val=lambda m: max(P, key=lambda v: A9(m, v, 'cis_val')), trans_val=lambda m: max(P, key=lambda v: A9(m, v, 'trans_val')), co_dinh=lambda m: 'p15', cis_test=lambda m: max(P, key=lambda v: A9(m, v, 'cis_test')))
ra['quy_tac'] = {k: dict(chon={m: h(m) for m in M}, chin={m: f(vt('trans_test', m, (1, h(m))).mean()) for m in M}, moi={m: f(vt('moi', m, (1, h(m))).mean()) for m in M}) for k, h in luat.items()}; [q.update(tb_chin=f(np.mean(list(q['chin'].values()))), tb_moi=f(np.mean(list(q['moi'].values())))) for q in ra['quy_tac'].values()]
# 6. Vì sao 53 vị trí khác 9 vị trí: loài, cỡ hộp, năm
def mo_ta(d): b = np.array(d.box.tolist()); s = 1024 / np.maximum(d.W, d.H).clip(lower=1024); return dict(canh_dai=f(np.median(b[:, 2:].max(1) * s)), loai={str(k): f(100 * v) for k, v in d['cat'].value_counts(normalize=True).head(5).items()}, nam={k: f(100 * v) for k, v in d.date.str[:4].value_counts(normalize=True).head(3).items()})
ra['mo_ta'] = {t: mo_ta(d[k]) for t, (d, k) in NHOM.items()}; ra['loai_40'] = {t: {m: {str(c): [int(n), f(x)] for c in CL for sel in [k & (d['cat'] == c).to_numpy()] for n in [sel.sum()] if n >= 20 for x in [100 * (OK[bo(t), m, 'p40'] - OK[bo(t), m, 'p15'])[sel].mean()]} for m in M} for t, (d, k) in NHOM.items() if t != 'cis_test'}
ra['xam25'] = {t: {m: tom(vt(t, m, (1, 'g25'), (-1, 'p25'))) for m in M} for t in NHOM}
ra['hai_loai'] = {t: f(100 * d['cat'][k].isin([1, 3]).mean()) for t, (d, k) in NHOM.items()}   # gấu mèo và thú có túi
# so với tk2 của notebook
xau = 0
for m in M:
    tk = doc(f'tk2_{m}.json')
    for v, q in ra['moi'][m]['so_p15'].items(): z = tk['so_p15']['moi'][v]; xau = max(xau, abs(z['tb'] - q['tb']), *[abs(a - b) for a, b in zip(z['kt95'] + z['kt90'], q['kt95'] + q['kt90'])], abs(z['gop'] - q['gop'])); assert abs(z['giam'][0] - q['giam'][0]) <= 1 and abs(z['p'] - q['p']) < .004, (m, v, z['p'], q['p'])
    for t in NHOM:
        for a in ('40', '60', '100'): xau = max(xau, *[abs(tk['tach'][t][a][k]['tb'] - ra['tach'][t][m][a][k]['tb']) for k in ('tong', 'chi_tiet', 'co_nho', 'nen')])
    for c in ('cung_ngay', 'khac_ngay', 'khac_vi_tri'): z = tk['giu_lai'][c]; assert z['chon'] == ra['giu_lai'][m][c]['chon']; xau = max(xau, abs(z['gop']['p100'] - z['gop']['p15'] - ra['giu_lai'][m][c]['mat100']))
ra['lech_voi_notebook'] = f(xau); (O / 'so_lieu_v6.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8')
if __name__ == '__main__':
    F = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['tb'], *q['kt95']); print('lệch lớn nhất so với notebook %.1e' % xau); [print(m, v, F(q), 'p Holm %.4f' % q['p_holm'] if 'p_holm' in q else 'k90 [%+.2f; %+.2f] %s' % (*q['kt90'], q['doc'])) for m in M for v, q in ra['moi'][m]['so_p15'].items()]
    for m in M: z = ra['giu_lai'][m]; print(m, {c: (z[c]['chon'], round(z[c]['acc15'], 1), round(z[c]['mat100'], 2), [round(x, 2) for x in z[c]['kt95']], 'lỗi +%.0f%%' % z[c]['loi_tang'], F(z[c]['mat100_vt'])) for c in ('cung_ngay', 'khac_ngay', 'khac_vi_tri')}, '\n   ', {k: (round(q['gop'], 2), [round(x, 2) for x in q['kt95']], F(q['vt']), round(q['vt']['p'], 4)) for k, q in z.items() if '-' in k})
    print(ra['giu_lai']['cach_ngay']); [print('nối', m, {k: (round(z, 2) if not isinstance(z, (list, dict)) else z) for k, z in ra['noi'][m].items() if k != 'do_rong'}, {v: [round(x, 2) for x in (q['tu'], q['chinh'], *q['hieu95'])] for v, q in ra['noi'][m]['do_rong'].items()}) for m in M]
    print('độ nhạy', {m: {v: {t: [round(x, 2) for x in z] for t, z in q.items()} for v, q in ra['do_nhay'][m].items()} for m in M}); [print(k, q['chon'], {t: {m: round(x, 2) for m, x in q[t].items()} for t in ('chin', 'moi')}, round(q['tb_chin'], 2), round(q['tb_moi'], 2)) for k, q in ra['quy_tac'].items()]; print(ra['mo_ta']); print({t: {m: {c: (n, round(x, 1)) for c, (n, x) in q.items()} for m, q in z.items()} for t, z in ra['loai_40'].items()})
