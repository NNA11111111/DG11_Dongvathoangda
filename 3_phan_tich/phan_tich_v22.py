# Phép tính thêm: đệm 100% so với 15% ở ảnh 518 px, từng mạng trong vùng 10 đến 25%, bỏ chim và gặm nhấm, mạng lớn hơn so với bỏ phiếu, nền thật theo ngày và đêm.   python phan_tich_v22.py  ->  so_lieu_v22.json
import json, sys, numpy as np, pandas as pd; from pathlib import Path
O = Path(__file__).resolve().parent; g = {'__file__': str(O / 'phan_tich_v16.py'), '__name__': 'v16'}; exec(compile((O / 'phan_tich_v16.py').read_text(encoding='utf-8').split('# ---- không đệm so với 15%')[0], 'v16', 'exec'), g); A, y, i9, X, tom, du, DS, lo = [g[k] for k in ('A', 'y', 'i9', 'X', 'tom', 'du', 'DS', 'lo')]; T2 = ('c53', 'ser'); ra = {}
dg = lambda m, v, t: (du(m, v, t) == y[t]).mean(0)
def vt(t, d, k=None, it=20): k = np.ones(len(lo[t]), bool) if k is None else k; q = pd.Series(100 * np.asarray(d, float)[k]).groupby(lo[t][k]); return q.mean()[q.size() >= it]
# ---- 1. đệm 100% so với 15% khi ảnh vào 518 px, có chi tiết thật
ra['518'] = {t: {b: tom(vt(t, dg(x, 'p100', t) - dg(x, 'p15', t))) for x, b in (('x', 'b'), ('y', 's'))} for t in T2}
# ---- 2. từng mạng: mọi cặp trong 10, 15, 20, 25%. ngang: mạng nào có cả sáu cặp nằm trong biên một điểm (khoảng 90%); rong: chênh lớn nhất giữa hai trung bình
V4 = ('p10', 'p15', 'p20', 'p25'); ra['bon_muc'] = {}
for t in T2:
    for m in 'bsrc': S = {v: vt(t, dg(m, v, t)) for v in V4}; C = {f'{b}-{a}': tom(S[b] - S[a]) for i, a in enumerate(V4) for b in V4[i + 1:]}; tb = [s.mean() for s in S.values()]; ra['bon_muc'].setdefault(t, {})[m] = dict(rong=float(max(tb) - min(tb)), ngang=all(-1 < q['kt90'][0] and q['kt90'][1] < 1 for q in C.values()), p25_10=C['p25-p10'])
# ---- 3. bỏ chim và gặm nhấm (mã 11 và 99) ở 53 vị trí: chỉ các vị trí còn từ 20 vùng, so trên cùng những vị trí đó
c = np.array([r['cat'] for r in X['c53']]); con = ~np.isin(c, (11, 99)); hoc = np.array([r['cat'] for r in DS if r['split'] == 'train']); n53 = pd.Series(lo['c53']).groupby(lo['c53']).transform('size').to_numpy() >= 20; ra['chim_gam_nham'] = dict(phan_hoc=float(100 * np.isin(hoc, (11, 99)).mean()), phan_kiem=float(100 * (~con[n53]).mean()), xe=int((c == 33).sum()), mang={})
for m in 'bsrvlcSR': D = dg(m, 'p100', 'c53') - dg(m, 'p15', 'c53'); b = vt('c53', D, con); a = vt('c53', D); a = a[a.index.isin(b.index)]; ra['chim_gam_nham']['mang'][m] = dict(du_loai=tom(a), bo=tom(b))
# ---- 4. một lượt suy luận với mạng lớn hơn so với chín lượt: ViT-L ở 15% so với ViT-B bỏ phiếu chín độ rộng
P9 = ('p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100')
def phieu(m, t): B = np.stack([du(m, v, t) for v in P9]); K = B.max() + 1; o = (B[..., None] == np.arange(K)).sum(0).astype(float); s = B[3]; np.put_along_axis(o, s[..., None], np.take_along_axis(o, s[..., None], -1) + .5, -1); return (o.argmax(-1) == y[t]).mean(0)   # hòa thì theo mức 15%
ra['mang_lon'] = {t: dict(vitl_hon_vitb=tom(vt(t, dg('v', 'p15', t) - dg('b', 'p15', t))), phieu_hon_vitb=tom(vt(t, phieu('b', t) - dg('b', 'p15', t))), vitl_hon_phieu=tom(vt(t, dg('v', 'p15', t) - phieu('b', t)))) for t in T2}
# ---- 5. bước nền thật (cửa sổ 100% có nền thật trừ nền xám) theo ngày và đêm (đêm: 18 giờ đến trước 6 giờ), để xem ảnh hồng ngoại ban đêm có giải thích được chỗ khác nhau giữa hai bộ không
k100 = lambda m, t: A(5, f'e5_{m}_k100.npy') if t == 'ser' else A(3 if m == 'c' else 2, f'moi_{m}_k100.npy'); ra['nen_ngay_dem'] = {}
for t in T2:
    gio = np.array([int(r['date'][11:13]) for r in X[t]]); dem = (gio < 6) | (gio >= 18); ra['nen_ngay_dem'][t] = dict(phan_dem=float(100 * dem.mean()), **{n: {m: tom(vt(t, dg(m, 'p100', t) - (k100(m, t).astype(int) == y[t]).mean(0), k, 10)) for m in 'bsrc'} for n, k in (('ngay', ~dem), ('dem', dem))})
(O / 'so_lieu_v22.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8'); sys.stdout.reconfigure(encoding='utf-8'); s = lambda q: '%+.2f ± %.2f' % (q['tb'], (q['kt95'][1] - q['kt95'][0]) / 2)
print('1. đệm 100% − 15% ở ảnh 518 px', {t: {m: s(q) for m, q in z.items()} for t, z in ra['518'].items()})
print('2. bốn mức 10–25%'); [print('  ', t, m, 'chênh lớn nhất %.2f' % q['rong'], '| cả sáu cặp trong biên một điểm:', q['ngang'], '| 25% trừ 10%:', s(q['p25_10']), '90%% [%.2f; %.2f]' % tuple(q['p25_10']['kt90'])) for t, z in ra['bon_muc'].items() for m, q in z.items()]
q = ra['chim_gam_nham']; print('3. chim và gặm nhấm: %.1f%% ảnh học, %.1f%% ảnh kiểm; vùng cắt là xe ở tập kiểm: %d' % (q['phan_hoc'], q['phan_kiem'], q['xe'])); [print('  ', m, 'đủ loài', s(z['du_loai']), '| bỏ hai nhóm', s(z['bo']), z['bo']['n'], 'vị trí') for m, z in q['mang'].items()]
print('4. mạng lớn hơn'); [print('  ', t, {k: s(z) for k, z in q.items()}) for t, q in ra['mang_lon'].items()]
print('5. bước nền thật'); [print('  ', t, 'đêm %.0f%%' % q['phan_dem'], {n: {m: s(z) + f" (n={z['n']})" for m, z in q[n].items()} for n in ('ngay', 'dem')}) for t, q in ra['nen_ngay_dem'].items()]
