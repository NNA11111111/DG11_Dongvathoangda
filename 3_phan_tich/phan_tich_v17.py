# Phép tính thêm: gộp sai số vị trí kiểm với sai số vị trí học, vùng 10 đến 25%, bước nào làm hai bộ khác nhau, nền thật theo từng loài.   python phan_tich_v17.py  ->  so_lieu_v17.json
import collections, json, sys, numpy as np; from pathlib import Path; from scipy import stats
O = Path(__file__).resolve().parent; g = {'__file__': str(O / 'phan_tich_v16.py'), '__name__': 'v16'}; exec(compile((O / 'phan_tich_v16.py').read_text(encoding='utf-8').split('# ---- không đệm so với 15%')[0], 'v16', 'exec'), g); A, y, giu, L, X, du = [g[k] for k in ('A', 'y', 'giu', 'L', 'X', 'du')]
J = lambda t: json.loads((O / t).read_text(encoding='utf-8')); N, U = J('so_lieu_v10.json'), J('so_lieu_v15.json'); T3 = ('c9', 'c53', 'ser'); ra = {}
# ---- đệm 100% ở 53 vị trí: gộp sai số giữa vị trí kiểm với sai số jackknife giữa mười vị trí học, bậc tự do Satterthwaite
def gop(q, jk): se = (q['kt95'][1] - q['tb']) / stats.t.ppf(.975, q['n'] - 1 if 'n' in q else 52); t = (se ** 2 + jk ** 2) ** .5; df = t ** 4 / (se ** 4 / 52 + jk ** 4 / 9); h = stats.t.ppf(.975, df) * t; return dict(tb=q['tb'], kt95=[q['tb'] - h, q['tb'] + h], sai_so=t, bac=df, p=float(2 * stats.t.sf(abs(q['tb']) / t, df)), p_bac9=float(2 * stats.t.sf(abs(q['tb']) / t, 9)))
ra['ca_hai_nguon'] = {m: gop(N['c53'][m]['so_p15']['p100'], U['S'][m]['bo']['p100']['jackknife']) for m in 'bsrc'}
# ---- vùng hay dùng, 10 đến 25%: mức đổi lớn nhất so với 15%; mức 10% có trong lề một điểm không
q = lambda t, m, v: N[t][m]['so_p15'][v]; ra['hay_dung'] = dict(lon_nhat=max(abs(q(t, m, v)['tb']) for t in T3 for m in 'bsrc' for v in ('p10', 'p20', 'p25')), dat_10={t: {m: q(t, m, 'p10')['kt90'][0] > -1 for m in 'bsrc'} for t in T3}, dat_khac={v: sum(q(t, m, v)['kt90'][0] > -1 for t in T3 for m in 'bsrc') for v in ('p0', 'p5', 'p10', 'p20', 'p25', 'p40', 'p60', 'p100')})
# ---- bước nào làm hai bộ khác nhau: Serengeti trừ 53 vị trí Caltech, khoảng Welch
def welch(a, b, na=44, nb=53): sa, sb = [(z['kt95'][1] - z['tb']) / stats.t.ppf(.975, n - 1) for z, n in ((a, na), (b, nb))]; s = (sa ** 2 + sb ** 2) ** .5; h = stats.t.ppf(.975, s ** 4 / (sa ** 4 / (na - 1) + sb ** 4 / (nb - 1))) * s; d = a['tb'] - b['tb']; return dict(tb=d, kt95=[d - h, d + h])
ra['lech_buoc'] = {k: {m: welch(N['ser'][m]['tach'][k], N['c53'][m]['tach'][k]) for m in 'bsrc'} for k in ('chi_tiet', 'co_nho', 'nen', 'tong')}
# ---- nền thật (nền thật trừ viền xám ở mức 100%) giúp bao nhiêu loài, và có đi với việc sống theo đàn không. Loài có từ 20 vùng kiểm
ra['theo_loai'] = {}
for t in ('ser', 'c53'):
    k = giu[t]; yy = y[t][k]; lop = [c for c in range(len(L[t])) if (yy == c).sum() >= 20]; im = collections.Counter(r['img'] for r in X[t]); dan = np.array([im[r['img']] > 1 for r in X[t]])[k]; ra['theo_loai'][t] = dict(so_loai=len(lop))
    for m in 'bsrc':
        xam = A(5, f'e5_{m}_k100.npy') if t == 'ser' else A(3 if m == 'c' else 2, f'moi_{m}_k100.npy'); d = 100 * ((du(m, 'p100', t) == y[t]).mean(0) - (xam.astype(int) == y[t]).mean(0))[k]; e = {str(L[t][c]): float(d[yy == c].mean()) for c in lop}; r = stats.spearmanr([dan[yy == c].mean() for c in lop], list(e.values())); ra['theo_loai'][t][m] = dict(duoc_loi=sum(v > 0 for v in e.values()), rho=float(r[0]), p=float(r[1]), tung_loai=e)
ra['518_khong_dem'] = {f'{m}_{t}': U['N'][m][t]['so_p15']['p0'] for m in 'bs' for t in T3}; ra['nguon'] = N['nguon']
(O / 'so_lieu_v17.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8'); sys.stdout.reconfigure(encoding='utf-8'); s = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['tb'], *q['kt95'])
print('gộp hai nguồn sai số', {m: (s(z), 'p %.3f' % z['p'], 'p với 9 bậc %.3f' % z['p_bac9']) for m, z in ra['ca_hai_nguon'].items()}); print('vùng hay dùng', ra['hay_dung']); print('lệch từng bước', {k: {m: s(z) for m, z in v.items()} for k, v in ra['lech_buoc'].items()}); print('theo loài', {t: {m: (z['duoc_loi'], round(z['rho'], 2), round(z['p'], 4)) if isinstance(z, dict) else z for m, z in v.items()} for t, v in ra['theo_loai'].items()}); print('518 px không đệm', {k: s(z) for k, z in ra['518_khong_dem'].items()})
