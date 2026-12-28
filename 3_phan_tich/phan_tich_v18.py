# Phép tính thêm: điểm ảnh trên con vật so với lượng nền, chênh lệch hai bộ ảnh kèm sai số vị trí học, thua so với độ rộng tốt nhất.   python phan_tich_v18.py  ->  so_lieu_v18.json
import json, sys, numpy as np; from pathlib import Path; from scipy import stats
O = Path(__file__).resolve().parent; g = {'__file__': str(O / 'phan_tich_v16.py'), '__name__': 'v16'}; exec(compile((O / 'phan_tich_v16.py').read_text(encoding='utf-8').split('# ---- không đệm so với 15%')[0], 'v16', 'exec'), g); A, y, i9, X, giu, vt, tom, ch, du = [g[k] for k in ('A', 'y', 'i9', 'X', 'giu', 'vt', 'tom', 'ch', 'du')]
J = lambda t: json.loads((O / t).read_text(encoding='utf-8')); N, U = J('so_lieu_v10.json'), J('so_lieu_v15.json'); T3 = ('c9', 'c53', 'ser'); P9 = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; ra = {}
# ---- điểm ảnh trên con vật. Cạnh khung sau khi thu nhỏ = cạnh ảnh vào / (1 + 2α): 224 px ở 0,15 là 172; 224 px ở 1,00 là 75; 518 px ở 1,00 là 173
ra['canh_khung'] = {f'{s}_{a}': s / (1 + 2 * a) for s in (224, 518) for a in (.15, 1.)}
ra['them_diem_anh'] = {t: {m: U['N'][m][t]['cung_muc']['p100'] for m in 'bs'} for t in T3}   # cùng vùng cắt 100%, 75 lên 173 điểm ảnh
ra['them_nen'] = {t: {m: U['518'][m][t]['cung_co'] for m in 'bs'} for t in T3}   # cùng khoảng 172 điểm ảnh, cắt từ 15% ra 100%
ra['anh_to_15'] = {t: {m: U['N'][m][t]['cung_muc']['p15'] for m in 'bs'} for t in T3}   # cùng vùng cắt 15%, ảnh vào 224 lên 518
# ---- mức chênh giữa hai bộ ảnh ở 100%, cộng thêm sai số jackknife của mười vị trí học Caltech
def gop(m):
    q = N['ser']['hon_caltech']['moi_vung'][m]; se = [(z['kt95'][1] - z['tb']) / stats.t.ppf(.975, z['n'] - 1) for z in (N['ser'][m]['so_p15']['p100'], N['c53'][m]['so_p15']['p100'])]; jk = U['S'][m]['bo']['p100']['jackknife']; s = (se[0] ** 2 + se[1] ** 2 + jk ** 2) ** .5; df = s ** 4 / (se[0] ** 4 / 43 + se[1] ** 4 / 52 + jk ** 4 / 9); h = stats.t.ppf(.975, df) * s; return dict(tb=q['tb'], kt95=[q['tb'] - h, q['tb'] + h], bac=df, p=float(2 * stats.t.sf(q['tb'] / s, df)))
ra['lech_bo'] = {m: gop(m) for m in 'bsr'}
# ---- thua so với độ rộng tốt nhất của từng mạng, bốn mạng chính × ba nhóm vị trí. Mức tốt nhất nhìn từ chính tập kiểm nên lạc quan
R = {v: [max(N[t][m]['acc'].values()) - N[t][m]['acc'][v] for t in T3 for m in 'bsrc'] for v in P9}; ra['thua'] = {v: dict(tb=float(np.mean(r)), lon=float(max(r))) for v, r in R.items()}
# ---- ảnh nguyên khung, không cắt (đợt 2, ba mạng, chỉ có ở Caltech); cạnh khung khi thu cả ảnh về 224 px
nk = lambda m, t: A(2, f'pred2_{m}_full.npy')[:, i9] if t == 'c9' else A(2, f'moi_{m}_full.npy'); dung = lambda p, t: (p.astype(int) == y[t]).mean(0)
ra['nguyen_khung'] = {t: {m: dict(acc=float(vt(t, dung(nk(m, t), t)).mean()), so_p15=tom(vt(t, dung(nk(m, t), t) - dung(du(m, 'p15', t), t))), so_p100=tom(vt(t, dung(nk(m, t), t) - dung(du(m, 'p100', t), t)))) for m in 'bsr'} for t in ('c9', 'c53')}
ra['canh_nguyen_khung'] = {t: float(np.median([224 * (r['box'][2] * r['box'][3] / (r['W'] * r['H'])) ** .5 for r, k in zip(X[t], giu[t]) if k])) for t in ('c9', 'c53')}
(O / 'so_lieu_v18.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8'); sys.stdout.reconfigure(encoding='utf-8'); s = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['tb'], *q['kt95'])
print('ảnh nguyên khung', {t: {m: ('%.2f' % z['acc'], 'so 15%', s(z['so_p15']), 'so 100%', s(z['so_p100'])) for m, z in q.items()} for t, q in ra['nguyen_khung'].items()}, 'cạnh khung, trung vị', ra['canh_nguyen_khung']); print('cạnh khung', ra['canh_khung']); [print(k, {t: {m: s(q) for m, q in z.items()} for t, z in ra[k].items()}) for k in ('them_diem_anh', 'them_nen', 'anh_to_15')]; print('lệch hai bộ', {m: (s(z), 'p %.3f' % z['p']) for m, z in ra['lech_bo'].items()}); print('thua mức tốt nhất', {v: '%.2f, lớn nhất %.2f' % (z['tb'], z['lon']) for v, z in ra['thua'].items()})
