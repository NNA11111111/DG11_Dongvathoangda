# Phép tính thêm: thua so với độ rộng tốt nhất ở từng mức, ảnh 518 px ở đệm 15%, học với độ rộng ngẫu nhiên rồi kiểm ở 100%, viền mờ, cạnh con vật khi cắt vuông, chọn độ rộng theo cỡ con vật.   python phan_tich_v21.py  ->  so_lieu_v21.json
import json, sys, numpy as np, pandas as pd; from pathlib import Path
O = Path(__file__).resolve().parent; g = {'__file__': str(O / 'phan_tich_v16.py'), '__name__': 'v16'}; exec(compile((O / 'phan_tich_v16.py').read_text(encoding='utf-8').split('# ---- không đệm so với 15%')[0], 'v16', 'exec'), g); A, y, i9, X, giu, vt, tom, ch, du, DS, RS, LS, lo, IT = [g[k] for k in ('A', 'y', 'i9', 'X', 'giu', 'vt', 'tom', 'ch', 'du', 'DS', 'RS', 'LS', 'lo', 'IT')]
import io, zipfile; Z9 = zipfile.ZipFile(O.parent / '2_du_lieu_ket_qua' / 'DG11_dot9.zip'); T3 = ('c9', 'c53', 'ser'); P9 = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; dg = lambda p, t: (p.astype(int) == y[t]).mean(0); ra = {}
# ---- 1. thua so với độ rộng tốt nhất của từng mạng (mức tốt nhất nhìn từ chính tập kiểm), gộp theo hai cách: ba nhóm vị trí ngang nhau, hoặc hai bộ ảnh ngang nhau (53 và 44 vị trí)
AC = {t: {m: {v: float(vt(t, dg(du(m, v, t), t)).mean()) for v in P9} for m in 'bsrc'} for t in T3}; R = {v: {t: float(np.mean([max(AC[t][m].values()) - AC[t][m][v] for m in 'bsrc'])) for t in T3} for v in P9}
ra['thua'] = {v: dict(r, ba_nhom=float(np.mean([r[t] for t in T3])), hai_bo=(r['c53'] + r['ser']) / 2) for v, r in R.items()}
# ---- 2. ảnh vào 518 px lợi bao nhiêu ở đệm 15%, và phần lợi riêng của đệm 100% (hiệu của hai mức lợi)
def moi9(m, t): a = np.load(io.BytesIO(Z9.read(f"kq/{dict(c9='p', c53='m', ser='e')[t]}9_{m}_h100.npy"))); return a if t != 'c9' or a.shape[1] == len(X['c9']) else a[:, i9]
ra['518'] = {}
for t in T3:
    H = {}
    for m, b in (('x', 'b'), ('y', 's')):
        l15 = dg(du(m, 'p15', t), t) - dg(du(b, 'p15', t), t); l100 = dg(du(m, 'p100', t), t) - dg(du(b, 'p100', t), t); h100 = dg(moi9(m, t), t) - dg(du(b, 'p100', t), t); H[b] = dict(loi_15=l15, loi_100=l100, rieng=l100 - l15, rieng_phong=h100 - l15)
    ra['518'][t] = {b: {k: tom(vt(t, d)) for k, d in q.items()} for b, q in H.items()}
# ---- 3. mạng học với α ngẫu nhiên (từ 0 đến 1, đổi mỗi lượt), kiểm ở 100% so với kiểm ở 15%: con vật to nhỏ đủ cỡ lúc học thì mức mất còn bao nhiêu
KEY, BO = g['KEY'], g['BO']; ng = lambda m, v, t: np.stack([A(7, f'ng_{m.lower()}_{BO(t)}_{s}.npz')[f'nhan_{KEY[t]}_{v}'] for s in range(3)])
ra['ngau_nhien'] = {t: {m: dict(mat=tom(vt(t, dg(ng(m, 'p100', t), t) - dg(ng(m, 'p15', t), t))), mat_co_dinh=tom(vt(t, ch(m, 'p100', 'p15', t))), nhe_hon=tom(vt(t, dg(ng(m, 'p100', t), t) - dg(ng(m, 'p15', t), t) - ch(m, 'p100', 'p15', t)))) for m in 'SR'} for t in T3}
# ---- 4. con vật nhỏ đi, đo bằng viền xám và bằng viền mờ: cùng trừ đi mức 15% đã giảm chi tiết (d100)
def d100(m, t): return A(5, f'e5_{m}_d100.npy') if t == 'ser' else A(3 if m == 'c' else 2, f'moi_{m}_d100.npy') if t == 'c53' else A(3 if m == 'c' else 2, f'pred2_{m}_d100.npy')[:, i9]
def k100(m, t): return A(5, f'e5_{m}_k100.npy') if t == 'ser' else A(3 if m == 'c' else 2, f'moi_{m}_k100.npy') if t == 'c53' else A(3 if m == 'c' else 2, f'pred2_{m}_k100.npy')[:, i9]
m100 = lambda m, t: g['bang5'](7, m, 'm100', t)
ra['nho_di'] = {t: {m: dict(xam=tom(vt(t, dg(k100(m, t), t) - dg(d100(m, t), t))), mo=tom(vt(t, dg(m100(m, t), t) - dg(d100(m, t), t)))) for m in 'bsrc'} for t in T3}
# ---- 5. cạnh con vật trong ảnh vào (căn bậc hai diện tích khung, 224 px), cắt theo khung và cắt vuông; trung vị ở các vị trí được tính
def canh(r, a, vuong):
    x0, y0, w, h = r['box']; W, H = r['W'], r['H']
    if vuong: s = min((1 + 2 * a) * max(w, h), W, H); return 224 * (w * h) ** .5 / s
    cw = min(W, x0 + (1 + a) * w) - max(0, x0 - a * w); chh = min(H, y0 + (1 + a) * h) - max(0, y0 - a * h); return 224 * (w * h / (cw * chh)) ** .5
ra['canh'] = {t: {f"{'q' if q else 'p'}{int(100 * a)}": float(np.median([canh(r, a, q) for r, k in zip(X[t], giu[t]) if k])) for q in (0, 1) for a in (.15, 1.)} for t in T3}
# ---- 6. chọn độ rộng theo bốn nhóm cỡ con vật, trên vị trí học để riêng; so với mức 15% và với một độ rộng chung
CO = (64, 128, 256); cd = lambda R_: np.digitize([(r['box'][2] * r['box'][3]) ** .5 * 1024 / max(r['W'], r['H']) for r in R_], CO); TRC = [r for r in DS if r['split'] == 'train']; TRS = [r for r in RS if r['split'] == 'train']; ra['theo_co'] = {}
def dung_hoc(m, bo):
    if bo == 'ser': return A(5, f'ser_{m}.npz')['trong'].mean(1)
    z = A(3 if m == 'c' else 2, f'trong_{m}.npz')['khac_vi_tri']; return z[:, :, 0, 0].mean(1)   # cấu hình dùng trong bài; độ rộng chọn được khớp với phan_tich_v7.py
def moi_vt(d, R_, k): return pd.Series(d[k]).groupby(np.array([str(r['loc']) for r in R_])[k]).mean().mean()   # mỗi vị trí học một phiếu
for t, TR_, bo in (('c9', TRC, 'cal'), ('c53', TRC, 'cal'), ('ser', TRS, 'ser')):
    nh, nk = cd(TR_), cd(X[t]); Q = {}
    for m in 'bsrc':
        D = dung_hoc(m, bo); assert D.shape == (9, len(TR_)); chung = P9[int(np.argmax([moi_vt(d, TR_, np.ones(len(nh), bool)) for d in D]))]; rieng = [P9[int(np.argmax([moi_vt(d, TR_, nh == c) for d in D]))] for c in range(4)]; DT = {v: dg(du(m, v, t), t) for v in {'p15', chung, *rieng}}; th = np.choose(nk, [DT[v] for v in rieng])
        Q[m] = dict(chung=chung, rieng=rieng, chung_15=DT[chung] - DT['p15'], co_15=th - DT['p15'], co_chung=th - DT[chung])
    ra['theo_co'][t] = {m: {k: (v if isinstance(v, (str, list)) else tom(vt(t, v))) for k, v in q.items()} for m, q in Q.items()}; ra['theo_co'][t]['tb'] = {k: tom(vt(t, sum(q[k] for q in Q.values()) / 4)) for k in ('chung_15', 'co_15', 'co_chung')}
(O / 'so_lieu_v21.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8'); sys.stdout.reconfigure(encoding='utf-8'); s = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['tb'], *q['kt95'])
print('1. thua mức tốt nhất'); [print('  ', v, {k: '%.2f' % x for k, x in r.items()}) for v, r in ra['thua'].items()]
print('2. ảnh 518'); [print('  ', t, b, {k: s(z) for k, z in q.items()}) for t, w in ra['518'].items() for b, q in w.items()]
print('3. học với α ngẫu nhiên'); [print('  ', t, m, {k: s(z) for k, z in q.items()}) for t, w in ra['ngau_nhien'].items() for m, q in w.items()]
print('4. con vật nhỏ đi, viền xám và viền mờ'); [print('  ', t, m, {k: s(z) for k, z in q.items()}) for t, w in ra['nho_di'].items() for m, q in w.items()]
print('5. cạnh con vật (px)', {t: {k: round(z) for k, z in q.items()} for t, q in ra['canh'].items()})
print('6. chọn theo cỡ'); [print('  ', t, m, {k: (z if isinstance(z, (str, list)) else s(z)) for k, z in q.items()}) for t, w in ra['theo_co'].items() for m, q in w.items()]
