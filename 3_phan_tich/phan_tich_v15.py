# Đợt 7 (độ rộng ngẫu nhiên, ảnh 518 px đủ năm mức, tốc độ học chọn ở 100%, cắt vuông, làm mờ, bỏ từng vị trí học), cộng mọi số của đợt 6. Không dùng mã thống kê của notebook.   python phan_tich_v15.py  ->  so_lieu_v15.json
from pathlib import Path; import contextlib, sys
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; MA = (O / 'phan_tich_v12.py').read_text(encoding='utf-8')
for a, b in (("Z = {k: zipfile.ZipFile(O.parent / '2_du_lieu_ket_qua' / f'DG11_dot{k}.zip') for k in (2, 3, 5, 6)}", "Z = {k: zipfile.ZipFile(O.parent / '2_du_lieu_ket_qua' / f'DG11_dot{k}.zip') for k in (2, 3, 5, 6, 7)}"), ("(O / 'so_lieu_v12.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8')", ''), ('for k, z in ra.items(): di(z, 0, k) if k != \'dau\' else None', '')): assert MA.count(a) == 1, a[:60]; MA = MA.replace(a, b)
exec(compile(MA, 'phan_tich_v12.py', 'exec')); U12 = json.loads((O / 'so_lieu_v12.json').read_text(encoding='utf-8'))   # từ đây có đủ hàm của v12: nh, dung, ch, vt, tom, bau, gop, F, X...
def khac(a, b, d=''): return [w for k in a for w in khac(a[k], b[k], f'{d}/{k}')] if isinstance(a, dict) else [] if a == b or isinstance(a, float) and abs(a - b) < 1e-9 else [w for i, (x, y) in enumerate(zip(a, b)) for w in khac(x, y, f'{d}/{i}')] if isinstance(a, list) and len(a) == len(b) else [d]
print('khác so_lieu_v12.json ở:', sorted({'/'.join(k.split('/')[:4]) for k in khac(U12, json.loads(json.dumps(ra)))}))   # chỉ được khác ở LoRA, Serengeti
T3, K7 = ('c53', 'c9', 'ser'), dict(c53='m7', c9='p7', ser='e7'); y = {t: F[t].y.to_numpy() for t in T3}; BO = lambda t: 'ser' if t == 'ser' else 'cal'; ro_ = lambda q: 'rõ' if q['kt95'][0] * q['kt95'][1] > 0 else 'không rõ'
assert [r['id'] for r in Q] == [r['id'] for r in J(7, 'ds_moi.json')] and [r['id'] for r in SK] == [r['id'] for r in J(7, 'ds_ser.json') if r['split'] == 'kiem'] and [r['id'] for r in X['c9']] == [r['id'] for r in J(7, 'ds_gtt.json')]
npz = lambda t, k: A(7, t)[k]; d7 = lambda t, m, v: (A(7, f'{K7[t]}_{m}_{v}.npy') == y[t]).mean(0)
# ---- mức 40% của mọi mạng (Bảng 2)
ra['muc40'] = {m: {t: tom(vt(t, ch(m, 'p40', t))) for t in T3} for m in 'sbvrlcSR'}
# ---- M: một mạng học với α ngẫu nhiên; H7
ng = lru_cache(None)(lambda m, v, t: np.mean([npz(f'ng_{m.lower()}_{BO(t)}_{s}.npz', f'nhan_{KEY[t]}_{v}') == y[t] for s in range(3)], 0)); ngx = lru_cache(None)(lambda m, t: np.mean([sum(npz(f'ng_{m.lower()}_{BO(t)}_{s}.npz', f'{KEY[t]}_{v}').astype(np.float32) for v in P4).argmax(1) == y[t] for s in range(3)], 0))
hs = lambda f: np.mean([f(m) for m in 'SR'], 0)   # trung bình hai mạng học lại
ra['M'] = {m: {t: dict(acc={v: float(vt(t, ng(m, v, t)).mean()) for v in P4}, hon_15=tom(vt(t, ng(m, 'p15', t)) - vt(t, dung(m, 'p15', t))), m100=tom(vt(t, ng(m, 'p100', t)) - vt(t, ng(m, 'p15', t))), p40=tom(vt(t, ng(m, 'p40', t)) - vt(t, ng(m, 'p15', t))), hon_gop=tom(vt(t, ng(m, 'p15', t)) - vt(t, gop(m, t))), cung_muc={v: tom(vt(t, ng(m, v, t)) - vt(t, dung(m, v, t))) for v in P4}, gop_hon_15=tom(vt(t, ngx(m, t)) - vt(t, dung(m, 'p15', t))), gop_hon_gop=tom(vt(t, ngx(m, t)) - vt(t, gop(m, t))), nhe_hon=tom((vt(t, ng(m, 'p100', t)) - vt(t, ng(m, 'p15', t))) - vt(t, ch(m, 'p100', t)))) for t in T3} for m in 'SR'}
ra['H7'] = {f'{m}_{t}': dict(can_duoi90=ra['M'][m][t]['hon_15']['kt90'][0], dat=ra['M'][m][t]['hon_15']['kt90'][0] > -1) for m in 'SR' for t in ('c53', 'ser')}; ra['H7']['dat'] = all(z['dat'] for z in ra['H7'].values())
ra['bang4_hoc_lai'] = {t: dict(co_dinh=float(hs(lambda m: vt(t, dung(m, 'p15', t))).mean()), ngau_nhien=tom(hs(lambda m: vt(t, ng(m, 'p15', t)) - vt(t, dung(m, 'p15', t)))), gop=tom(hs(lambda m: vt(t, gop(m, t)) - vt(t, dung(m, 'p15', t)))), nn_hon_gop=tom(hs(lambda m: vt(t, ng(m, 'p15', t)) - vt(t, gop(m, t))))) for t in T3}
# ---- N: ảnh 518 px đủ năm mức
n5 = lru_cache(None)(lambda m, v, t: d7(t, m, v) if v in ('p0', 'p40', 'p60') else dung(m, v, t)); GOC = dict(x='b', y='s')
ra['N'] = {GOC[m]: {t: dict(acc={v: float(vt(t, n5(m, v, t)).mean()) for v in P5}, so_p15={v: tom(vt(t, n5(m, v, t)) - vt(t, n5(m, 'p15', t))) for v in P5 if v != 'p15'}, hon_phieu={v: tom(vt(t, n5(m, v, t)) - vt(t, bau(GOC[m], t, 'rong'))) for v in P5}, hon_224={v: tom(vt(t, n5(m, v, t)) - vt(t, dung(GOC[m], 'p15', t))) for v in P5}, cung_muc={v: tom(vt(t, n5(m, v, t)) - vt(t, dung(GOC[m], v, t))) for v in P5}) for t in T3} for m in 'xy'}
hb = lambda f: np.mean([f(m) for m in 'xy'], 0); ra['bang4_518'] = {t: dict(co_dinh=float(hb(lambda m: vt(t, dung(GOC[m], 'p15', t))).mean()), rong={v: tom(hb(lambda m: vt(t, n5(m, v, t)) - vt(t, dung(GOC[m], 'p15', t)))) for v in P5}, phieu=tom(hb(lambda m: vt(t, bau(GOC[m], t, 'rong')) - vt(t, dung(GOC[m], 'p15', t))))) for t in T3}
flops = lambda n, d: 12 * n * d * d + 2 * n * n * d; ra['gia_518'] = {m: flops(1370, d) / flops(257, d) for m, d in (('b', 768), ('s', 384))}   # số phép tính của một khối transformer, 1.370 so với 257 mảnh ảnh
# ---- P: tốc độ học chọn ở chính mức 100%
LG = {f'{m}_{b_}_{n}': {z['lr']: z['diem'] for l in ten[7] if l.startswith(f'kq/lr{n}_{m}_{b_}_') for z in [J(7, l[3:])]} | (ra['lr'][f'{m}_{b_}'] if n == '15' else {}) for m in 'sr' for b_ in ('cal', 'ser') for n in ('15', '100')}; ra['P'] = dict(luoi=LG, chon={k: max(z, key=z.get) for k, z in LG.items()}, dau_mut={k: max(z, key=z.get) in (min(z), max(z)) for k, z in LG.items()})
lai = lambda t: np.mean([npz(f'lai_s_{BO(t)}_p100_{s}.npz', f'nhan_{KEY[t]}') == y[t] for s in range(3)], 0); ra['P']['S'] = {t: tom(vt(t, lai(t)) - vt(t, dung('S', 'p15', t))) for t in ('c53', 'c9')}
# ---- Q: cắt vuông; nhóm con là các vùng có cửa sổ vuông 100% không bị chặn ở cạnh ngắn của ảnh
O_ = {}
for t in T3: b_ = np.array([r['box'] for r in X[t]], float); w_ = np.array([[r['W'], r['H']] for r in X[t]], float); O_[t] = dict(tu_do=3 * b_[:, 2:].max(1) <= w_.min(1), dai=b_[:, 2:].max(1) > w_.min(1), vuong=(b_[:, 2] / b_[:, 3] >= .8) & (b_[:, 2] / b_[:, 3] <= 1.25))
ngan = {t: 1 if t == 'c9' else 20 for t in T3}
ra['Q'] = {m: {t: dict(vuong=tom(vt(t, d7(t, m, 'q100') - d7(t, m, 'q15'))), meo=tom(vt(t, ch(m, 'p100', t))), vuong_tru_meo=tom(vt(t, d7(t, m, 'q100') - d7(t, m, 'q15') - ch(m, 'p100', t))), hon_meo_15=tom(vt(t, d7(t, m, 'q15') - dung(m, 'p15', t))), hon_meo_100=tom(vt(t, d7(t, m, 'q100') - dung(m, 'p100', t))), tu_do=tom(vt(t, d7(t, m, 'q100') - d7(t, m, 'q15'), O_[t]['tu_do'], ngan[t])), tu_do_meo=tom(vt(t, ch(m, 'p100', t), O_[t]['tu_do'], ngan[t]))) for t in T3} for m in M4}
ra['Q_ti_le'] = {t: dict(chan=100 * float((~O_[t]['tu_do'])[F[t].giu].mean()), dai=100 * float(O_[t]['dai'][F[t].giu].mean())) for t in T3}; ra['gan_vuong'] = {m: {t: tom(vt(t, ch(m, 'p100', t), O_[t]['vuong'], 5)) for t in T3} for m in M4}
# ---- R: ngoài khung 15% là nền làm mờ, viền xám, nền thật; nền của vị trí khác (đợt 5) lấy ở so_lieu_v10.json
xam = lru_cache(None)(lambda m, t: (A(5, f'e5_{m}_k100.npy') == y[t]).mean(0) if t == 'ser' else (A(3 if m == 'c' else 2, f'moi_{m}_k100.npy') == y[t]).mean(0) if t == 'c53' else (A(3 if m == 'c' else 2, f'pred2_{m}_k100.npy')[:, i9] == y[t]).mean(0))
ra['R'] = {m: {t: dict(mo_xam=tom(vt(t, d7(t, m, 'm100') - xam(m, t))), that_mo=tom(vt(t, dung(m, 'p100', t) - d7(t, m, 'm100'))), that_xam=tom(vt(t, dung(m, 'p100', t) - xam(m, t))), mo_15=tom(vt(t, d7(t, m, 'm100') - dung(m, 'p15', t)))) for t in T3} for m in M4}
# ---- S: ảnh học thu nhỏ cùng cách với ảnh kiểm; bỏ lần lượt từng vị trí học
s7 = lru_cache(None)(lambda m, v: (A(7, f's7_{m}_{v}.npy') == y['c53']).mean(0)); ra['S'] = {}
for m in M4:
    B7 = {v: A(7, f'b7_{m}_{v}.npy') == y['c53'] for v in ('p15', 'p40', 'p100')}; assert B7['p100'].shape[:2] == (10, 3); ra['S'][m] = dict(acc=float(vt('c53', s7(m, 'p15')).mean()), so_p15={v: tom(vt('c53', s7(m, v) - s7(m, 'p15'))) for v in ('p0', 'p40', 'p100')}, tru_cu={v: tom(vt('c53', s7(m, v) - s7(m, 'p15') - ch(m, v, 'c53'))) for v in ('p0', 'p40', 'p100')}, bo={})
    for v in ('p40', 'p100'):
        e = np.array([[vt('c53', B7[v][i, s].astype(float) - B7['p15'][i, s]).mean() for s in range(3)] for i in range(10)]); d_ = e.mean(1); sai_so = float((.9 * ((d_ - d_.mean()) ** 2).sum()) ** .5); g = ra['S'][m]['so_p15'][v]['tb']; h = stats.t.ppf(.975, 9) * sai_so
        nhieu = float(e.var(1, ddof=1).mean() / 3); ra['S'][m]['bo'][v] = dict(tung_lan=d_.tolist(), nho=float(d_.min()), lon=float(d_.max()), jackknife=sai_so, kt95_vi_tri_hoc=[g - h, g + h], jackknife_tru_nhieu_seed=max(0., sai_so ** 2 - .9 * 9 * nhieu) ** .5, jackknife_do_seed=(.9 * 9 * nhieu) ** .5, p_vi_tri=float(stats.f_oneway(*e).pvalue))   # do_seed: cỡ sai số jackknife nếu mười lần bỏ chỉ khác nhau vì seed
# ---- F1 của các loài ít ảnh học ở Serengeti; F1 theo lớp ở 53 vị trí đã có trong ra['f1']
hoc = collections.Counter(np.searchsorted(LS, [r['cat'] for r in RS if r['split'] == 'train']).tolist()); k_ = F['ser'].giu.to_numpy(); ys = y['ser'][k_]; lp = [c for c in np.unique(ys) if (ys == c).sum() >= 20]; hiem = np.array([hoc[c] < 200 for c in lp])
ra['f1_hiem'] = {m: dict(hiem=float((f1(m, 'p100', 'ser') - f1(m, 'p15', 'ser'))[hiem].mean()), con_lai=float((f1(m, 'p100', 'ser') - f1(m, 'p15', 'ser'))[~hiem].mean()), so_loai=int(hiem.sum())) for m in M4}; ra['f1_tang'] = {t: {m: int((f1(m, 'p100', t) > f1(m, 'p15', t)).sum()) for m in M4} for t in ('c53', 'ser')}
(O / 'so_lieu_v15.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8')
for k in ('bang2', 'muc40', 'lora', 'hon_caltech_hoc_lai', 'M', 'H7', 'bang4_hoc_lai', 'N', 'bang4_518', 'gia_518', 'P', 'Q', 'Q_ti_le', 'gan_vuong', 'R', 'S', 'f1', 'f1_tang', 'f1_hiem'): print(); di(ra[k], 0, '## ' + k)
# ---- so với tệp thống kê của notebook đợt 7
K = J(7, 'tk7.json'); sai, dem, to_ = [], 0, 0.; NT = dict(c53='moi', c9='gtt', ser='ser')
def sq(n, a, b): [so((n, k, i), a[k][i], b[k][i]) for k in ('kt95', 'kt90') for i in (0, 1)]
for t in T3:
    for m in 'SR': k = K['M'][m.lower()][NT[t]]; r_ = ra['M'][m][t]; [sq((m, t, a), r_[a], k[b]) for a, b in (('hon_15', 'hon_co_dinh_15'), ('hon_gop', 'hon_gop'))]; sq((m, t), r_['m100'], k['so_p15']['p100']); [so((m, t, v), r_['acc'][v], k['acc'][v]) for v in P4]
    for m in 'xy': k = K['N'][m][NT[t]]; r_ = ra['N'][GOC[m]][t]; [sq((m, t, v), r_['so_p15'][v], k['so_p15'][v]) for v in r_['so_p15']]; [sq((m, t, v, 'phiếu'), r_['hon_phieu'][v], k['hon_phieu'][v]) for v in P5]
    for m in M4: k = K['QR'][m][NT[t]]; [sq((m, t, a), z, k[b]) for a, z, b in (('q', ra['Q'][m][t]['vuong'], 'vuong'), ('meo', ra['Q'][m][t]['meo'], 'cu'), ('mx', ra['R'][m][t]['mo_xam'], 'mo_hon_xam'), ('tm', ra['R'][m][t]['that_mo'], 'that_hon_mo'), ('tx', ra['R'][m][t]['that_xam'], 'that_hon_xam'))]
for t in ('c53', 'c9'): sq(('P', t), ra['P']['S'][t], K['P']['s_cal'][NT[t]]['chon_o_100'])
for m in M4: [sq(('S', m, v), ra['S'][m]['so_p15'][v], K['S'][m]['so_p15'][v]) for v in ('p0', 'p40', 'p100')]; so(('jk', m), ra['S'][m]['bo']['p100']['jackknife'], K['S'][m]['bo_vi_tri_hoc']['sai_so_jackknife'])
print('\nso với tk7.json:', dem, 'số, lệch nhiều nhất %.4f điểm, quá 0,03:' % to_, len(sai), sai[:6]); assert not sai
