# Đợt 9: phóng chính vùng cắt đệm 100% ở 224 px lên 518 px, không thêm chi tiết. Cách đọc chốt trước khi chạy, ở ô đầu 1_notebook/dot9_phong_anh.ipynb. Tính từ dự đoán thô rồi so với tk9.json của notebook.   python phan_tich_v20.py  ->  so_lieu_v20.json
import io, json, sys, zipfile, numpy as np; from pathlib import Path
O = Path(__file__).resolve().parent; g = {'__file__': str(O / 'phan_tich_v16.py'), '__name__': 'v16'}; exec(compile((O / 'phan_tich_v16.py').read_text(encoding='utf-8').split('# ---- không đệm so với 15%')[0], 'v16', 'exec'), g); X, y, i9, giu, vt, tom, du = [g[k] for k in ('X', 'y', 'i9', 'giu', 'vt', 'tom', 'du')]
Z = zipfile.ZipFile(O.parent / '2_du_lieu_ket_qua' / 'DG11_dot9.zip'); A9 = lambda t: np.load(io.BytesIO(Z.read(f'kq/{t}.npy'))); J9 = lambda t: json.loads(Z.read(f'kq/{t}.json'))
assert J9('ds_moi') == X['c53'] and [r for r in J9('ds_ser') if r['split'] == 'kiem'] == X['ser'] and not J9('ser_thieu_anh')
DS = J9('ds'); TE = [r for r in DS if r['split'] != 'train']; assert [r for r in TE if r['split'] == 'trans_test'] == X['c9']
def moi(m, v, t): a = A9(f'{dict(c9="p", c53="m", ser="e")[t]}9_{m}_{v}'); return (a if t != 'c9' or a.shape[1] == len(X['c9']) else a[:, i9]).astype(int)
dg = lambda p, t: (p == y[t]).mean(0); ra = {'phong': {}}
for t in ('c9', 'c53', 'ser'):
    H = {}
    for m, b in (('x', 'b'), ('y', 's')):
        h = moi(m, 'h100', t); c = {k: dg(q, t) for k, q in dict(h=h, n100=du(b, 'p100', t), n15=du(b, 'p15', t), l100=du(m, 'p100', t), l15=du(m, 'p15', t)).items()}; assert h.shape == (10, len(X[t]))
        H[m] = dict(phong_to=c['h'] - c['n100'], chi_tiet=c['l100'] - c['h'], tong=c['l100'] - c['n100'], so_224_15=c['h'] - c['n15'], so_518_15=c['h'] - c['l15'], mat_224=c['n100'] - c['n15']); q = {k: tom(vt(t, d)) for k, d in H[m].items()}; q['phan_tram_phong_to'] = 100 * q['phong_to']['tb'] / q['tong']['tb']; q['acc'] = float(vt(t, c['h']).mean()); q['acc_gop'] = float(100 * c['h'].mean()); q['so_duong'] = int((vt(t, H[m]['phong_to']) > 0).sum()); ra['phong'].setdefault(t, {})[b] = q
    ra['phong'][t]['tb'] = {k: tom(vt(t, (H['x'][k] + H['y'][k]) / 2)) for k in H['x']}
a, b = (float(100 * dg(p, 'ser').mean()) for p in (moi('y', 'p100', 'ser'), du('y', 'p100', 'ser'))); ra['kiem_may'] = dict(chay_lai=a, dot_truoc=b, giong_tung_du_doan=float(100 * (moi('y', 'p100', 'ser') == du('y', 'p100', 'ser')).mean())); assert abs(a - b) <= .3
T = J9('tk9'); lech = max(abs(ra['phong'][t][b][k]['tb'] - T[u][m][k]['tb']) + max(abs(p - q) for p, q in zip(ra['phong'][t][b][k]['kt95'], T[u][m][k]['kt95'])) for t, u in (('c9', 'gtt'), ('c53', 'moi'), ('ser', 'ser')) for m, b in (('x', 'b'), ('y', 's')) for k in ('phong_to', 'chi_tiet', 'tong'))
(O / 'so_lieu_v20.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8'); sys.stdout.reconfigure(encoding='utf-8'); s = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['tb'], *q['kt95'])
print('kiểm máy', ra['kiem_may'], '| lệch lớn nhất so với tk9.json: %.1e' % lech)
for t, z in ra['phong'].items():
    for b, q in z.items(): print(t, b, *([f"acc {q['acc']:.2f}, phóng to chiếm {q['phan_tram_phong_to']:.0f}%, {q['so_duong']} vị trí tăng"] if b != 'tb' else []), {k: s(v) for k, v in q.items() if isinstance(v, dict)})
