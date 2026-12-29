# Đợt 1, lấy vị trí camera làm đơn vị: chênh lệch theo độ rộng, macro-F1, theo cỡ con vật, chọn độ rộng bằng cách bỏ từng vị trí.   python phan_tich_v4.py  ->  so_lieu_v4.json
import collections, datetime as dt, itertools, json, sys, numpy as np
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8')
O = Path(__file__).resolve().parent; K = (Path(sys.argv[1]) if len(sys.argv) > 1 else O.parent / '2_du_lieu_ket_qua' / 'dot1') / 'kq'; doc = lambda t: json.loads((K / t).read_text(encoding='utf-8')); BIEN = 1.0   # biên tương đương, điểm phần trăm
M = 'bsr'; P = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; V = P + ['g25', 'b25', 'full']; HEP, RONG = P[:3], P[4:]; LOP = {1: 'opossum', 3: 'raccoon', 5: 'squirrel', 6: 'bobcat', 7: 'skunk', 8: 'dog', 9: 'coyote', 10: 'rabbit', 11: 'bird', 16: 'cat', 21: 'badger', 33: 'car', 34: 'deer', 51: 'fox', 99: 'rodent'}
R = doc('ds.json'); TR = [r for r in R if r['split'] == 'train']; T = [r for r in R if r['split'] != 'train']; cl = sorted(LOP); y = np.array([cl.index(r['cat']) for r in T]); sp, sq, lo = [np.array([str(r[k]) for r in T]) for k in ('split', 'seq', 'loc')]
PR = {(m, v): np.load(K / f'pred_{m}_{v}.npy') for m in M for v in V}; OK = {k: (p == y).mean(0) for k, p in PR.items()}; L = {m: doc(f'llo_{m}.json') for m in M}; TAP = ('cis_val', 'trans_val', 'cis_test', 'trans_test')
rng = np.random.default_rng(0); ra = {'bien': BIEN}; acc = lambda m, v, s: 100 * OK[m, v][sp == s].mean(); f = float
ra['acc'] = {m: {v: {s: [f(100 * (PR[m, v][:, sp == s] == y[sp == s]).mean(1).mean()), f(100 * (PR[m, v][:, sp == s] == y[sp == s]).mean(1).std(ddof=1))] for s in TAP} for v in V} for m in M}


def holm(p):   # {tên: p} -> {tên: p hiệu chỉnh}
    o, c = {}, 0
    for i, k in enumerate(sorted(p, key=p.get)): c = max(c, min(1, (len(p) - i) * p[k])); o[k] = c
    return o
def doi_dau(D):   # kiểm định đổi dấu trên các vị trí: liệt kê hết nếu ít vị trí, lấy mẫu nếu nhiều
    n = len(D); S = np.array(list(itertools.product([1, -1], repeat=n))) if n <= 14 else np.random.default_rng(1).choice([1, -1], size=(200000, n)); p = np.mean(np.abs(S @ D) >= abs(D.sum()) - 1e-9); return f(p if n <= 14 else (p * len(S) + 1) / (len(S) + 1))
def theo_vi_tri(d, s): k = sp == s; return np.array([100 * d[k & (lo == l)].mean() for l in sorted(set(lo[k]), key=int)])
def tom(D):
    n, tb, se = len(D), D.mean(), D.std(ddof=1) / len(D) ** .5; a, b = stats.t.ppf([.975, .95], n - 1); return dict(tb=f(tb), kt95=[f(tb - a * se), f(tb + a * se)], kt90=[f(tb - b * se), f(tb + b * se)], p=doi_dau(D), giam=[int((D < 0).sum()), n], tuong_duong=bool(tb - b * se > -BIEN and tb + b * se < BIEN))
def mau(s, g, B=2000): _, i = np.unique(g[sp == s], return_inverse=True); return i, rng.multinomial(i.max() + 1, np.full(i.max() + 1, 1 / (i.max() + 1)), size=B)
BT = {s: mau(s, sq) for s in ('cis_val', 'cis_test', 'trans_test')}
nguyen = lambda i, x: np.rint(10 * np.bincount(i, weights=x)).astype(np.int64)   # mười lần chạy nên tổng số lần đúng là số nguyên; tính bằng số nguyên thì mọi máy ra cùng một kết quả
def bs(x, s): i, W = BT[s]; return 10 * (W @ nguyen(i, x[sp == s])) / (W @ np.bincount(i))
pc = lambda x, a=95: [f(z) for z in np.percentile(x, [(100 - a) / 2, 50 + a / 2])]

# A. So với đệm 15%: vị trí là đơn vị (mỗi vị trí một phiếu), chuỗi chụp là phép kiểm phụ
ra['vi_tri'] = {}
for m in M:
    ra['vi_tri'][m] = {}
    for s in ('cis_test', 'trans_test'):
        q = {v: tom(theo_vi_tri(OK[m, v] - OK[m, 'p15'], s)) for v in V if v != 'p15'}
        for nhom in (RONG, ['g25', 'b25', 'full']): [q[v].update(p_holm=p) for v, p in holm({v: q[v]['p'] for v in nhom}).items()]
        for v in q: b = bs(OK[m, v] - OK[m, 'p15'], s); q[v].update(gop=f(acc(m, v, s) - acc(m, 'p15', s)), chuoi95=pc(b), chuoi90=pc(b, 90)); q[v]['tuong_duong_chuoi'] = q[v]['chuoi90'][0] > -BIEN and q[v]['chuoi90'][1] < BIEN
        ra['vi_tri'][m][s] = q
    ra['vi_tri'][m]['nen_xam'] = {s: tom(theo_vi_tri(OK[m, 'g25'] - OK[m, 'p25'], s)) for s in ('cis_test', 'trans_test')}; ra['vi_tri'][m]['mo'] = {s: tom(theo_vi_tri(OK[m, 'b25'] - OK[m, 'p25'], s)) for s in ('cis_test', 'trans_test')}

# B. Mất ở vị trí mới so với vị trí đã biết: theo điểm phần trăm và theo tỉ số lỗi
ra['tuong_tac'] = {}
for m in M:
    ra['tuong_tac'][m] = {}
    for v in RONG:
        e = {s: (100 - acc(m, v, s)) / (100 - acc(m, 'p15', s)) for s in ('cis_test', 'trans_test')}; b = {s: (100 - bs(OK[m, v], s), 100 - bs(OK[m, 'p15'], s)) for s in e}; a, c = theo_vi_tri(OK[m, v] - OK[m, 'p15'], 'trans_test'), theo_vi_tri(OK[m, v] - OK[m, 'p15'], 'cis_test')
        ra['tuong_tac'][m][v] = dict(diem=f((acc(m, v, 'trans_test') - acc(m, 'p15', 'trans_test')) - (acc(m, v, 'cis_test') - acc(m, 'p15', 'cis_test'))), diem95=pc((b['cis_test'][0] - b['cis_test'][1]) - (b['trans_test'][0] - b['trans_test'][1])),
            loi_cu=f(100 * (e['cis_test'] - 1)), loi_moi=f(100 * (e['trans_test'] - 1)), ti_so=f(e['trans_test'] / e['cis_test']), ti_so95=[f(z) for z in np.exp(np.percentile(np.log(b['trans_test'][0] / b['trans_test'][1]) - np.log(b['cis_test'][0] / b['cis_test'][1]), [2.5, 97.5]))], vi_tri=[f(a.mean()), f(c.mean()), f(stats.ttest_ind(a, c, equal_var=False).pvalue)])

# C. Vì sao CIS Val chọn mức rộng
tg = lambda r: dt.datetime.fromisoformat(r['date']).timestamp(); by = collections.defaultdict(list); [by[str(r['loc'])].append(tg(r)) for r in TR]; by = {k: np.array(z) for k, z in by.items()}; ngay = {(str(r['loc']), r['date'][:10]) for r in TR}; s0 = {str(r['seq']) for r in TR}
gan = np.array([np.abs(by[str(r['loc'])] - tg(r)).min() / 3600 if str(r['loc']) in by else np.inf for r in T]); cung = np.array([(str(r['loc']), r['date'][:10]) in ngay for r in T]); trung = np.isin(sq, list(s0)); C = ra['cis_val'] = {'cung_ngay': {s: f(100 * cung[sp == s].mean()) for s in ('cis_val', 'cis_test')}, 'duoi_1h': {s: f(100 * (gan[sp == s] < 1).mean()) for s in ('cis_val', 'cis_test')}, 'so_chuoi': int(len(set(sq[sp == 'cis_val']))), 'chuoi_trung': int(len(set(sq[sp == 'cis_val']) & s0)), 'chon': {}}
def dem_chon(X): c = collections.Counter(X.argmax(0).tolist()); return {P[k]: f(100 * n / X.shape[1]) for k, n in sorted(c.items())}
for m in M:
    i, W = BT['cis_val']; k = sp == 'cis_test'; _, j = np.unique(sq[k], return_inverse=True); n = C['so_chuoi']; U = np.zeros((2000, j.max() + 1), np.int64); r2 = np.random.default_rng(1)
    for z in U: z[r2.choice(j.max() + 1, n, replace=False)] = 1
    con = np.stack([(U @ nguyen(j, OK[m, v][k])) / (U @ np.bincount(j)) for v in P]); g = (sp == 'cis_val') & ~trung; rong_ = lambda d: f(sum(z for q, z in d.items() if q in ('p40', 'p60', 'p100'))); a, b = dem_chon(np.stack([bs(OK[m, v], 'cis_val') for v in P])), dem_chon(con)
    C['chon'][m] = dict(cis_val=max(P, key=lambda v: acc(m, v, 'cis_val')), bo_trung=max(P, key=lambda v: OK[m, v][g].mean()), dinh_cis_test=max(P, key=lambda v: acc(m, v, 'cis_test')), bo_vi_tri=max(P, key=lambda v: np.mean([np.mean(z) for z in L[m][v].values()])), lay_mau_cis_val=a, lay_mau_cis_test=b, rong_cis_val=rong_(a), rong_cis_test=rong_(b))
ra['quy_tac'] = {t: dict(chon={m: C['chon'][m][t] if t != 'co_dinh' else 'p15' for m in M}, acc={m: f(acc(m, C['chon'][m][t] if t != 'co_dinh' else 'p15', 'trans_test')) for m in M}) for t in ('bo_vi_tri', 'cis_val', 'dinh_cis_test', 'co_dinh')}; [q.update(tb=f(np.mean(list(q['acc'].values())))) for q in ra['quy_tac'].values()]

# D. Macro-F1 theo độ rộng (lớp có từ 20 vùng cắt trong tập) và số loài giảm
def f1(p, t, c_): return 100 * np.mean([2 * ((p == c) & (t == c)).sum() / max(1, (p == c).sum() + (t == c).sum()) for c in c_])
ra['f1'], ra['loai'] = {}, {}
for s in ('cis_test', 'trans_test', 'cis_val', 'trans_val'):
    k = sp == s; c_ = [c for c in range(15) if (y[k] == c).sum() >= 20]; ra['f1'][s] = dict(so_lop=len(c_), **{m: {v: [f(np.mean(q := [f1(p, y[k], c_) for p in PR[m, v][:, k]])), f(np.std(q, ddof=1))] for v in V} for m in M}); ra['loai'][s] = {m: {v: {LOP[cl[c]]: f(100 * (OK[m, v] - OK[m, 'p15'])[k & (y == c)].mean()) for c in c_} for v in ('p40', 'p100')} for m in M}

# E. Theo cỡ hộp: cạnh dài tính bằng px trên ảnh 1.024 px. Hộp <= 74 px: cửa sổ α = 1 không vượt 224 px, không bị thu nhỏ
B = np.array([r['box'] for r in T]); s_ = 1024 / np.array([max(r['W'], r['H']) for r in T]); w, h = B[:, 2] * s_, B[:, 3] * s_; mx = np.maximum(w, h); nhom = {'<=74': mx <= 224 / 3, '74-150': (mx > 224 / 3) & (mx <= 150), '150-300': (mx > 150) & (mx <= 300), '>300': mx > 300}; W_, H_ = [np.array([r[z] for r in T]) for z in 'WH']
phu = lambda a: B[:, 2] * B[:, 3] / ((np.minimum(W_, B[:, 0] + (1 + a) * B[:, 2]) - np.maximum(0, B[:, 0] - a * B[:, 2])) * (np.minimum(H_, B[:, 1] + (1 + a) * B[:, 3]) - np.maximum(0, B[:, 1] - a * B[:, 3])))
def cc(d, k): _, i = np.unique(sq[k], return_inverse=True); n = np.bincount(i); z = np.bincount(i, weights=d[k]); u = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), size=2000); return pc(100 * (u @ z) / (u @ n))
ra['co_hop'] = dict(rong=f(np.median(w)), cao=f(np.median(h)), phan_dien_tich={str(a): f(100 * np.median(phu(a))) for a in (0, .15, .25, .4, .6, 1)}, nhom={s: {m: {t: dict(n=int((q & (sp == s)).sum()), acc15=f(100 * OK[m, 'p15'][q & (sp == s)].mean()), p100=f(100 * (OK[m, 'p100'] - OK[m, 'p15'])[q & (sp == s)].mean()), ci=cc(OK[m, 'p100'] - OK[m, 'p15'], q & (sp == s))) for t, q in nhom.items()} for m in M} for s in ('cis_test', 'trans_test')})
def canh(a): return np.maximum((np.minimum(W_, B[:, 0] + (1 + a) * B[:, 2]) - np.maximum(0, B[:, 0] - a * B[:, 2])), (np.minimum(H_, B[:, 1] + (1 + a) * B[:, 3]) - np.maximum(0, B[:, 1] - a * B[:, 3]))) * s_
ra['co_hop']['qua_224'] = {str(a): f(100 * (canh(a) > 224).mean()) for a in (0, .15, .25, .4, .6, 1)}; nho = nhom['<=74'] & (sp == 'trans_test'); assert (canh(1)[nhom['<=74']] <= 224.01).all()

# F. Độ chính xác trung bình đều theo vị trí; so các quy tắc chọn trên cùng thước đo
ra['acc_vt'] = {m: {v: {s: f(np.mean([100 * OK[m, v][(sp == s) & (lo == l)].mean() for l in set(lo[sp == s])])) for s in ('cis_test', 'trans_test')} for v in V} for m in M}
for q in ra['quy_tac'].values(): q['acc_vt'] = {m: ra['acc_vt'][m][q['chon'][m]]['trans_test'] for m in M}; q['tb_vt'] = f(np.mean(list(q['acc_vt'].values())))
c = ra['quy_tac']; ra['llo_so_cis_val'] = {m: tom(theo_vi_tri(OK[m, c['bo_vi_tri']['chon'][m]] - OK[m, c['cis_val']['chon'][m]], 'trans_test')) for m in M}; ra['llo_so_co_dinh'] = {m: tom(theo_vi_tri(OK[m, c['bo_vi_tri']['chon'][m]] - OK[m, 'p15'], 'trans_test')) for m in M}
(O / 'so_lieu_v4.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8')

if __name__ == '__main__':
    fm = lambda c: '[%+.2f;%+.2f]' % tuple(c); print('A. So với 15%, trung bình đều theo vị trí')
    for m in M:
        for s in ('trans_test', 'cis_test'):
            for v in V:
                if v != 'p15': q = ra['vi_tri'][m][s][v]; print('  ', m, s, f'{v:5}', '%+.2f %s p %.4f%s giảm %d/%d %s| gộp %+.2f chuỗi %s %s' % (q['tb'], fm(q['kt95']), q['p'], ' Holm %.3f' % q['p_holm'] if 'p_holm' in q else '', *q['giam'], 'TĐ ' if q['tuong_duong'] else '', q['gop'], fm(q['chuoi95']), 'TĐ' if q['tuong_duong_chuoi'] else ''))
        print('   ', m, 'xám trừ nền thật', {s: '%+.2f %s p %.3f' % (q['tb'], fm(q['kt95']), q['p']) for s, q in ra['vi_tri'][m]['nen_xam'].items()})
    print('B. tương tác'); [print('  ', m, v, '%+.2f %s | lỗi cũ %+.0f%% mới %+.0f%% tỉ số %.2f %s | theo vị trí mới %+.2f cũ %+.2f p %.3f' % (q['diem'], fm(q['diem95']), q['loi_cu'], q['loi_moi'], q['ti_so'], '[%.2f;%.2f]' % tuple(q['ti_so95']), *q['vi_tri'])) for m in M for v, q in ra['tuong_tac'][m].items()]
    print('C.', json.dumps({k: v for k, v in C.items() if k != 'chon'}, ensure_ascii=False)); [print('  ', m, {k: (round(v) if isinstance(v, float) else v) for k, v in C['chon'][m].items() if 'lay_mau' not in k}) for m in M]; print('  ', {k: (q['chon'], round(q['tb'], 2)) for k, q in ra['quy_tac'].items()})
    print('F.', {k: ({m: round(z, 2) for m, z in q['acc_vt'].items()}, round(q['tb_vt'], 2)) for k, q in ra['quy_tac'].items()}); [print('   ', t, m, '%+.2f %s p %.3f' % (q['tb'], fm(q['kt95']), q['p'])) for t in ('llo_so_cis_val', 'llo_so_co_dinh') for m, q in ra[t].items()]; print('   quá 224 px', ra['co_hop']['qua_224'])
    print('D.', {m: {v: '%.1f' % ra['f1']['trans_test'][m][v][0] for v in V} for m in M}); print('   số loài giảm ở 1.00:', {m: sum(z < 0 for z in ra['loai']['trans_test'][m]['p100'].values()) for m in M}, '/', ra['f1']['trans_test']['so_lop']); print('E.', ra['co_hop']['rong'], ra['co_hop']['cao'], ra['co_hop']['phan_dien_tich'], {m: {t: '%d: %+.1f %s' % (q['n'], q['p100'], fm(q['ci'])) for t, q in ra['co_hop']['nhom']['trans_test'][m].items()} for m in M})
