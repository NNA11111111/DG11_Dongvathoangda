# Đợt 1, phép tính thêm: sai số chuẩn, so hai cách chọn độ rộng. Dùng lại hàm của phan_tich_v4.py.   python phan_tich_v5.py  ->  so_lieu_v5.json
import datetime as dt, itertools, json, sys, numpy as np
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; ma = (O / 'phan_tich_v4.py').read_text(encoding='utf-8').split("\n# A. So với đệm 15%")[0]; exec(compile(ma, 'phan_tich_v4', 'exec')); r5 = {}
S4 = json.loads((O / 'so_lieu_v4.json').read_text(encoding='utf-8')); AVT = lambda m, v, s: np.array([100 * OK[m, v][(sp == s) & (lo == l)].mean() for l in sorted(set(lo[sp == s]), key=int)])

# Ý 1. Sai số tăng tương đối, tính trên trung bình vị trí; khoảng tin cậy lấy mẫu lại vị trí
r5['sai_so'] = {}; g = np.random.default_rng(5)
for m in M:
    r5['sai_so'][m] = {}
    for v in ('p25', 'p40', 'p60', 'p100'):
        q = {}; b = {}
        for s in ('cis_test', 'trans_test'):
            a, c = 100 - AVT(m, v, s), 100 - AVT(m, 'p15', s); i = g.integers(len(a), size=(20000, len(a))); q[s] = f(100 * (a.mean() / c.mean() - 1)); b[s] = a[i].mean(1) / c[i].mean(1)
        t = b['trans_test'] / b['cis_test']; r5['sai_so'][m][v] = dict(cu=q['cis_test'], moi=q['trans_test'], ti_so=f((1 + q['trans_test'] / 100) / (1 + q['cis_test'] / 100)), kt95=pc(t), p_diem=S4['tuong_tac'][m][v]['vi_tri'][2])

# Ý 2. Cách chia ngày thật và khoảng cách tới ảnh huấn luyện gần nhất cùng vị trí
ng = lambda r: dt.date.fromisoformat(r['date'][:10]); tg = lambda r: dt.datetime.fromisoformat(r['date']).timestamp(); H = {}
for r in TR: H.setdefault(str(r['loc']), []).append(tg(r))
H = {k: np.array(z) for k, z in H.items()}; cach = np.array([np.abs(H[str(r['loc'])] - tg(r)).min() / 86400 if str(r['loc']) in H else np.nan for r in T]); r5['cach_ngay'] = {s: dict(trung_vi=f(np.median(cach[sp == s])), tren7=f(100 * (cach[sp == s] > 7).mean()), tren30=f(100 * (cach[sp == s] > 30).mean())) for s in ('cis_val', 'cis_test')}; r5['khoi_ngay'] = {}
for l in sorted(H, key=int):
    d = {}; [d.setdefault(ng(r), set()).add('train' if r['split'] in ('train', 'cis_val') else 'test') for r in R if str(r['loc']) == l]; day = ['+'.join(sorted(d[x])) for x in sorted(d)]; khoi = [(k, len(list(z))) for k, z in itertools.groupby(day)]; chan = np.mean([(x.toordinal() % 2 == 0) == ('train' in d[x]) for x in d]); r5['khoi_ngay'][l] = dict(so_ngay=len(day), so_khoi=len(khoi), khoi_dai=max(n for _, n in khoi), chan_le=f(max(chan, 1 - chan)), ngay_trong_thang=f(max(z := np.mean([(x.day % 2 == 0) == ('train' in d[x]) for x in d]), 1 - z)))

# Ý 3. CIS Validation sau khi bỏ 70 chuỗi trùng; và mức mất ở 100% so với CIS Test
s0 = {str(r['seq']) for r in TR}; val = (sp == 'cis_val') & ~np.isin(sq, list(s0)); r5['cis_val'] = dict(vung_trung=int(((sp == 'cis_val') & np.isin(sq, list(s0))).sum()), chon={m: max(P, key=lambda v: OK[m, v][val].mean()) for m in M}); c = r5['cis_val']; c['acc_moi'] = {m: f(AVT(m, c['chon'][m], 'trans_test').mean()) for m in M}; c['tb'] = f(np.mean(list(c['acc_moi'].values())))
def bk(x, k, B=4000): _, i = np.unique(sq[k], return_inverse=True); n = i.max() + 1; W = g.multinomial(n, np.full(n, 1 / n), size=B); return 100 * (W @ np.bincount(i, weights=x[k])) / (W @ np.bincount(i))
c['mat_100'] = {m: dict(val=f(100 * d[val].mean()), test=f(100 * d[sp == 'cis_test'].mean()), hieu=f(100 * (d[val].mean() - d[sp == 'cis_test'].mean())), kt95=pc(bk(d, val) - bk(d, sp == 'cis_test'))) for m in M for d in [OK[m, 'p100'] - OK[m, 'p15']]}
c['hon_15'] = {m: dict(tb=f(100 * d[val].mean()), kt95=pc(bk(d, val))) for m in M for d in [OK[m, S4['quy_tac']['cis_val']['chon'][m]] - OK[m, 'p15']]}
c['hon_15_du'] = {m: dict(tb=f(100 * d[sp == 'cis_val'].mean()), kt95=pc(bk(d, sp == 'cis_val'))) for m in M for d in [OK[m, S4['quy_tac']['cis_val']['chon'][m]] - OK[m, 'p15']]}
# Ý 9. Chọn theo trung bình vị trí thay vì số gộp
r5['chon_vi_tri'] = {s: {m: max(P, key=lambda v: AVT(m, v, s).mean()) for m in M} for s in ('cis_val', 'cis_test')}
# Ý 7. Biên nhỏ hơn 1 điểm; Ý 17. Holm chung 15 phép so
kt = {(m, v): S4['vi_tri'][m]['trans_test'][v]['kt90'][0] for m in M for v in HEP}; r5['bien'] = {str(b): [sum(z > -b for z in kt.values()), {v: sum(kt[m, v] > -b for m in M) for v in HEP}] for b in (1, .75, .5)}; r5['holm_chung'] = min(holm({(m, v): S4['vi_tri'][m]['trans_test'][v]['p'] for m in M for v in RONG}).values())
# Ý 10. Lớp hiếm (dưới 300 vùng huấn luyện) ở vị trí mới, mức 100%
ntr = np.bincount([cl.index(r['cat']) for r in TR], minlength=15); hiem = ntr[y] < 300; k = sp == 'trans_test'; r5['hiem'] = dict(lop=[LOP[cl[i]] for i in np.flatnonzero(ntr < 300)], n=int((k & hiem).sum()), **{m: {t: dict(tb=f(100 * d[k & q].mean()), kt95=pc(bk(d, k & q))) for t, q in (('hiem', hiem), ('con_lai', ~hiem))} for m in M for d in [OK[m, 'p100'] - OK[m, 'p15']]})
# Ý 14. Tỉ lệ cạnh của hộp
b = np.array([r['box'][2:] for r in R]); t = b.max(1) / b.min(1); r5['ti_le_canh'] = {'1.5': f(100 * (t > 1.5).mean()), '2': f(100 * (t > 2).mean())}
(O / 'so_lieu_v5.json').write_text(json.dumps(r5, ensure_ascii=False, indent=1), encoding='utf-8')
if __name__ == '__main__': [print(k_, json.dumps(v_, ensure_ascii=False, default=str)[:1500]) for k_, v_ in r5.items()]
