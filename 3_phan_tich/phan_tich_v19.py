# Phép tính thêm: mức đổi ở đệm 100% theo cỡ con vật, mọi vùng cắt.   python phan_tich_v19.py  ->  so_lieu_v19.json
import json, sys, numpy as np; from pathlib import Path
O = Path(__file__).resolve().parent; g = {'__file__': str(O / 'phan_tich_v16.py'), '__name__': 'v16'}; exec(compile((O / 'phan_tich_v16.py').read_text(encoding='utf-8').split('# ---- không đệm so với 15%')[0], 'v16', 'exec'), g); X, giu, vt, tom, ch = [g[k] for k in ('X', 'giu', 'vt', 'tom', 'ch')]
# Cỡ con vật: căn bậc hai của diện tích khung, đo trên ảnh có cạnh dài 1.024 px. Vị trí camera có từ 10 vùng thuộc nhóm cỡ đó, mỗi vị trí một phiếu. Bốn nhóm cỡ như ở so_lieu_v10.json
co = {t: np.array([(r['box'][2] * r['box'][3]) ** .5 * 1024 / max(r['W'], r['H']) for r in X[t]]) for t in ('c53', 'ser')}
ra = {'theo_co': {t: {f'{a}-{b}': {'vung': int(k.sum()), **{m: tom(vt(t, ch(m, 'p100', 'p15', t), k, 10)) for m in 'bsrc'}} for a, b in ((0, 64), (64, 128), (128, 256), (256, 2000)) for k in [giu[t] & (co[t] >= a) & (co[t] < b)]} for t in co}}
(O / 'so_lieu_v19.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8'); sys.stdout.reconfigure(encoding='utf-8')
for t, z in ra['theo_co'].items(): [print(t, k, q['vung'], {m: '%+.2f [%+.2f; %+.2f] n=%d' % (q[m]['tb'], *q[m]['kt95'], q[m]['n']) for m in 'bsrc'}) for k, q in z.items()]
