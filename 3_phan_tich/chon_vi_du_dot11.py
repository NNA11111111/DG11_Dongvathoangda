# DG11 đợt 11: chọn ảnh minh họa theo quy tắc cố định, từ dự đoán đã có của ViT-B đóng băng (10 lần chạy, 224 px).   python chon_vi_du_dot11.py  ->  vi_du_dot11.json
#   nhóm A, Caltech, 53 vị trí: đúng cả 10 lần ở đệm 15%, sai cả 10 lần ở đệm 100%.   nhóm B, Serengeti, con vật có cạnh khung dưới 64 px (ảnh 1.024 px): sai cả 10 lần ở 15%, đúng cả 10 lần ở 100%.
#   Rút ngẫu nhiên với seed 11, mỗi vị trí camera một ảnh, mỗi loài tối đa hai ảnh, mỗi nhóm 8 ảnh. Thứ tự rút là thứ tự dùng cho hình.
import collections, io, json, sys, zipfile, numpy as np; from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; Z = {k: zipfile.ZipFile(O.parent / f'2_du_lieu_ket_qua/DG11_dot{k}.zip') for k in ('2', '5')}; J = lambda k, t: json.loads(Z[k].read(f'kq/{t}.json')); N = lambda k, t: np.load(io.BytesIO(Z[k].read(f'kq/{t}.npy'))).astype(int)
CAL = {1: 'opossum', 3: 'raccoon', 5: 'squirrel', 6: 'bobcat', 7: 'skunk', 8: 'dog', 9: 'coyote', 10: 'rabbit', 11: 'bird', 16: 'cat', 21: 'badger', 33: 'car', 34: 'deer', 51: 'fox', 99: 'rodent'}
D, M, S = J('2', 'ds'), J('2', 'ds_moi'), J('5', 'ds_ser'); LC, LS = sorted({r['cat'] for r in D}), sorted({r['cat'] for r in S if r['split'] == 'train'}); K = [r for r in S if r['split'] == 'kiem']; ra = []
for nhom, R, L, a, b, dk in (('A', M, LC, N('2', 'moi_b_p15'), N('2', 'moi_b_p100'), lambda r: True), ('B', K, LS, N('5', 'e5_b_p15'), N('5', 'e5_b_p100'), lambda r: (r['box'][2] * r['box'][3]) ** .5 * 1024 / max(r['W'], r['H']) < 64)):
    y = np.array([L.index(r['cat']) for r in R]); lo = collections.Counter(str(r['loc']) for r in R); u, v = (a == y).sum(0), (b == y).sum(0); dung, sai = (u, v) if nhom == 'A' else (v, u); p = b if nhom == 'A' else a
    k = [i for i, r in enumerate(R) if dung[i] == 10 and sai[i] == 0 and lo[str(r['loc'])] >= 20 and dk(r)]; g = np.random.default_rng(11); g.shuffle(k); vt, loai, chon = set(), collections.Counter(), []
    for i in k:
        r = R[i]
        if str(r['loc']) in vt or loai[r['cat']] >= 2: continue
        vt.add(str(r['loc'])); loai[r['cat']] += 1; t = lambda c: CAL[c] if nhom == 'A' else str(c); q = collections.Counter(p[:, i]).most_common(1)[0][0]; chon.append(dict(nhom=nhom, id=str(r['id']), img=r['img'], W=r['W'], H=r['H'], box=r['box'], loc=str(r['loc']), date=r['date'], loai=t(r['cat']), doan_sai=t(L[q]), canh=round((r['box'][2] * r['box'][3]) ** .5 * 1024 / max(r['W'], r['H']))))
        if len(chon) == 8: break
    print(nhom, len(k), 'vùng đủ điều kiện;', len({str(R[i]['loc']) for i in k}), 'vị trí; chọn', [(c['loai'], c['doan_sai'], c['canh'], c['date'][11:16]) for c in chon]); ra += chon
(O / 'vi_du_dot11.json').write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding='utf-8')
