# DG11 đợt C: danh sách vùng cắt ở các vị trí camera nằm ngoài CCT-20, chỉ lấy từ tệp chú thích (không mở ảnh nào).
#   python lap_danh_sach.py <caltech_bboxes_20200316.json> <ds.json>    -> danh_sach_moi.json.gz + mã SHA-256
import collections, gzip, hashlib, json, sys


def lap(bbox, ds):
    im = {i['id']: i for i in bbox['images']}; cu = {str(r['loc']) for r in ds}; n = collections.Counter(r['cat'] for r in ds if r['split'] == 'train'); lop = {c for c, k in n.items() if k >= 200}   # lớp có từ 200 vùng cắt huấn luyện
    R = [dict(id=a['id'], img=i['file_name'], W=i['width'], H=i['height'], box=a['bbox'], cat=a['category_id'], split='moi', loc=str(i['location']), date=i['date_captured'], seq=i['seq_id']) for a in bbox['annotations'] if 'bbox' in a for i in [im[a['image_id']]] if str(i['location']) not in cu and a['category_id'] in lop]
    return sorted(R, key=lambda r: (r['img'], r['id']))
ma = lambda R: hashlib.sha256(json.dumps(R, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

if __name__ == '__main__':
    from pathlib import Path
    sys.stdout.reconfigure(encoding='utf-8'); R = lap(json.load(open(sys.argv[1], encoding='utf-8')), json.load(open(sys.argv[2], encoding='utf-8'))); n = collections.Counter(r['loc'] for r in R); L = [l for l in n if n[l] >= 20]; Q = [r for r in R if r['loc'] in set(L)]
    print(len(R), 'vùng cắt,', len({r['img'] for r in R}), 'ảnh,', len(n), 'vị trí,', len({r['seq'] for r in R}), 'chuỗi'); print('phân tích chính (vị trí có từ 20 vùng):', len(Q), 'vùng cắt,', len(L), 'vị trí,', len({r['seq'] for r in Q}), 'chuỗi; lớp', sorted(collections.Counter(r['cat'] for r in Q).items())); print('SHA-256', ma(R))
    (Path(__file__).resolve().parent / 'danh_sach_moi.json.gz').write_bytes(gzip.compress(json.dumps(R, separators=(',', ':')).encode(), 9, mtime=0))
