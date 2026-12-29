# Kiểm kho này.   python kiem_goi.py        so mọi tệp với SHA256SUMS.txt (vài giây)
#                  python kiem_goi.py chay   chạy lại toàn bộ phân tích ở một thư mục tạm rồi so với các số đã lưu (khoảng ba đến năm phút, không cần GPU)
import concurrent.futures as cf, hashlib, json, shutil, subprocess, sys, tempfile, time; from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8'); R = Path(__file__).resolve().parent; BO = {'SHA256SUMS.txt'}
def tep(): return sorted(p for p in R.rglob('*') if p.is_file() and '.git' not in p.relative_to(R).parts and '__pycache__' not in p.parts and p.name not in BO)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def kiem():
    ghi = dict(reversed(l.split('  ', 1)) for l in (R / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()); co = {p.relative_to(R).as_posix(): sha(p) for p in tep()}; sai = [k for k in ghi if co.get(k) != ghi[k]]; print(len(ghi), 'tệp trong danh sách |', 'thiếu hoặc khác:', sai or 'không', '| ngoài danh sách:', sorted(set(co) - set(ghi)) or 'không'); return not sai
def khac(a, b, d=''):
    if isinstance(a, dict): return max([(1e9, d + '/thiếu khóa')] if set(a) != set(b) else [khac(a[k], b[k], f'{d}/{k}') for k in a] or [(0, d)])
    if isinstance(a, list): return max([(1e9, d)] if len(a) != len(b) else [khac(x, y, f'{d}/{i}') for i, (x, y) in enumerate(zip(a, b))] or [(0, d)])
    return (abs(a - b), d) if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a == a and b == b else (0 if a == b or a != a and b != b else 1e9, d)
def chay():
    T = Path(tempfile.mkdtemp(prefix='dg11_')); t0 = time.time()
    try:
        for d in ('2_du_lieu_ket_qua', '3_phan_tich'): shutil.copytree(R / d, T / d, ignore=shutil.ignore_patterns('__pycache__'))
        cu = {p.name: json.loads(p.read_text(encoding='utf-8')) for p in (T / '3_phan_tich').glob('so_lieu_*.json')}
        def mot(ds):   # các mã trong một chuỗi phải chạy lần lượt vì mã sau dùng số của mã trước
            for t in ds:
                q = subprocess.run([sys.executable, '-B', t + '.py'], cwd=T / '3_phan_tich', capture_output=True, text=True, encoding='utf-8'); print(f'{time.time() - t0:5.0f}s', t, 'xong' if q.returncode == 0 else 'LỖI\n' + q.stderr[-1500:], flush=True)
                if q.returncode: return False
            return True
        with cf.ThreadPoolExecutor(3) as ex: ok = all(ex.map(mot, (['so_lieu_bai', 'phan_tich_v4', 'phan_tich_v5'], ['phan_tich_v6', 'phan_tich_v9'], ['phan_tich_v7', 'phan_tich_v8'])))
        ok = ok and mot(['phan_tich_v10', 'phan_tich_v12', 'phan_tich_v15', 'phan_tich_v16', 'phan_tich_v17', 'phan_tich_v18', 'phan_tich_v19', 'phan_tich_v20'])
        with cf.ThreadPoolExecutor(3) as ex: ok = ok and all(ex.map(mot, (['phan_tich_v21', 'phan_tich_v22'], ['phan_tich_dot10', 'chon_vi_du_dot11'], ['phan_tich_dot11', 'phan_tich_v24'])))   # các chuỗi này không phụ thuộc nhau
        ok = ok and mot(['bang_trong_bai'])
        for n, a in sorted(cu.items()): l, o = khac(a, json.loads((T / '3_phan_tich' / n).read_text(encoding='utf-8'))); ok = ok and l < 1e-6; print(f'  {n}: lệch nhiều nhất {l:.1e}', '' if l < 1e-6 else o)
        for n in ('bang_trong_bai.md', 'vi_du_dot11.json'): b = (R / '3_phan_tich' / n).read_text(encoding='utf-8') == (T / '3_phan_tich' / n).read_text(encoding='utf-8'); ok = ok and b; print(f'  {n} giống hệt:', b)
        return ok
    finally: shutil.rmtree(T, ignore_errors=True)
if __name__ == '__main__':
    if sys.argv[1:] == ['ghi']: (R / 'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(R).as_posix()}\n' for p in tep()), encoding='utf-8', newline='\n'); print('đã ghi SHA256SUMS.txt')
    else: ok = chay() if sys.argv[1:] == ['chay'] else kiem(); print('ĐẠT' if ok else 'KHÔNG ĐẠT'); sys.exit(not ok)
