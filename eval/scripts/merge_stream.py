"""6시간 창 판정 표(stream_<세션>_3s_w<날짜>_HH.parquet · ships_…, run_stream_days.sh)를 이어 붙여 콘솔이 읽는 _full 이름으로 저장.

창마다 15분 선행으로 이력을 채웠으므로 창 경계에서도 판정이 이어집니다(창 밖 선행 틱은 저장되지 않음).
사용: python -I merge_stream.py WIN_DIR OUT_DIR SESSION
"""
import sys
from pathlib import Path

import duckdb

win, out, s = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
con = duckdb.connect()
con.execute("SET memory_limit='24GB'")
for kind in ('stream', 'ships'):
    files = sorted((win / s).glob(f'{kind}_{s}_3s_w*.parquet'))
    if not files or len(files) % 4:
        raise SystemExit(f'[error] {kind} 창 {len(files)}개 (하루 4개씩이어야 함)')
    dst = out / f'{kind}_{s}_3s_full.parquet'
    con.execute(f"COPY (SELECT * FROM read_parquet({[str(f) for f in files]}) ORDER BY ep) TO '{dst}' (FORMAT parquet, COMPRESSION zstd)")
    n, lo, hi = con.execute(f"SELECT count(*), min(ep), max(ep) FROM read_parquet('{dst}')").fetchone()
    dup = con.execute(f"SELECT count(*) - count(DISTINCT (ep, {'code' if kind == 'ships' else 'ship_a, ship_b'})) FROM read_parquet('{dst}')").fetchone()[0]
    print(f'{dst.name}: {n:,}행  ep {lo}~{hi}  ({(hi - lo) / 3600:.2f}h)  중복 키 {dup}')
