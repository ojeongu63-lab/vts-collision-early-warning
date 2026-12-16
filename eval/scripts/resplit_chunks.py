"""아직 평가 표본이 안 만들어진 2일 조각을 조우 시작 시각 기준 H시간 창으로 다시 나눔.

조각 하나의 조회가 프레임 수보다 훨씬 빠르게 메모리를 먹어(2.4M 프레임 7GB, 11.8M 프레임 48GB+ 넘침)
작은 창으로 나눕니다. 원 조각 라벨은 CH/labels_split_done/ 으로 옮겨 실행기가 다시 집지 않게 합니다.

사용: python -I scripts/resplit_chunks.py REPO CH HOURS
    REPO = 격자·페어가 있는 이 저장소(vts-test, 보통 "$PWD")
"""
import shutil
import sys
from datetime import timedelta
from pathlib import Path

import duckdb

repo, ch, hours = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
done_dir = ch / 'labels_split_done'
done_dir.mkdir(exist_ok=True)
con = duckdb.connect()
con.execute("SET memory_limit='32GB'")
con.execute("SET preserve_insertion_order=false")
for d in sorted((ch / 'labels').glob('session_*')):
    name = d.name
    if (ch / 'dataset' / name / 'meta.parquet').exists() or '_h' in name:
        continue
    s = name.rsplit('_c', 1)[0]
    lab = d / f'{name}_labels.parquet'
    t0 = con.execute(f"SELECT date_trunc('hour', MIN(t)) FROM read_parquet('{lab}')").fetchone()[0]
    con.execute(f"""CREATE OR REPLACE TABLE m AS
        SELECT sid, MIN(t) AS st, CAST(floor(epoch(MIN(t) - TIMESTAMP '{t0}') / {hours * 3600}) AS INTEGER) AS w
        FROM read_parquet('{lab}') GROUP BY sid""")
    tmp = ch / f'_part_{name}'
    con.execute(f"""COPY (SELECT l.*, m.w FROM read_parquet('{lab}') l JOIN m USING (sid))
        TO '{tmp}' (FORMAT parquet, PARTITION_BY (w), OVERWRITE_OR_IGNORE)""")
    for pdir in sorted(tmp.glob('w=*'), key=lambda p: int(p.name.split('=')[1])):
        w = int(pdir.name.split('=')[1])
        sub = f'{name}_h{w}'
        dst = ch / 'labels' / sub
        dst.mkdir(exist_ok=True)
        files = sorted(pdir.glob('*.parquet'))
        out = dst / f'{sub}_labels.parquet'
        if len(files) == 1:
            files[0].rename(out)
        else:
            con.execute(f"COPY (SELECT * FROM read_parquet({[str(f) for f in files]})) TO '{out}' (FORMAT parquet)")
        lo = (t0 + timedelta(hours=w * hours) - timedelta(seconds=600)).date()
        hi = (t0 + timedelta(hours=(w + 1) * hours)).date()
        g = ch / 'grid' / sub
        if not g.exists():
            g.symlink_to(repo / 'data/grid' / s)
        pdst = ch / 'pairs' / sub
        pdst.mkdir(exist_ok=True)
        for f in sorted((repo / 'data/pairs' / s).glob(f'{s}_*.parquet')):
            day = f.stem.rsplit('_', 1)[1]
            dd = lo.replace(year=int(day[:4]), month=int(day[4:6]), day=int(day[6:8]))
            if lo <= dd <= hi and not (pdst / f.name).exists():
                (pdst / f.name).symlink_to(f)
        n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out}')").fetchone()[0]
        print(f'{sub}: {n:,}', end='  ')
    shutil.rmtree(tmp)
    shutil.move(str(d), str(done_dir / name))
    print(f'\n{name} → {hours}시간 창으로 나눔')
