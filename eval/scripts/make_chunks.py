"""새 세션 라벨을 조우(sid) 시작 시각 기준 N일 조각으로 나눠 vts.dataset 을 조각별로 돌릴 수 있게 준비.

조우를 자르지 않으므로(sid 통째) 조각별 결과의 합은 통째 실행과 같습니다.
조각마다 vts.dataset 이 기대하는 폴더 구조를 만듭니다:
    CH/labels/<세션>_cKK/<세션>_cKK_labels.parquet   그 조각 sid 의 라벨 행
    CH/labels/spec.json                              원 라벨 spec 복사
    CH/grid/<세션>_cKK  →  data/grid/<세션>           (심볼릭 링크, 통째)
    CH/pairs/<세션>_cKK/<세션>_YYYYMMDD.parquet       시작 전날~끝 다음날 페어 파일만 링크 (완충지대 590초용)

사용: python -I scripts/make_chunks.py REPO CH DAYS SESSION...
    REPO = 라벨·격자·페어가 있는 이 저장소(vts-test, 보통 "$PWD")
"""
import shutil
import sys
from datetime import timedelta
from pathlib import Path

import duckdb

repo, ch, days = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
sessions = sys.argv[4:]
lab_root = repo / 'data/labels_ais2026'
for sub in ('labels', 'grid', 'pairs'):
    (ch / sub).mkdir(parents=True, exist_ok=True)
shutil.copy(lab_root / 'spec.json', ch / 'labels/spec.json')
con = duckdb.connect()
con.execute("SET memory_limit='48GB'")
con.execute("SET preserve_insertion_order=false")
for s in sessions:
    lab = lab_root / s / f'{s}_labels.parquet'
    t0 = con.execute(f"SELECT date_trunc('day', MIN(t)) FROM read_parquet('{lab}')").fetchone()[0]
    con.execute(f"""CREATE OR REPLACE TABLE m AS
        SELECT sid, CAST(floor(epoch(MIN(t) - TIMESTAMP '{t0}') / {days * 86400}) AS INTEGER) AS chunk
        FROM read_parquet('{lab}') GROUP BY sid""")
    tmp = ch / f'_part_{s}'
    con.execute(f"""COPY (SELECT l.*, m.chunk FROM read_parquet('{lab}') l JOIN m USING (sid))
        TO '{tmp}' (FORMAT parquet, PARTITION_BY (chunk), OVERWRITE_OR_IGNORE)""")
    for pdir in sorted(tmp.glob('chunk=*'), key=lambda p: int(p.name.split('=')[1])):
        k = int(pdir.name.split('=')[1])
        name = f'{s}_c{k:02d}'
        dst = ch / 'labels' / name
        dst.mkdir(exist_ok=True)
        files = sorted(pdir.glob('*.parquet'))
        out = dst / f'{name}_labels.parquet'
        if len(files) == 1:
            files[0].rename(out)
        else:
            con.execute(f"COPY (SELECT * FROM read_parquet({[str(f) for f in files]})) TO '{out}' (FORMAT parquet)")
        lo = t0 + timedelta(days=k * days - 1)
        hi = t0 + timedelta(days=(k + 1) * days + 1)
        g = ch / 'grid' / name
        if not g.exists():
            g.symlink_to(repo / 'data/grid' / s)
        pd_ = ch / 'pairs' / name
        pd_.mkdir(exist_ok=True)
        n_link = 0
        for f in sorted((repo / 'data/pairs' / s).glob(f'{s}_*.parquet')):
            day = f.stem.rsplit('_', 1)[1]
            d = t0.replace(year=int(day[:4]), month=int(day[4:6]), day=int(day[6:8]))
            if lo <= d <= hi:
                (pd_ / f.name).symlink_to(f)
                n_link += 1
        n = con.execute(f"SELECT COUNT(*), COUNT(DISTINCT sid) FROM read_parquet('{out}')").fetchone()
        print(f'{name}: 프레임 {n[0]:,} 조우 {n[1]:,}  페어 파일 {n_link}개')
    shutil.rmtree(tmp)
