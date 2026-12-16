"""pyais 해독 결과(data/ais_parsed) → 기존 원본 세션 parquet 형식(6열), 결손 전후 두 세션으로 나눔.

입력은 parse_pyais.py 의 위치 묶음 pos_a(1·2·3형, A급) · pos_b(18형) · pos_b19(19형, B급).
기존 원본(data/session_N/*.parquet)과 같은 스키마·인코딩:
    szMsgSendDT timestamp[ms]  수신 시각(KST, 시간대 없음). 기존 원본처럼 정수 초로 내림 —
                               preprocess 의 epoch() 가 소수 초를 살려 격자 실측 판정(is_exact)이 어긋나므로
    SHIP_CODE   large_string   MMSI 문자열
    dSOG        float32        kn, 결측 102.3
    dCOG        int16          0.1도 단위, 정수 도로 반올림(기존 원본 분해능, 반올림은 짝수 쪽), 결측 3600
    dLat/dLon   float32        결측 91 / 181

거르는 것: 한 줄(n_frag=1)로 온 것만 — 위치 보고는 한 슬롯 메시지라 2~3조각은 수신기에서 두 메시지가 붙은 잡음.
페이로드가 침로까지 닿지 않는 잘린 메시지(n_bits: A급 128, B급 124 미만) — pyais 는 0 으로 채워 해독하므로.
MMSI 는 선박 MID(201~775) 9자리만. 같은 배·같은 초에 여럿이면 먼저 받은 것(수신 시각 → 원문 줄 순) 하나만.
위경도는 pyais 가 소수 6자리로 반올림해 주므로 원래 정수(1/10000분)로 되돌린 뒤 나눕니다(반올림 오차 < 0.5 단위라 정확히 복원).

사용: python -I scripts/convert_sessions.py PARSED_DIR OUT_ROOT
    OUT_ROOT/session_16/  2025-12-31 23시 ~ 2026-01-17 08시 (결손 전)
    OUT_ROOT/session_17/  2026-01-28 11:35 ~ 2026-02-28 24시 (결손 후)
"""
import sys
from pathlib import Path

import duckdb

src, out_root = Path(sys.argv[1]), Path(sys.argv[2])
SPLIT = '2026-01-20 00:00:00'   # 결손 구간(01-17 08시 ~ 01-28 11시) 한가운데
PARTS = {'session_16': f"ts < TIMESTAMP '{SPLIT}'", 'session_17': f"ts >= TIMESTAMP '{SPLIT}'"}
files = [str(f) for g in ('pos_a', 'pos_b', 'pos_b19') for f in sorted((src / g).glob('*.parquet'))]

con = duckdb.connect()
con.execute("SET memory_limit='48GB'")
con.execute(f"""CREATE TEMP TABLE p AS
    SELECT CAST(date_trunc('second', rx_time) AS TIMESTAMP_MS) AS ts, CAST(mmsi AS BIGINT) AS mmsi, rx_time, src_file, src_line,
           CAST(round(speed * 10) AS INTEGER) AS sog, CAST(round(course * 10) AS INTEGER) AS cog,
           CAST(round(lat * 600000) AS BIGINT) AS lat_i, CAST(round(lon * 600000) AS BIGINT) AS lon_i
    FROM read_parquet({files}, union_by_name=true)
    WHERE n_frag = 1 AND n_bits >= CASE WHEN msg_type <= 3 THEN 128 ELSE 124 END
      AND mmsi BETWEEN 201000000 AND 775999999""")
n_all = con.execute("SELECT count(*) FROM p").fetchone()[0]
print(f'위치 보고 {n_all:,}행 (한 줄·잘리지 않음·선박 MMSI)')
for name, cond in PARTS.items():
    d = out_root / name
    d.mkdir(parents=True, exist_ok=True)
    t0, t1, n_in = con.execute(f"SELECT min(ts), max(ts), count(*) FROM p WHERE {cond}").fetchone()
    fn = d / f"busan_ais_raw__{t0:%Y%m%d%H}__to__{t1:%Y%m%d%H}.parquet"
    con.execute(f"""COPY (
        SELECT ts AS szMsgSendDT, CAST(mmsi AS VARCHAR) AS SHIP_CODE,
               CAST(sog / 10.0 AS FLOAT) AS dSOG,
               CAST(CASE WHEN cog >= 3600 THEN 3600
                         WHEN round_even(cog / 10.0, 0) * 10 = 3600 THEN 0
                         ELSE round_even(cog / 10.0, 0) * 10 END AS SMALLINT) AS dCOG,
               CAST(lat_i / 600000.0 AS FLOAT) AS dLat, CAST(lon_i / 600000.0 AS FLOAT) AS dLon
        FROM p WHERE {cond}
        QUALIFY row_number() OVER (PARTITION BY mmsi, ts ORDER BY rx_time, src_file, src_line) = 1
        ORDER BY mmsi, ts
    ) TO '{fn}' (FORMAT parquet, COMPRESSION zstd)""")
    n, ships = con.execute(f"SELECT count(*), count(DISTINCT SHIP_CODE) FROM read_parquet('{fn}')").fetchone()
    print(f'{name}: {n:,}행 (같은 초 중복 {n_in - n:,} 제거), 선박 {ships:,}, {t0} ~ {t1} → {fn}')
