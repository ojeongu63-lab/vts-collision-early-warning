"""VTS 항적 전처리 — 원본 parquet -> 정제 parquet + 품질 플래그.

원본은 건드리지 않고 data/clean/<session>/ 에 결과를 씁니다.
행은 삭제하지 않고 frame_valid=false 로 표시합니다(임계값 재실험 대비).

처리 순서
    1. 좌표 유효성 (L1 물리 / L2 지리)
    2. 트랙 세그먼트 분리 (dt > gap_segment)
    3. dt / step_m / v_pos / v_eff 계산
    4. 계단식 갱신 판정  -> is_staircase
    5. 위치 점프 판정    -> frame_valid=false
    6. SOG 상한          -> sog=NULL
    7. COG 센티널 -> NULL -> 원형 보간

사용법
    python -m vts.preprocess                          # 전 세션
    python -m vts.preprocess session_2 session_12
    python -m vts.preprocess --dry-run                # 저장 없이 통계만
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb

from vts.units import M_PER_DEG_LAT, M_PER_DEG_LON_EQ   # 단위 상수는 units.py 한 곳에서

ROOT = Path(__file__).resolve().parents[2]

# ---- 판정 임계값 (근거는 README 참조) -------------------------------------
LAT_MIN, LAT_MAX = 31.0, 40.0        # L2 지리 경계. 실측 32.25~38.39 (센티널 91 제외)
LON_MIN, LON_MAX = 120.0, 136.0      # 실측 13.17~132.51 (센티널 181 제외). 하한 13.17은 session_12 이상치
SOG_MAX = 40.0                       # session_6 실측 상한 37.3kt / 전 세션 p99.99 31.6kt 근거
VPOS_MAX = 40.0                      # 위치미분 속도 상한
COG_SENTINEL = 3600                  # 0.1도 저장 -> 360.0deg = 측정불가
COG_INTERP_MAX_GAP = 30              # 초. 선회율 20deg/분 * 30s = 10deg 오차
GAP_SEGMENT = 300                    # 초. 트랙 세그먼트 분리
STEP_MOVED_M = 1.0                   # 이동으로 간주할 최소 변위

COLS = "SHIP_CODE, szMsgSendDT, dSOG, dCOG, dLat, dLon"


def build_sql(path: str, a) -> str:
    """전처리 SQL. 원본 컬럼명/스케일 가정은 여기서만 바꾸면 됩니다."""
    return f"""
WITH src AS (
    SELECT
        SHIP_CODE,
        szMsgSendDT                     AS ts,
        epoch(szMsgSendDT)              AS ep,
        CAST(dSOG AS DOUBLE)            AS sog_raw,
        CAST(dCOG AS INTEGER)           AS cog_raw,
        CAST(dLat AS DOUBLE)            AS lat,
        CAST(dLon AS DOUBLE)            AS lon,
        -- L1: 좌표로서 성립하는가 / L2: 이 데이터에 있을 수 있는가
        (dLat IS NOT NULL AND dLon IS NOT NULL
         AND NOT isnan(dLat) AND NOT isnan(dLon)
         AND NOT (dLat = 0 AND dLon = 0)
         AND dLat BETWEEN -90 AND 90 AND dLon BETWEEN -180 AND 180
         AND dLat BETWEEN {a.lat_min} AND {a.lat_max}
         AND dLon BETWEEN {a.lon_min} AND {a.lon_max}) AS coord_ok
    FROM read_parquet('{path}')
),

-- 좌표 유효 행만으로 시계열 파생값 계산 (오염 좌표가 step 계산을 망치지 않도록)
gap AS (
    SELECT *,
        CASE WHEN ep - LAG(ep) OVER (PARTITION BY SHIP_CODE ORDER BY ep)
                  > {a.gap_segment} THEN 1 ELSE 0 END AS is_break
    FROM src WHERE coord_ok
),
seg AS (
    SELECT *,
        SUM(is_break) OVER (PARTITION BY SHIP_CODE ORDER BY ep
                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS seg_id
    FROM gap
),

step AS (
    SELECT *,
        ep - LAG(ep) OVER w AS dt,
        sqrt(pow((lat - LAG(lat) OVER w) * {M_PER_DEG_LAT}, 2) +
             pow((lon - LAG(lon) OVER w) * {M_PER_DEG_LON_EQ} * cos(radians(lat)), 2)) AS step_m
    FROM seg
    WINDOW w AS (PARTITION BY SHIP_CODE, seg_id ORDER BY ep)
),

-- 계단식 갱신 대응: 직전에 '실제로 위치가 변한' 시각을 끌어와 실효속도 산출
-- 세그먼트 첫 이동은 직전 이동이 없으므로 세그먼트 시작 시각을 기준으로 삼음
eff AS (
    SELECT *,
        step_m / NULLIF(dt, 0) * 1.944 AS v_pos,
        step_m / NULLIF(ep - COALESCE(
            MAX(CASE WHEN step_m >= {STEP_MOVED_M} THEN ep END)
                OVER (PARTITION BY SHIP_CODE, seg_id ORDER BY ep
                      ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
            MIN(ep) OVER (PARTITION BY SHIP_CODE, seg_id)), 0) * 1.944 AS v_eff
    FROM step
),

flag AS (
    SELECT *,
        -- 누적 이동분이 SOG와 정합하면 계단식(정상), 아니면 진짜 점프
        COALESCE(v_pos > {a.vpos_max} AND v_eff IS NOT NULL
                 AND abs(v_eff - sog_raw) <= GREATEST(5.0, 0.5 * sog_raw), FALSE) AS is_staircase,
        COALESCE(v_pos > {a.vpos_max}
                 AND NOT COALESCE(v_eff IS NOT NULL
                     AND abs(v_eff - sog_raw) <= GREATEST(5.0, 0.5 * sog_raw), FALSE),
                 FALSE) AS is_jump
    FROM eff
),

-- COG 센티널 제거 후 앞뒤 유효값 확보 (원형 보간용)
cogc AS (
    SELECT *,
        CASE WHEN cog_raw = {COG_SENTINEL} THEN NULL ELSE cog_raw / 10.0 END AS cog_v
    FROM flag
),
cogn AS (
    SELECT *,
        LAST_VALUE(cog_v IGNORE NULLS) OVER prv AS cog_p,
        LAST_VALUE(CASE WHEN cog_v IS NOT NULL THEN ep END IGNORE NULLS) OVER prv AS ep_p,
        FIRST_VALUE(cog_v IGNORE NULLS) OVER nxt AS cog_n,
        FIRST_VALUE(CASE WHEN cog_v IS NOT NULL THEN ep END IGNORE NULLS) OVER nxt AS ep_n
    FROM cogc
    WINDOW prv AS (PARTITION BY SHIP_CODE, seg_id ORDER BY ep
                   ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
           nxt AS (PARTITION BY SHIP_CODE, seg_id ORDER BY ep
                   ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING)
    -- 좌표는 유효하나 점프로 무효화된 행도 보간 기준점으로는 쓰지 않음
),
cogi AS (
    SELECT *,
        CASE
            WHEN cog_v IS NOT NULL THEN cog_v
            WHEN cog_p IS NOT NULL AND cog_n IS NOT NULL
                 AND ep_n - ep_p <= {a.cog_gap}
            THEN (degrees(atan2(
                    sin(radians(cog_p)) * (1 - (ep - ep_p) / NULLIF(ep_n - ep_p, 0))
                  + sin(radians(cog_n)) * ((ep - ep_p) / NULLIF(ep_n - ep_p, 0)),
                    cos(radians(cog_p)) * (1 - (ep - ep_p) / NULLIF(ep_n - ep_p, 0))
                  + cos(radians(cog_n)) * ((ep - ep_p) / NULLIF(ep_n - ep_p, 0))))
                  % 360 + 360) % 360
            ELSE NULL
        END AS cog,
        CASE WHEN cog_v IS NOT NULL THEN 'raw'
             WHEN cog_p IS NOT NULL AND cog_n IS NOT NULL AND ep_n - ep_p <= {a.cog_gap}
                  THEN 'interp'
             ELSE 'null' END AS cog_source
    FROM cogn
)

SELECT
    SHIP_CODE, ts, CAST(seg_id AS INTEGER) AS seg_id,
    lat, lon,
    CASE WHEN sog_raw > {a.sog_max} THEN NULL ELSE sog_raw END AS sog,
    CASE WHEN sog_raw > {a.sog_max} THEN 'null' ELSE 'raw' END  AS sog_source,
    cog, cog_source,
    dt, round(step_m, 2) AS step_m, round(v_pos, 2) AS v_pos, round(v_eff, 2) AS v_eff,
    is_staircase,
    (NOT is_jump) AS frame_valid,
    CASE WHEN is_jump THEN 'position_jump' END AS drop_reason
FROM cogi

UNION ALL

-- 좌표 무효 행: 파생값 없이 플래그만 달아 보존
SELECT
    SHIP_CODE, ts, CAST(NULL AS INTEGER), lat, lon,
    NULL, 'null',
    NULL, 'null',
    NULL, NULL, NULL, NULL,
    FALSE, FALSE, 'bad_coord'
FROM src WHERE NOT coord_ok
"""


def summarize(con, rel: str) -> dict:
    r = con.sql(f"""
        SELECT COUNT(*) n,
               SUM(CASE WHEN NOT frame_valid THEN 1 ELSE 0 END) invalid,
               SUM(CASE WHEN drop_reason='bad_coord' THEN 1 ELSE 0 END) bad_coord,
               SUM(CASE WHEN drop_reason='position_jump' THEN 1 ELSE 0 END) jump,
               SUM(CASE WHEN is_staircase THEN 1 ELSE 0 END) staircase,
               SUM(CASE WHEN sog_source='null' THEN 1 ELSE 0 END) sog_null,
               SUM(CASE WHEN cog_source='interp' THEN 1 ELSE 0 END) cog_interp,
               SUM(CASE WHEN cog_source='null' THEN 1 ELSE 0 END) cog_null,
               COUNT(DISTINCT SHIP_CODE) ships,
               COUNT(DISTINCT SHIP_CODE || '#' || COALESCE(seg_id::VARCHAR,'x')) segs
        FROM {rel}
    """).fetchone()
    k = ["n", "invalid", "bad_coord", "jump", "staircase",
         "sog_null", "cog_interp", "cog_null", "ships", "segs"]
    return dict(zip(k, (int(x or 0) for x in r)))


def run(con, session_dir: Path, out_dir: Path, a) -> dict | None:
    if not sorted(session_dir.glob("*.parquet")):
        return None
    sql = build_sql(str(session_dir / "*.parquet"), a)
    name = session_dir.name
    t0 = time.time()

    if a.dry_run:
        con.execute(f"CREATE OR REPLACE TEMP VIEW _clean AS {sql}")
        s = summarize(con, "_clean")
    else:
        dst = out_dir / name
        dst.mkdir(parents=True, exist_ok=True)
        out = dst / f"{name}_clean.parquet"
        con.execute(f"COPY ({sql}) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        s = summarize(con, f"read_parquet('{out}')")
        s["path"] = str(out)

    s["session"] = name
    s["sec"] = round(time.time() - t0, 1)

    print(f"\n{'=' * 72}\n  {name}   ({s['sec']}s)\n{'=' * 72}")
    print(f"  행 {s['n']:>12,}  선박 {s['ships']:>4}  세그먼트 {s['segs']:>7,}")
    print(f"  무효 {s['invalid']:>10,}   (좌표 {s['bad_coord']:,} / 점프 {s['jump']:,})")
    print(f"  계단식 {s['staircase']:>8,}   유지 (정상 갱신 지연)")
    print(f"  SOG NULL {s['sog_null']:>6,}   COG 보간 {s['cog_interp']:,} / NULL {s['cog_null']:,}")
    print(f"  잔존율 {100 * (s['n'] - s['invalid']) / max(s['n'], 1):.4f}%")
    return s


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("sessions", nargs="*")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--out-dir", default=None, help="기본: <data-dir>/clean")
    p.add_argument("--memory", default="8GB")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--lat-min", type=float, default=LAT_MIN)
    p.add_argument("--lat-max", type=float, default=LAT_MAX)
    p.add_argument("--lon-min", type=float, default=LON_MIN)
    p.add_argument("--lon-max", type=float, default=LON_MAX)
    p.add_argument("--sog-max", type=float, default=SOG_MAX)
    p.add_argument("--vpos-max", type=float, default=VPOS_MAX)
    p.add_argument("--cog-gap", type=int, default=COG_INTERP_MAX_GAP)
    p.add_argument("--gap-segment", type=int, default=GAP_SEGMENT)
    a = p.parse_args()

    data_dir = Path(a.data_dir)
    out_dir = Path(a.out_dir) if a.out_dir else data_dir / "clean"
    targets = ([data_dir / s for s in a.sessions] if a.sessions
               else sorted(d for d in data_dir.iterdir()
                           if d.is_dir() and d.name != "clean"))

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{a.memory}'")
    con.execute("SET preserve_insertion_order=false")
    if a.threads:
        con.execute(f"SET threads={a.threads}")

    tot = {}
    for t in targets:
        if not t.exists():
            print(f"[skip] {t} 없음", file=sys.stderr)
            continue
        try:
            s = run(con, t, out_dir, a)
            if s:
                for k in ("n", "invalid", "bad_coord", "jump", "staircase", "cog_interp"):
                    tot[k] = tot.get(k, 0) + s[k]
        except Exception as e:  # noqa: BLE001
            print(f"[error] {t.name}: {e}", file=sys.stderr)

    if tot:
        print(f"\n{'=' * 72}\n  합계\n{'=' * 72}")
        print(f"  행 {tot['n']:,}  무효 {tot['invalid']:,} "
              f"(좌표 {tot['bad_coord']:,} / 점프 {tot['jump']:,})")
        print(f"  계단식 {tot['staircase']:,}  COG 보간 {tot['cog_interp']:,}")
        print(f"  잔존율 {100 * (tot['n'] - tot['invalid']) / tot['n']:.5f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
