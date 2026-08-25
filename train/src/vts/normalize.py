"""VTS 항적 정규화 — 정제 parquet -> 공통 시간격자 parquet.

선박마다 관측 시각이 다르므로 공통 격자에 맞춰야 페어 계산이 가능합니다.
격자 시각의 앞뒤 실측점을 ASOF JOIN으로 찾아 보간하고,
로컬 직교좌표와 속도벡터를 붙입니다.

처리
    1. 격자 시각 생성 (선박 x 세그먼트 단위)
    2. 앞/뒤 실측점 ASOF JOIN
    3. 위치 선형보간 / COG 원형보간 / SOG 선형보간
    4. 앞뒤 간격이 interp_max 초과면 결측 처리
    5. 로컬 ENU 직교좌표 (x, y) 및 속도벡터 (vx, vy)
    6. 런 분리 (보간 불가 지점에서 끊음)

사용법
    python -m vts.normalize                        # 전 세션
    python -m vts.normalize session_2 session_12
    python -m vts.normalize --grid 15 --dry-run
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]

GRID_SEC = 10          # 격자 간격. 커버리지 근거는 README 참조
INTERP_MAX = 60        # 초. 앞뒤 실측점 간격이 이보다 크면 보간 금지
CENTER_LAT = 35.05     # 로컬 직교좌표 원점 (부산항)
CENTER_LON = 129.05
from vts.units import KT_MS as KT, M_PER_DEG_LAT, M_PER_DEG_LON_EQ   # 단위 상수는 units.py 한 곳에서

VEL_WINDOW = 6         # 위치차분 반폭(격자 스텝). 6 = ±60초


def vel_sql(a) -> str:
    """속도벡터 계산식. --vel-source 로 원천을 고릅니다.

    ais       AIS 가 보고한 SOG/COG 를 그대로 삼각분해 (기존 동작)
    position  실제 위치의 중앙차분. 저속에서 COG 가 불안정해지는 문제를
              우회합니다 — 속도가 0 에 가까우면 침로 자체가 정의되지 않아
              AIS COG 가 크게 튀고, 그 잡음이 CPA/TCPA 와 모델 피처
              양쪽으로 그대로 새어 들어갑니다(전수 실측: dcpa 1프레임
              급감이 0.612% -> 0.161%, 73.7% 감소).

    분모는 행 수가 아니라 실제 시각차라, 런 안에 격자 결측이 있어도
    맞습니다. 가장자리에서는 창을 좁혀 가며 한쪽차분까지 폴백하고,
    그래도 안 되면(런이 2행 미만) AIS 값을 씁니다.
    """
    if a.vel_source == "ais":
        return f"""
        round(sog_raw * {KT} * sin(radians(cog_raw)), 4)  AS vx,
        round(sog_raw * {KT} * cos(radians(cog_raw)), 4)  AS vy"""

    N = a.vel_window

    def diff(c):
        # 중앙차분(±N) -> 중앙차분(±1) -> 전진차분 -> 후진차분 -> AIS
        return f"""COALESCE(
            (LEAD({c}, {N}) OVER w - LAG({c}, {N}) OVER w)
                / NULLIF(LEAD(ep, {N}) OVER w - LAG(ep, {N}) OVER w, 0),
            (LEAD({c}, 1) OVER w - LAG({c}, 1) OVER w)
                / NULLIF(LEAD(ep, 1) OVER w - LAG(ep, 1) OVER w, 0),
            (LEAD({c}, 1) OVER w - {c})
                / NULLIF(LEAD(ep, 1) OVER w - ep, 0),
            ({c} - LAG({c}, 1) OVER w)
                / NULLIF(ep - LAG(ep, 1) OVER w, 0))"""

    return f"""
        round(COALESCE({diff('x')}, sog_raw * {KT} * sin(radians(cog_raw))), 4) AS vx,
        round(COALESCE({diff('y')}, sog_raw * {KT} * cos(radians(cog_raw))), 4) AS vy"""


def build_sql(path: str, a) -> str:
    G = a.grid
    # position 모드에서는 vx/vy 로부터 sog/cog 를 되돌려 씁니다. 모델 입력
    # 피처(sog_own, cog_own_sin/cos)와 ECM 조우유형도 같은 원천을 보게 해서,
    # 잡음 경로를 한쪽만 막고 다른 쪽은 열어두는 상태를 없앱니다.
    # AIS 원본은 sog_ais / cog_ais 로 남겨 대조할 수 있게 둡니다.
    if a.vel_source == "position":
        sog_cog = f"""
    round(sqrt(vx * vx + vy * vy) / {KT}, 3)                        AS sog,
    CASE WHEN vx IS NULL OR vy IS NULL THEN NULL
         ELSE round((degrees(atan2(vx, vy)) % 360 + 360) % 360, 2)
    END                                                             AS cog,
    round(sog_raw, 3)                                               AS sog_ais,
    cog_raw                                                         AS cog_ais,"""
    else:
        sog_cog = """
    round(sog_raw, 3)   AS sog,
    cog_raw             AS cog,"""

    return f"""
WITH obs AS (
    SELECT SHIP_CODE, seg_id, epoch(ts) AS ep, lat, lon, sog, cog
    FROM read_parquet('{path}')
    WHERE frame_valid AND seg_id IS NOT NULL
),

bounds AS (
    SELECT SHIP_CODE, seg_id, MIN(ep) AS e0, MAX(ep) AS e1
    FROM obs GROUP BY 1, 2
),

-- 세그먼트 구간을 덮는 격자 시각 생성
grid AS (
    SELECT b.SHIP_CODE, b.seg_id, g AS ep
    FROM bounds b,
         UNNEST(range(CAST(ceil(b.e0 / {G}) AS BIGINT) * {G},
                      CAST(floor(b.e1 / {G}) AS BIGINT) * {G} + 1, {G})) AS t(g)
),

-- 격자행과 실측행을 합쳐 한 번만 정렬. 앞/뒤 실측점을 윈도우로 확보
-- (ASOF JOIN 2회보다 정렬 1회가 빠름). is_grid ASC 로 동일 시각은 실측이 먼저
u AS (
    SELECT SHIP_CODE, seg_id, ep, TRUE AS is_grid,
           CAST(NULL AS DOUBLE) AS lat, CAST(NULL AS DOUBLE) AS lon,
           CAST(NULL AS DOUBLE) AS sog, CAST(NULL AS DOUBLE) AS cog
    FROM grid
    UNION ALL
    SELECT SHIP_CODE, seg_id, ep, FALSE, lat, lon, sog, cog FROM obs
),

nxt AS (
    SELECT SHIP_CODE, seg_id, ep,
        LAST_VALUE(CASE WHEN NOT is_grid THEN ep  END IGNORE NULLS) OVER p AS ep_p,
        LAST_VALUE(CASE WHEN NOT is_grid THEN lat END IGNORE NULLS) OVER p AS lat_p,
        LAST_VALUE(CASE WHEN NOT is_grid THEN lon END IGNORE NULLS) OVER p AS lon_p,
        LAST_VALUE(CASE WHEN NOT is_grid THEN sog END IGNORE NULLS) OVER p AS sog_p,
        LAST_VALUE(CASE WHEN NOT is_grid THEN cog END IGNORE NULLS) OVER p AS cog_p,
        FIRST_VALUE(CASE WHEN NOT is_grid THEN ep  END IGNORE NULLS) OVER n AS ep_n,
        FIRST_VALUE(CASE WHEN NOT is_grid THEN lat END IGNORE NULLS) OVER n AS lat_n,
        FIRST_VALUE(CASE WHEN NOT is_grid THEN lon END IGNORE NULLS) OVER n AS lon_n,
        FIRST_VALUE(CASE WHEN NOT is_grid THEN sog END IGNORE NULLS) OVER n AS sog_n,
        FIRST_VALUE(CASE WHEN NOT is_grid THEN cog END IGNORE NULLS) OVER n AS cog_n,
        is_grid
    FROM u
    WINDOW p AS (PARTITION BY SHIP_CODE, seg_id ORDER BY ep, is_grid
                 ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
           n AS (PARTITION BY SHIP_CODE, seg_id ORDER BY ep, is_grid
                 ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)
),

w AS (
    SELECT *,
        ep_n - ep_p                                   AS span,
        CASE WHEN ep_n = ep_p THEN 0.0
             ELSE (ep - ep_p) / NULLIF(ep_n - ep_p, 0) END AS wt,
        -- 앞뒤 실측점 간격이 임계를 넘으면 보간 불가
        (ep_p IS NOT NULL AND ep_n IS NOT NULL
         AND ep_n - ep_p <= {a.interp_max})            AS ok,
        is_grid
    FROM nxt
),

itp AS (
    SELECT SHIP_CODE, seg_id, ep, ep_p, ep_n, span, ok,
        ep - ep_p                                     AS gap_before,
        ep_n - ep                                     AS gap_after,
        (ep = ep_p OR ep = ep_n)                       AS is_exact,
        CASE WHEN ok THEN lat_p + (lat_n - lat_p) * wt END AS lat,
        CASE WHEN ok THEN lon_p + (lon_n - lon_p) * wt END AS lon,
        CASE WHEN ok THEN sog_p + (sog_n - sog_p) * wt END AS sog,
        -- COG는 sin/cos 분해 후 보간, 재합성 (359 -> 1 wrap 대응)
        CASE WHEN ok AND cog_p IS NOT NULL AND cog_n IS NOT NULL THEN
            (degrees(atan2(
                sin(radians(cog_p)) * (1 - wt) + sin(radians(cog_n)) * wt,
                cos(radians(cog_p)) * (1 - wt) + cos(radians(cog_n)) * wt))
             % 360 + 360) % 360
        END                                            AS cog
    FROM w WHERE is_grid
),

-- 부동소수점 반올림으로 360.0이 나오는 경우 보정
fix AS (
    SELECT * REPLACE (
        CASE WHEN round(cog, 2) >= 360 THEN 0 ELSE round(cog, 2) END AS cog
    ) FROM itp
),

-- 보간 불가 지점에서 런 분리 (연속 추적 구간 식별자)
brk AS (
    SELECT *, CASE WHEN NOT ok THEN 1 ELSE 0 END AS b FROM fix
),
run AS (
    SELECT *, SUM(b) OVER (PARTITION BY SHIP_CODE, seg_id ORDER BY ep
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS run_id
    FROM brk
),

-- 로컬 ENU 직교좌표 (m). 관제구역 규모에서 곡률 무시 가능.
-- 속도 계산이 이 값을 쓰므로 최종 SELECT 보다 앞에서 만듭니다.
xy AS (
    SELECT * EXCLUDE (sog, cog),
        sog AS sog_raw,
        cog AS cog_raw,
        round((lon - {a.center_lon}) * {M_PER_DEG_LON_EQ} * cos(radians({a.center_lat})), 2) AS x,
        round((lat - {a.center_lat}) * {M_PER_DEG_LAT}, 2)                               AS y
    FROM run
),

-- 속도벡터 (m/s). 동/북 성분. 런 경계를 넘지 않도록 run_id 까지 파티션합니다
-- (보간 불가 지점에서 끊긴 구간을 이어 미분하면 안 됩니다).
vel AS (
    SELECT *, {vel_sql(a)}
    FROM xy
    WINDOW w AS (PARTITION BY SHIP_CODE, seg_id, run_id ORDER BY ep)
)

SELECT
    SHIP_CODE,
    epoch_ms(CAST(ep * 1000 AS BIGINT))  AS t,
    seg_id,
    CAST(run_id AS INTEGER)             AS run_id,
    lat, lon, x, y,{sog_cog}
    vx, vy,
    NOT is_exact                        AS is_interp,
    CAST(gap_before AS INTEGER)         AS gap_before,
    CAST(gap_after  AS INTEGER)         AS gap_after,
    CAST(span AS INTEGER)               AS span,
    ok                                  AS valid
FROM vel
WHERE {'ok' if not a.keep_invalid else 'TRUE'}
"""


def summarize(con, rel: str) -> dict:
    r = con.sql(f"""
        SELECT COUNT(*) n,
               SUM(CASE WHEN is_interp THEN 1 ELSE 0 END) interp,
               SUM(CASE WHEN sog > 1 THEN 1 ELSE 0 END) moving,
               SUM(CASE WHEN cog IS NULL THEN 1 ELSE 0 END) cog_null,
               COUNT(DISTINCT SHIP_CODE) ships,
               COUNT(DISTINCT SHIP_CODE || '#' || seg_id || '#' || run_id) runs,
               MIN(t) t0, MAX(t) t1
        FROM {rel}
    """).fetchone()
    return dict(zip(["n", "interp", "moving", "cog_null", "ships", "runs", "t0", "t1"], r))


def run_session(con, src: Path, out_dir: Path, a) -> dict | None:
    if not sorted(src.glob("*.parquet")):
        return None
    sql = build_sql(str(src / "*.parquet"), a)
    name = src.name
    t0 = time.time()

    if a.dry_run:
        con.execute(f"CREATE OR REPLACE TEMP VIEW _g AS {sql}")
        s = summarize(con, "_g")
    else:
        dst = out_dir / name
        dst.mkdir(parents=True, exist_ok=True)
        out = dst / f"{name}_grid.parquet"
        con.execute(f"COPY ({sql}) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        s = summarize(con, f"read_parquet('{out}')")

    s["session"] = name
    s["sec"] = round(time.time() - t0, 1)
    n = max(s["n"], 1)
    print(f"\n{'=' * 72}\n  {name}   ({s['sec']}s)\n{'=' * 72}")
    print(f"  격자행 {s['n']:>12,}   선박 {s['ships']:>4}   런 {s['runs']:>8,}")
    print(f"  보간   {s['interp']:>12,}  ({100 * s['interp'] / n:5.1f}%)")
    print(f"  이동중 {s['moving']:>12,}  ({100 * s['moving'] / n:5.1f}%)   SOG>1kt")
    print(f"  COG결측{s['cog_null']:>12,}")
    return s


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("sessions", nargs="*")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--in-dir", default=None, help="기본: <data-dir>/clean")
    p.add_argument("--out-dir", default=None, help="기본: <data-dir>/grid")
    p.add_argument("--grid", type=int, default=GRID_SEC)
    p.add_argument("--interp-max", type=int, default=INTERP_MAX)
    p.add_argument("--center-lat", type=float, default=CENTER_LAT)
    p.add_argument("--center-lon", type=float, default=CENTER_LON)
    p.add_argument("--keep-invalid", action="store_true",
                   help="보간 불가 격자행도 valid=false로 남김")
    p.add_argument("--vel-source", choices=["ais", "position"], default="ais",
                   help="속도벡터 원천. ais=SOG/COG 삼각분해(기본), "
                        "position=위치 중앙차분 (저속 COG 잡음 우회)")
    p.add_argument("--vel-window", type=int, default=VEL_WINDOW,
                   help=f"위치차분 반폭(격자 스텝). 기본 {VEL_WINDOW} = ±{VEL_WINDOW * GRID_SEC}초")
    p.add_argument("--memory", default="8GB")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    data_dir = Path(a.data_dir)
    in_dir = Path(a.in_dir) if a.in_dir else data_dir / "clean"
    out_dir = Path(a.out_dir) if a.out_dir else data_dir / "grid"
    if not in_dir.exists():
        print(f"[error] {in_dir} 없음. preprocess 먼저 실행하세요.", file=sys.stderr)
        return 1

    targets = ([in_dir / s for s in a.sessions] if a.sessions
               else sorted(d for d in in_dir.iterdir() if d.is_dir()))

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
            s = run_session(con, t, out_dir, a)
            if s:
                for k in ("n", "interp", "moving"):
                    tot[k] = tot.get(k, 0) + s[k]
        except Exception as e:  # noqa: BLE001
            print(f"[error] {t.name}: {e}", file=sys.stderr)

    if tot:
        vs = (f"속도 {a.vel_source}"
              + (f" ±{a.vel_window * a.grid}초" if a.vel_source == "position" else ""))
        print(f"\n{'=' * 72}\n  합계  (격자 {a.grid}초, 보간임계 {a.interp_max}초, {vs})\n{'=' * 72}")
        print(f"  격자행 {tot['n']:,}   보간 {tot['interp']:,} "
              f"({100 * tot['interp'] / tot['n']:.1f}%)   "
              f"이동중 {tot['moving']:,} ({100 * tot['moving'] / tot['n']:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
