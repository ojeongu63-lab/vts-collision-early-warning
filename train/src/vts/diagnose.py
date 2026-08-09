"""VTS 항적 parquet 세션 진단.

사용법:
    python -m vts.diagnose                    # data/ 아래 전 세션
    python -m vts.diagnose session_12         # 특정 세션
    python -m vts.diagnose --sample 5         # 선박 1/5만 (대용량 세션용)
    python -m vts.diagnose --out reports/diagnose.json   # 결과 JSON 저장
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]

# 관제 중심 (부산항) — 거리별 수신률 계산 기준
CENTER_LAT, CENTER_LON = 35.05, 129.05

GRIDS = [5, 10, 15, 30, 60]
GAP_THRESHOLDS = [30, 60, 120, 300, 600]


def build_views(con, path, sample):
    where = f"WHERE hash(SHIP_CODE) % {sample} = 0" if sample else ""

    con.execute(f"""
        CREATE OR REPLACE VIEW base AS
        SELECT
            SHIP_CODE,
            CAST(dSOG AS DOUBLE)        AS dSOG,
            CAST(dCOG AS DOUBLE) / 10.0 AS dCOG,   -- 10배 스케일 해제
            CAST(dLat AS DOUBLE)        AS dLat,
            CAST(dLon AS DOUBLE)        AS dLon,
            szMsgSendDT                 AS ts       -- 이미 TIMESTAMP
        FROM read_parquet('{path}')
        {where}
    """)
    # 아래 d 뷰는 그대로 두시면 됩니다

    con.execute("""
        CREATE OR REPLACE VIEW d AS
        SELECT
            *,
            epoch(ts) AS ep,
            epoch(ts) - LAG(epoch(ts)) OVER w AS dt,
            sqrt(
                pow((dLat - LAG(dLat) OVER w) * 110540, 2) +
                pow((dLon - LAG(dLon) OVER w) * 111320 * cos(radians(35)), 2)
            ) AS step_m
        FROM base
        WINDOW w AS (PARTITION BY SHIP_CODE ORDER BY ts)
    """)


def overview(con) -> dict:
    row = con.sql("""
        SELECT
            COUNT(*)                                        AS rows,
            COUNT(DISTINCT SHIP_CODE)                       AS ships,
            MIN(ts)                                         AS t0,
            MAX(ts)                                         AS t1,
            epoch(MAX(ts) - MIN(ts)) / 86400.0              AS days
        FROM base
    """).fetchone()
    rows, ships, t0, t1, days = row
    return {
        "rows": rows,
        "ships": ships,
        "t0": str(t0),
        "t1": str(t1),
        "days": round(days, 2),
        "rows_per_ship_day": round(rows / ships / days) if ships and days else None,
    }


def interval_profile(con) -> tuple[list, float]:
    """보고 간격 상위 빈도 + 3의 배수 비율 (3초 격자 가설 검증)."""
    top = con.sql("""
        SELECT dt, COUNT(*) AS n,
               ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
        FROM d WHERE dt IS NOT NULL
        GROUP BY dt ORDER BY n DESC LIMIT 12
    """).fetchall()
    mult3 = con.sql("""
        SELECT ROUND(100.0 * AVG(CASE WHEN dt % 3 = 0 THEN 1 ELSE 0 END), 2)
        FROM d WHERE dt IS NOT NULL
    """).fetchone()[0]
    return top, mult3


def grid_coverage(con) -> list[dict]:
    """격자 크기별 커버리지.

    커버리지 = (샘플이 1개 이상인 bin 수) / (선박 재실구간이 덮는 bin 수)
    격자를 키울수록 100%에 수렴 -> 실용 임계를 찾는 것이 목적.
    """
    out = []
    for g in GRIDS:
        r = con.sql(f"""
            WITH b AS (
                SELECT SHIP_CODE, CAST(ep / {g} AS BIGINT) AS bin, COUNT(*) AS n
                FROM d GROUP BY 1, 2
            ), span AS (
                SELECT SHIP_CODE, (MAX(ep) - MIN(ep)) / {g} + 1 AS expect
                FROM d GROUP BY 1
            )
            SELECT
                (SELECT COUNT(*) FROM b)                          AS bins,
                (SELECT SUM(expect) FROM span)                    AS expect,
                (SELECT MEDIAN(n) FROM b)                         AS med_n,
                (SELECT 100.0 * AVG(CASE WHEN n = 1 THEN 1 ELSE 0 END) FROM b) AS pct_single
        """).fetchone()
        bins, expect, med_n, pct_single = r
        out.append({
            "grid_s": g,
            "coverage_pct": round(100.0 * bins / expect, 1) if expect else None,
            "median_samples": round(med_n, 1) if med_n is not None else None,
            "pct_single_sample": round(pct_single, 1) if pct_single is not None else None,
        })
    return out


def gap_profile(con) -> dict:
    sel = ", ".join(f"SUM(CASE WHEN dt > {t} THEN 1 ELSE 0 END) AS g{t}" for t in GAP_THRESHOLDS)
    r = con.sql(f"SELECT {sel}, COUNT(*) AS total FROM d WHERE dt IS NOT NULL").fetchone()
    total = r[-1]
    return {
        f">{t}s": {"n": int(r[i]), "pct": round(100.0 * r[i] / total, 3)}
        for i, t in enumerate(GAP_THRESHOLDS)
    } | {"total": int(total)}


def range_profile(con) -> list:
    """관제 중심 거리 구간별 수신 간격 — 외곽 조우의 라벨 신뢰도 판단용."""
    return con.sql(f"""
        SELECT
            CASE k WHEN 0 THEN '0-5' WHEN 1 THEN '5-10'
                   WHEN 2 THEN '10-20' WHEN 3 THEN '20-40'
                   ELSE '40+' END                     AS range_nm,
            COUNT(*)                                  AS n,
            MEDIAN(dt)                                AS med_dt,
            QUANTILE_CONT(dt, 0.9)                    AS p90_dt
        FROM (
            SELECT dt,
                   CASE WHEN r < 5 THEN 0 WHEN r < 10 THEN 1
                        WHEN r < 20 THEN 2 WHEN r < 40 THEN 3 ELSE 4 END AS k
            FROM (
                SELECT dt,
                       sqrt(pow((dLat - {CENTER_LAT}) * 60, 2) +
                            pow((dLon - {CENTER_LON}) * 60 * cos(radians(35)), 2)) AS r
                FROM d WHERE dt IS NOT NULL
            )
        )
        GROUP BY k ORDER BY k
    """).fetchall()


def quality_flags(con) -> dict:
    stopped, cog_int, la0, la1, lo0, lo1 = con.sql("""
        SELECT
            ROUND(100.0 * AVG(CASE WHEN dSOG < 0.5 THEN 1 ELSE 0 END), 1),
            BOOL_AND(dCOG = FLOOR(dCOG)),
            ROUND(MIN(dLat), 2), ROUND(MAX(dLat), 2),
            ROUND(MIN(dLon), 2), ROUND(MAX(dLon), 2)
        FROM base
    """).fetchone()

    gt40, gt100, tot = con.sql("""
        SELECT SUM(CASE WHEN v > 40 THEN 1 ELSE 0 END),
               SUM(CASE WHEN v > 100 THEN 1 ELSE 0 END),
               COUNT(*)
        FROM (SELECT step_m / dt * 1.944 AS v FROM d WHERE dt IS NOT NULL AND dt > 0)
    """).fetchone()

    return {
        "pct_sog_below_0.5": stopped,
        "cog_is_integer": bool(cog_int),
        "lat_range": [la0, la1],
        "lon_range": [lo0, lo1],
        "jump_gt40kt": int(gt40 or 0),
        "jump_gt100kt": int(gt100 or 0),
        "jump_total_rows": int(tot),
    }


def diagnose_session(con, session_dir: Path, sample: int | None) -> dict:
    files = sorted(session_dir.glob("*.parquet"))
    if not files:
        return {}
    path = str(session_dir / "*.parquet")
    build_views(con, path, sample)

    ov = overview(con)
    top, mult3 = interval_profile(con)
    cov = grid_coverage(con)
    gaps = gap_profile(con)
    rng = range_profile(con)
    qf = quality_flags(con)

    print(f"\n{'=' * 78}")
    print(f"  {session_dir.name}" + (f"   [선박 1/{sample} 샘플]" if sample else ""))
    print(f"{'=' * 78}")
    print(f"  행 {ov['rows']:,} / 선박 {ov['ships']}척 / {ov['t0']} ~ {ov['t1']} ({ov['days']}일)")
    print(f"  척·일당 행 수: {ov['rows_per_ship_day']:,}")

    print(f"\n  [1] 보고 간격  (3의 배수 비율: {mult3}%)")
    for dt, n, pct in top[:8]:
        print(f"      {dt:>7.0f}s : {n:>10,}  {pct:>6.2f}%")

    print("\n  [2] 격자별 커버리지  ★")
    print(f"      {'격자':>6} {'커버리지':>9} {'bin당 중앙':>11} {'샘플1개bin':>11}")
    for c in cov:
        print(f"      {c['grid_s']:>4}s {c['coverage_pct']:>8.1f}% "
              f"{c['median_samples']:>10.1f} {c['pct_single_sample']:>10.1f}%")

    print("\n  [3] 갭 분포")
    for t in GAP_THRESHOLDS:
        k = f">{t}s"
        print(f"      {k:>7} : {gaps[k]['n']:>10,}  ({gaps[k]['pct']:>6.3f}%)")

    print("\n  [4] 중심거리별 수신 간격")
    print(f"      {'거리(nm)':>9} {'행수':>12} {'중앙':>7} {'p90':>7}")
    for rb, n, med, p90 in rng:
        print(f"      {rb:>9} {n:>12,} {med:>7.0f} {p90:>7.0f}")

    print("\n  [5] 품질")
    print(f"      SOG<0.5 비율      : {qf['pct_sog_below_0.5']}%")
    print(f"      COG 정수 양자화   : {qf['cog_is_integer']}")
    print(f"      위도 범위         : {qf['lat_range']}")
    print(f"      경도 범위         : {qf['lon_range']}")
    print(f"      점프 >40kt/>100kt : {qf['jump_gt40kt']:,} / {qf['jump_gt100kt']:,}")

    return {
        "session": session_dir.name, "overview": ov, "pct_dt_multiple_of_3": mult3,
        "interval_top": [{"dt": d_, "n": n, "pct": p} for d_, n, p in top],
        "grid_coverage": cov, "gaps": gaps,
        "range_profile": [{"range_nm": a, "n": b, "med_dt": c_, "p90_dt": d_} for a, b, c_, d_ in rng],
        "quality": qf,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*", help="세션 이름 (미지정 시 전체)")
    ap.add_argument("--sample", type=int, default=None, help="선박 1/N 샘플링")
    ap.add_argument("--memory", default="8GB")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out", default=None, help="JSON 저장 경로")
    a = ap.parse_args()

    data_dir = Path(a.data_dir)
    targets = ([data_dir / s for s in a.sessions] if a.sessions
               else sorted(p for p in data_dir.iterdir() if p.is_dir()))

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{a.memory}'")
    con.execute("SET preserve_insertion_order=false")

    results = []
    for t in targets:
        if not t.exists():
            print(f"[skip] {t} 없음", file=sys.stderr)
            continue
        try:
            r = diagnose_session(con, t, a.sample)
            if r:
                results.append(r)
        except Exception as e:  # noqa: BLE001
            print(f"[error] {t.name}: {e}", file=sys.stderr)

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"\n저장: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
