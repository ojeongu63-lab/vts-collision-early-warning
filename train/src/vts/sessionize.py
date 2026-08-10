"""VTS 조우 세션화 — 페어 프레임 -> 조우 세션.

거리 조건만으로 세션을 묶습니다(관대 방식). 접근/이격은 프레임 컬럼으로
유지하므로, '멀어지다 다시 접근'하는 패턴이 한 세션 안에 온전히 남습니다.

세션 반경을 페어링 반경(8nm)보다 좁게 두는 이유는 완충지대 확보입니다.
6nm 진입 시점 이전 데이터가 이미 있어 입력 시퀀스가 잘리지 않습니다.

출력
    <name>_frames.parquet    : 페어 프레임 + sid
    <name>_sessions.parquet  : 세션 1행 요약

사용법
    python -m vts.sessionize
    python -m vts.sessionize session_9 --radius 6 --gap 180 --min-dur 120
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]

SESSION_RADIUS_NM = 6.0   # H=15분 x 접근속도 25kt = 6.25nm 대응
GAP_SEC = 180             # 조건 미충족이 이보다 길면 다른 조우로 분리
MIN_DUR_SEC = 120         # 이보다 짧은 세션은 폐기


def frames_sql(path: str, a) -> str:
    return f"""
WITH f AS (
    SELECT *, epoch(t)::BIGINT AS ep
    FROM read_parquet('{path}')
    WHERE rng_nm < {a.radius}
),
brk AS (
    SELECT *, CASE WHEN ep - LAG(ep) OVER w > {a.gap} THEN 1 ELSE 0 END AS b
    FROM f
    WINDOW w AS (PARTITION BY ship_a, ship_b ORDER BY ep)
),
num AS (
    SELECT *, SUM(b) OVER (PARTITION BY ship_a, ship_b ORDER BY ep
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS k
    FROM brk
),
dur AS (
    SELECT *,
        MAX(ep) OVER p - MIN(ep) OVER p AS sess_dur,
        COUNT(*)  OVER p                AS sess_n
    FROM num
    WINDOW p AS (PARTITION BY ship_a, ship_b, k)
)
SELECT * EXCLUDE (b, k, ep, sess_dur, sess_n),
       ship_a || '|' || ship_b || '|' || k::VARCHAR AS sid
FROM dur
WHERE sess_dur >= {a.min_dur}
"""


def sessions_sql(frames_rel: str) -> str:
    """세션 1행 요약. 조우유형은 NA/SF를 뺀 나머지의 최빈값."""
    return f"""
SELECT
    sid, ship_a, ship_b,
    MIN(t)                                          AS t_start,
    MAX(t)                                          AS t_end,
    ROUND(epoch(MAX(t) - MIN(t)) / 60.0, 2)         AS dur_min,
    COUNT(*)                                        AS n_frames,
    ROUND(MIN(rng_nm), 4)                           AS min_rng_nm,
    ROUND(MIN(dcpa_nm), 4)                          AS min_dcpa_nm,
    ROUND(MIN(CASE WHEN range_rate < 0 THEN dcpa_nm END), 4) AS min_dcpa_appr,
    ROUND(AVG(CASE WHEN range_rate < 0 THEN 1.0 ELSE 0 END), 3) AS frac_appr,
    ROUND(AVG(CASE WHEN interp_a OR interp_b THEN 1.0 ELSE 0 END), 3) AS frac_interp,
    MAX(gap_max)                                    AS gap_max,
    mode(CASE WHEN ecm_ab NOT IN (0, 1) THEN ecm_ab END) AS ecm_ab_mode,
    mode(CASE WHEN ecm_ba NOT IN (0, 1) THEN ecm_ba END) AS ecm_ba_mode
FROM {frames_rel}
GROUP BY sid, ship_a, ship_b
"""


def run_session(con, src: Path, out_dir: Path, a) -> dict | None:
    if not sorted(src.glob("*.parquet")):
        return None
    name = src.name
    path = str(src / "*.parquet")
    t0 = time.time()

    con.execute(f"CREATE OR REPLACE TEMP VIEW _fr AS {frames_sql(path, a)}")

    if a.dry_run:
        frel = "_fr"
    else:
        dst = out_dir / name
        dst.mkdir(parents=True, exist_ok=True)
        fp = dst / f"{name}_frames.parquet"
        con.execute(f"COPY (SELECT * FROM _fr) TO '{fp}' "
                    f"(FORMAT PARQUET, COMPRESSION ZSTD)")
        frel = f"read_parquet('{fp}')"
        sp = dst / f"{name}_sessions.parquet"
        con.execute(f"COPY ({sessions_sql(frel)}) TO '{sp}' "
                    f"(FORMAT PARQUET, COMPRESSION ZSTD)")

    srel = (f"({sessions_sql(frel)})" if a.dry_run
            else f"read_parquet('{out_dir / name / (name + '_sessions.parquet')}')")

    n_fr = con.sql(f"SELECT COUNT(*) FROM {frel}").fetchone()[0]
    r = con.sql(f"""
        SELECT COUNT(*) n, ROUND(MEDIAN(dur_min), 1) med,
               ROUND(QUANTILE_CONT(dur_min, 0.9), 1) p90,
               SUM(CASE WHEN dur_min >= 20 THEN 1 ELSE 0 END) ge20,
               SUM(CASE WHEN min_dcpa_appr <= 0.5 THEN 1 ELSE 0 END) le05,
               SUM(CASE WHEN min_dcpa_appr <= 0.3 THEN 1 ELSE 0 END) le03,
               SUM(CASE WHEN min_dcpa_appr <= 0.2 THEN 1 ELSE 0 END) le02,
               COUNT(DISTINCT ship_a || ship_b) pairs
        FROM {srel}
    """).fetchone()
    n_se, med, p90, ge20, le05, le03, le02, pairs = r
    sec = round(time.time() - t0, 1)

    print(f"\n{'=' * 72}\n  {name}   ({sec}s)\n{'=' * 72}")
    print(f"  프레임 {n_fr:>12,}   세션 {n_se:>9,}   고유페어 {pairs:>7,}")
    print(f"  지속시간  중앙 {med}분  p90 {p90}분  20분이상 {ge20:,}")
    print(f"  최소DCPA(접근중)  <=0.5nm {le05:,}  <=0.3nm {le03:,}  <=0.2nm {le02:,}")
    return {"session": name, "frames": n_fr, "sessions": n_se,
            "le05": le05, "le03": le03, "le02": le02, "sec": sec}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("sessions", nargs="*")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--in-dir", default=None, help="기본: <data-dir>/pairs")
    p.add_argument("--out-dir", default=None, help="기본: <data-dir>/sessions")
    p.add_argument("--radius", type=float, default=SESSION_RADIUS_NM, help="nm")
    p.add_argument("--gap", type=int, default=GAP_SEC, help="초")
    p.add_argument("--min-dur", type=int, default=MIN_DUR_SEC, help="초")
    p.add_argument("--memory", default="8GB")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    data_dir = Path(a.data_dir)
    in_dir = Path(a.in_dir) if a.in_dir else data_dir / "pairs"
    out_dir = Path(a.out_dir) if a.out_dir else data_dir / "sessions"
    if not in_dir.exists():
        print(f"[error] {in_dir} 없음. pairing 먼저 실행하세요.", file=sys.stderr)
        return 1

    targets = ([in_dir / s for s in a.sessions] if a.sessions
               else sorted(d for d in in_dir.iterdir() if d.is_dir()))

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{a.memory}'")
    con.execute("SET preserve_insertion_order=false")

    tot = {"frames": 0, "sessions": 0, "le05": 0, "le03": 0, "le02": 0}
    for t in targets:
        if not t.exists():
            print(f"[skip] {t} 없음", file=sys.stderr)
            continue
        try:
            r = run_session(con, t, out_dir, a)
            if r:
                for k in tot:
                    tot[k] += r[k]
        except Exception as e:  # noqa: BLE001
            print(f"[error] {t.name}: {e}", file=sys.stderr)

    if tot["sessions"]:
        print(f"\n{'=' * 72}\n  합계  (반경 {a.radius}nm, 갭 {a.gap}s, 최소 {a.min_dur}s)"
              f"\n{'=' * 72}")
        print(f"  프레임 {tot['frames']:,}   세션 {tot['sessions']:,}")
        print(f"  최소DCPA <=0.5nm {tot['le05']:,}  <=0.3nm {tot['le03']:,}"
              f"  <=0.2nm {tot['le02']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
