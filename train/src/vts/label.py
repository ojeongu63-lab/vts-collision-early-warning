"""VTS 등급 + 라벨 생성 — 조우 프레임 -> 학습 라벨.

등급(현재 시점 위험도)은 중간 산출물이고, 라벨은 [t, t+H] 구간의 최대 등급입니다.
과거만 보고 미래 등급을 맞히는 문제로 만들어야 CPA 공식 근사가 아닌
예측 모델이 됩니다.

윈도우는 반드시 시간 기준(RANGE)입니다. 프레임 간격이 균일하지 않으므로
인덱스 슬라이싱(ROWS)을 쓰면 지평이 틀어집니다.

CV 베이스라인도 함께 생성합니다. 등속직진 가정에서는 t+H 등급이 결정론적으로
계산되므로, 모델은 이 베이스라인을 이겨야만 존재 가치가 있습니다.

출력
    <name>_labels.parquet

사용법
    python -m vts.label
    python -m vts.label session_9 --horizons 3 5 10 15
    python -m vts.label --emg 0.2 5 --alm 0.3 10 --wrn 0.5 15
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]

HORIZONS = [3, 5, 10, 15]     # 분
EMG = (0.2, 5.0)              # DCPA nm, TCPA 분
ALM = (0.3, 10.0)
WRN = (0.5, 15.0)
SMOOTH_SEC = 15               # 등급 평활 반폭. 단발 스파이크 제거
GRADE_NAMES = ["평시", "Warning", "Alarm", "Emergency"]


def build_sql(path: str, a) -> str:
    hs = a.horizons
    # 구간최대 라벨 — RANGE 로 시간 기준 윈도우
    ylab = ",\n        ".join(
        f"MAX(g) OVER (PARTITION BY sid ORDER BY ep "
        f"RANGE BETWEEN CURRENT ROW AND {h * 60} FOLLOWING)::TINYINT AS y_h{h}"
        for h in hs)
    # CV 베이스라인 — 등속직진이면 TCPA만 H만큼 줄고 DCPA는 불변.
    # 등급은 TCPA 감소에 단조증가하므로 구간최대 = 구간 끝 등급.
    cvlab = ",\n        ".join(
        f"CASE WHEN NOT tcpa_valid OR tcpa_min <= 0 THEN 0 "
        f"ELSE grade_of(dcpa_nm, GREATEST(tcpa_min - {h}, 0.001)) END::TINYINT AS cv_h{h}"
        for h in hs)

    smooth = (f"CAST(round(median(g0) OVER (PARTITION BY sid ORDER BY ep "
              f"RANGE BETWEEN {a.smooth} PRECEDING AND {a.smooth} FOLLOWING)) AS TINYINT)"
              if a.smooth > 0 else "g0")

    return f"""
WITH f AS (
    SELECT *, epoch(t)::BIGINT AS ep,
        CASE WHEN NOT tcpa_valid THEN 0
             ELSE grade_of(dcpa_nm, tcpa_min) END::TINYINT AS g0
    FROM read_parquet('{path}')
),
sm AS (
    SELECT * EXCLUDE (g0), {smooth} AS g FROM f
),
lab AS (
    SELECT *,
        {ylab},
        {cvlab},
        (ep - MIN(ep) OVER s)::INTEGER AS hist_sec,
        (MAX(ep) OVER s - ep)::INTEGER AS future_sec
    FROM sm
    WINDOW s AS (PARTITION BY sid)
)
SELECT * EXCLUDE (ep) FROM lab
"""


MACRO = f"""
CREATE OR REPLACE MACRO grade_of(d, tc) AS
    CASE WHEN tc IS NULL OR tc <= 0 THEN 0
         WHEN d <= {{emg_d}} AND tc <= {{emg_t}} THEN 3
         WHEN d <= {{alm_d}} AND tc <= {{alm_t}} THEN 2
         WHEN d <= {{wrn_d}} AND tc <= {{wrn_t}} THEN 1
         ELSE 0 END
"""


def run_session(con, src: Path, out_dir: Path, a) -> dict | None:
    fp = src / f"{src.name}_frames.parquet"
    if not fp.exists():
        return None
    name = src.name
    t0 = time.time()
    sql = build_sql(str(fp), a)

    if a.dry_run:
        con.execute(f"CREATE OR REPLACE TEMP VIEW _l AS {sql}")
        rel = "_l"
    else:
        dst = out_dir / name
        dst.mkdir(parents=True, exist_ok=True)
        out = dst / f"{name}_labels.parquet"
        con.execute(f"COPY ({sql}) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        rel = f"read_parquet('{out}')"

    n = con.sql(f"SELECT COUNT(*) FROM {rel}").fetchone()[0]
    gd = con.sql(f"SELECT g, COUNT(*) c FROM {rel} GROUP BY 1 ORDER BY 1").fetchall()
    sec = round(time.time() - t0, 1)

    print(f"\n{'=' * 74}\n  {name}   ({sec}s)\n{'=' * 74}")
    print(f"  프레임 {n:,}")
    print("  현재등급  " + "  ".join(
        f"{GRADE_NAMES[g]} {c / n * 100:.2f}%" for g, c in gd))

    for h in a.horizons:
        r = con.sql(f"""
            SELECT
              ROUND(100.0*AVG(CASE WHEN y_h{h}=0 THEN 1 ELSE 0 END),2),
              ROUND(100.0*AVG(CASE WHEN y_h{h}=1 THEN 1 ELSE 0 END),2),
              ROUND(100.0*AVG(CASE WHEN y_h{h}=2 THEN 1 ELSE 0 END),2),
              ROUND(100.0*AVG(CASE WHEN y_h{h}=3 THEN 1 ELSE 0 END),2),
              ROUND(100.0*AVG(CASE WHEN y_h{h}=cv_h{h} THEN 1 ELSE 0 END),2),
              SUM(CASE WHEN future_sec >= {h * 60} THEN 1 ELSE 0 END)
            FROM {rel}
        """).fetchone()
        print(f"  H={h:>2}분  평시 {r[0]:5.2f}%  W {r[1]:5.2f}%  A {r[2]:5.2f}%  "
              f"E {r[3]:5.2f}%   CV일치 {r[4]:5.2f}%   가용 {r[5]:,}")
    return {"session": name, "n": n, "sec": sec}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("sessions", nargs="*")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--in-dir", default=None, help="기본: <data-dir>/sessions")
    p.add_argument("--out-dir", default=None, help="기본: <data-dir>/labels")
    p.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    p.add_argument("--emg", type=float, nargs=2, default=EMG, metavar=("NM", "MIN"))
    p.add_argument("--alm", type=float, nargs=2, default=ALM, metavar=("NM", "MIN"))
    p.add_argument("--wrn", type=float, nargs=2, default=WRN, metavar=("NM", "MIN"))
    p.add_argument("--smooth", type=int, default=SMOOTH_SEC,
                   help="등급 평활 반폭(초). 0이면 끔")
    p.add_argument("--memory", default="8GB")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    data_dir = Path(a.data_dir)
    in_dir = Path(a.in_dir) if a.in_dir else data_dir / "sessions"
    out_dir = Path(a.out_dir) if a.out_dir else data_dir / "labels"
    if not in_dir.exists():
        print(f"[error] {in_dir} 없음. sessionize 먼저 실행하세요.", file=sys.stderr)
        return 1

    targets = ([in_dir / s for s in a.sessions] if a.sessions
               else sorted(d for d in in_dir.iterdir() if d.is_dir()))

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{a.memory}'")
    con.execute("SET preserve_insertion_order=false")
    con.execute(MACRO.format(emg_d=a.emg[0], emg_t=a.emg[1],
                             alm_d=a.alm[0], alm_t=a.alm[1],
                             wrn_d=a.wrn[0], wrn_t=a.wrn[1]))

    print(f"임계값  E: DCPA<={a.emg[0]}nm & TCPA<={a.emg[1]}분  "
          f"A: {a.alm[0]}/{a.alm[1]}  W: {a.wrn[0]}/{a.wrn[1]}   평활 ±{a.smooth}s")

    tot = 0
    for t in targets:
        if not t.exists():
            print(f"[skip] {t} 없음", file=sys.stderr)
            continue
        try:
            r = run_session(con, t, out_dir, a)
            if r:
                tot += r["n"]
        except Exception as e:  # noqa: BLE001
            print(f"[error] {t.name}: {e}", file=sys.stderr)

    if tot:
        print(f"\n{'=' * 74}\n  합계 {tot:,}행\n{'=' * 74}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
