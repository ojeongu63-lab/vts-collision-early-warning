"""VTS 등급 + 라벨 생성 — 조우 프레임 -> 학습 라벨.

두 가지 라벨을 함께 만듭니다.

**구간최대 라벨** `y_h{H}` — [t, t+H] 구간의 최대 등급. 등급 자체는 DCPA/TCPA
임계로 정하고, 지평별로 하나씩 나옵니다.

**도달시간 라벨** `y_tau` / `tau_min` — 근접상황 진입까지 남은 시간으로 등급을
매깁니다. IALA G1110 2.3 이 세 등급을 같은 위험(shallow water)에 대해 회피
여유로만 구분하기 때문입니다.

    Warning    "sufficient manoeuvring space to avoid"
    Alarm      "minimum time and manoeuvring space to avoid"
    Emergency  "not able to avoid"

구간최대는 13분 내내 Emergency 로 평평해져 긴급성의 변화가 사라지는 반면,
도달시간은 시간이 흐르면 등급이 자연히 올라갑니다. 임계도 6개(DCPA 3 x TCPA 3)
에서 3개(D_c, T_c, T_req)로 줄어듭니다.

**진입 판정에 DCPA 조건이 필요합니다.** TCPA 만으로 사건을 정의하면 등속직진
공식이 82% 를 맞혀 예측 문제가 성립하지 않습니다(실측). DCPA 는 기동으로만
변하므로 CV 재현율이 32% 로 떨어집니다.

Warning 상한 15분은 실측 근거입니다. tau 20분을 넘으면 DCPA 3분 변화가 양수로
뒤집혀(멀어지는 중) 예측 신호가 사라집니다.

윈도우는 반드시 시간 기준(RANGE)입니다. 프레임 간격이 균일하지 않으므로
인덱스 슬라이싱(ROWS)을 쓰면 지평이 틀어집니다.

CV 베이스라인도 함께 생성합니다. 등속직진 가정에서는 t+H 등급이 결정론적으로
계산되므로, 모델은 이 베이스라인을 이겨야만 존재 가치가 있습니다.

출력
    <name>_labels.parquet

**진입에는 히스테리시스가 필요합니다**(`--hysteresis`). 진입 판정이 프레임마다
독립이면 DCPA 가 임계를 미세하게 오갈 때 등급이 뒤집힙니다 — 실측에서 0.291 과
0.309 사이(18m 차이)에서 3<->2 가 반복됐고 한 세션 최대 258 회였습니다.
그 깜빡임은 위험하지 않은 조우의 잡음이 아닙니다. 켜짐 11회 이상 세션은 78.1%
가 실제로 0.3nm 안으로 들어옵니다(켜짐 1회 세션은 27.0%) — 즉 가장 잘 배워야
할 구간의 학습 신호가 가장 심하게 망가져 있습니다.

유지 구간의 등급은 Alarm 입니다. Emergency 로 두면 E 가 3.10% -> 5.68% 로 뛰어
W+A 합계를 넘고 등급 체계가 평시/E 2단계로 무너집니다.

사용법
    python -m vts.label
    python -m vts.label session_9 --horizons 3 5 10 15
    python -m vts.label --emg 0.2 5 --alm 0.3 10 --wrn 0.5 15
    python -m vts.label --t-req 3          # 관제 개입시간 민감도
    python -m vts.label --hysteresis --out-dir data/labels_hyst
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

# --- 도달시간 라벨 -----------------------------------------------------------
TAU_DC = 0.3       # nm.  근접상황 진입 DCPA. 기존 ALM 임계와 동일
TAU_TC = 15.0      # 분.  진입 TCPA 상한. 페어링 8nm/25kt 의 물리적 상한 19분 안
T_REQ = 5.0        # 분.  관제 개입 소요(인지+VHF+항해사 판단). 근거 미확립 —
                   #      SV10 Ts 는 선박 선회시간만 담고 관제 개입은 범위 밖.
                   #      민감도 분석용 파라미터로 두고 3/5/8 비교.
WARN_MAX = 15.0    # 분.  Warning 상한. tau 20분 초과 구간은 DCPA 3분변화가
                   #      양수로 뒤집혀(멀어지는 중) 예측 신호가 없음(실측).
EXIT_DC = 0.5      # nm.  히스테리시스 이탈 DCPA. 기존 WRN 임계와 동일
EXIT_TC = 20.0     # 분.  히스테리시스 이탈 TCPA


def build_sql(path: str, a) -> str:
    hs = a.horizons
    # 히스테리시스 — 진입은 0.3/15 에서 켜고, 확실히 벗어날 때만 끕니다.
    # 실측에서 DCPA 가 0.291 <-> 0.309 를 오가는 동안 등급이 3<->2 로 뒤집혔고
    # 한 세션에서 최대 258 회 반복됐습니다. 그 깜빡임은 무해한 잡음이 아니라
    # 가장 위험한 조우에 몰려 있습니다 — 켜짐 11회 이상 세션은 78.1% 가 실제로
    # 0.3nm 안으로 들어옵니다(켜짐 1회 세션은 27.0%).
    #
    # 유지 구간을 E 가 아니라 A 로 두는 게 핵심입니다. 그냥 두면 E 가
    # 3.10% -> 5.68% 로 뛰어 W+A 합계를 넘고 등급 체계가 평시/E 2단계로
    # 무너집니다. "계속 주시하라"가 "긴급"은 아닙니다.
    # E 의 기준. 기본은 "진입 상태면 E"(기존 라벨 그대로)입니다.
    #
    # --emg-tc 를 주면 진입 상태 안에서 TCPA 로 E/A 를 가릅니다. 진입 조건은
    # DCPA 에 걸려 있고 DCPA 는 프레임마다 튀므로, 그걸 등급 경계로 쓰면
    # 래칭으로 상태를 안정시켜도 등급이 그대로 깜빡입니다(실측: 라벨 전환이
    # 1.25 -> 1.37 회/조우 로 오히려 늘었음). TCPA 는 최근접이 다가올수록
    # 단조 감소해서 튀지 않습니다 — 같은 래칭에서 0.59 회/조우.
    #
    # 부수 효과가 하나 더 있습니다. 최근접점을 지나면 TCPA 가 0 이 되는데,
    # 래칭이 걸려 있으면 이탈(DCPA>0.5)까지 E 가 유지됩니다. 기존 라벨은
    # 두 배가 가장 가까운 그 순간에 등급이 0 으로 떨어졌습니다.
    emg = f"tcpa_min <= {a.emg_tc}" if a.emg_tc else "TRUE"
    ent_h = (f"""COALESCE(last_value(
            CASE WHEN entered THEN 1
                 WHEN dcpa_nm > {a.exit_dc} OR tcpa_min > {a.exit_tc} THEN 0
                 END IGNORE NULLS) OVER (
            PARTITION BY sid ORDER BY ep
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 0) = 1"""
             if a.hysteresis else "entered")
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
        (MAX(ep) OVER s - ep)::INTEGER AS future_sec,
        -- 근접상황 진입 여부. DCPA 조건이 있어야 예측 문제가 성립합니다
        -- (TCPA 만으로 정의하면 등속직진이 82% 를 맞힘)
        (dcpa_nm <= {a.dc} AND tcpa_valid AND tcpa_min > 0
         AND tcpa_min <= {a.tc}) AS entered
    FROM sm
    WINDOW s AS (PARTITION BY sid)
),
hys AS (
    -- 히스테리시스가 꺼져 있으면 entered 를 그대로 복사합니다.
    SELECT *, {ent_h} AS entered_h FROM lab
),
tau AS (
    SELECT *,
        -- 미래 최초 진입까지 남은 시간(분). 진입이 없으면 NULL.
        -- ROWS UNBOUNDED FOLLOWING — 지평을 자르지 않아야 tau 분포를 볼 수 있고,
        -- 등급 경계는 아래에서 정합니다.
        (MIN(CASE WHEN entered_h THEN ep END) OVER (
            PARTITION BY sid ORDER BY ep
            ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) - ep) / 60.0 AS tau_min
    FROM hys
),
cvt AS (
    SELECT *,
        -- 등속직진 베이스라인. DCPA 는 불변이고 TCPA 만 1분에 1분씩 줄어드니
        -- 진입 시점이 결정론적으로 계산됩니다. DCPA 가 이미 조건 밖이면
        -- 영원히 진입하지 않는 것으로 봅니다(NULL).
        --
        -- 유지 상태에는 CV 에도 똑같이 0 을 줍니다. 래칭은 관측만으로 계산되는
        -- 인과적 상태라 CV 도 쓸 수 있고, 안 주면 베이스라인이 기동 예측 능력과
        -- 무관한 이유로 불리해져 비교가 무의미해집니다.
        CASE WHEN entered_h THEN 0.0
             WHEN NOT tcpa_valid OR tcpa_min <= 0 OR dcpa_nm > {a.dc} THEN NULL
             ELSE GREATEST(tcpa_min - {a.tc}, 0.0) END AS cv_tau
    FROM tau
)
SELECT * EXCLUDE (ep, tau_min, cv_tau),
    tau_min::FLOAT AS tau_min,
    cv_tau::FLOAT AS cv_tau,
    -- G1110 2.3: 세 등급은 같은 위험에 대한 회피 여유의 차이.
    CASE WHEN tau_min IS NULL         THEN 0  -- 진입 없음
         WHEN tau_min = 0 AND {emg}   THEN 3  -- not able to avoid
         WHEN tau_min = 0             THEN 2  -- 진입 상태이나 여유 있음
         WHEN tau_min <= {a.t_req}    THEN 2  -- minimum time to avoid
         WHEN tau_min <= {a.warn_max} THEN 1  -- sufficient space to avoid
         ELSE 0 END::TINYINT AS y_tau,
    CASE WHEN cv_tau IS NULL          THEN 0
         WHEN cv_tau = 0 AND {emg}    THEN 3
         WHEN cv_tau = 0              THEN 2
         WHEN cv_tau <= {a.t_req}     THEN 2
         WHEN cv_tau <= {a.warn_max}  THEN 1
         ELSE 0 END::TINYINT AS cv_ytau
FROM cvt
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

    t = con.sql(f"""
        SELECT
          ROUND(100.0*AVG(CASE WHEN y_tau=0 THEN 1 ELSE 0 END),2),
          ROUND(100.0*AVG(CASE WHEN y_tau=1 THEN 1 ELSE 0 END),2),
          ROUND(100.0*AVG(CASE WHEN y_tau=2 THEN 1 ELSE 0 END),2),
          ROUND(100.0*AVG(CASE WHEN y_tau=3 THEN 1 ELSE 0 END),2),
          ROUND(100.0*AVG(CASE WHEN entered THEN 1 ELSE 0 END),2),
          ROUND(100.0*AVG(CASE WHEN tau_min IS NOT NULL THEN 1 ELSE 0 END),2),
          ROUND(MEDIAN(tau_min), 1),
          ROUND(100.0*AVG(CASE WHEN y_tau=cv_ytau THEN 1 ELSE 0 END),2),
          ROUND(100.0*SUM(CASE WHEN y_tau>0 AND cv_ytau>0 THEN 1 ELSE 0 END)
                / NULLIF(SUM(CASE WHEN y_tau>0 THEN 1 ELSE 0 END),0),2),
          ROUND(MEDIAN(ABS(cv_tau - tau_min)), 2)
        FROM {rel}
    """).fetchone()
    print(f"  tau라벨  평시 {t[0]:5.2f}%  W {t[1]:5.2f}%  A {t[2]:5.2f}%  "
          f"E {t[3]:5.2f}%   현재진입 {t[4]:.2f}%  언젠가진입 {t[5]:.2f}%  "
          f"tau중앙 {t[6]}분")
    print(f"  CV(tau)  등급일치 {t[7]:.2f}%  경보재현 {t[8]}%  "
          f"|tau오차| 중앙 {t[9]}분")

    # 라벨 안정성 — 세션당 진입이 몇 번 켜졌다 꺼지는가.
    k = con.sql(f"""
        WITH a AS (SELECT sid, entered_h AS e,
                          LAG(entered_h) OVER (PARTITION BY sid ORDER BY t) pe
                   FROM {rel}),
        r AS (SELECT sid, SUM(CASE WHEN e AND (pe IS NULL OR NOT pe) THEN 1 ELSE 0 END) k
              FROM a GROUP BY sid)
        SELECT ROUND(AVG(k), 2), MAX(k), SUM(CASE WHEN k >= 4 THEN 1 ELSE 0 END)
        FROM r WHERE k >= 1
    """).fetchone()
    print(f"  진입켜짐  평균 {k[0]}회/세션  최대 {k[1]}회  4회이상 {k[2]:,}세션")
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
    p.add_argument("--dc", type=float, default=TAU_DC,
                   help="근접상황 진입 DCPA(nm)")
    p.add_argument("--tc", type=float, default=TAU_TC,
                   help="근접상황 진입 TCPA 상한(분)")
    p.add_argument("--t-req", type=float, default=T_REQ,
                   help="Alarm/Warning 경계(분). 관제 개입 소요시간")
    p.add_argument("--warn-max", type=float, default=WARN_MAX,
                   help="Warning 상한(분)")
    p.add_argument("--hysteresis", action="store_true",
                   help="진입 래칭. 한 번 진입하면 이탈 조건까지 유지")
    p.add_argument("--exit-dc", type=float, default=EXIT_DC,
                   help="히스테리시스 이탈 DCPA(nm)")
    p.add_argument("--exit-tc", type=float, default=EXIT_TC,
                   help="히스테리시스 이탈 TCPA(분)")
    p.add_argument("--emg-tc", type=float, default=None,
                   help="E 는 TCPA 가 이 값 이하일 때만. 생략하면 진입 상태 전체가 E")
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
    print(f"tau라벨  진입: DCPA<={a.dc}nm & 0<TCPA<={a.tc}분   "
          f"A/W 경계 {a.t_req}분   W 상한 {a.warn_max}분")
    print("히스테리시스  " + (f"켬 — 이탈: DCPA>{a.exit_dc}nm 또는 TCPA>{a.exit_tc}분"
                              if a.hysteresis else "끔")
          + (f"   E 기준: TCPA<={a.emg_tc}분" if a.emg_tc else "   E 기준: 진입 상태 전체"))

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
