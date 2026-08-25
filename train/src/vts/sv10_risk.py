"""SV10 선박 제원 반영 충돌위험도 — 조우 프레임에 위험도 부여.

SV10 명세서(KeN-DDS-SV10-013 v2.1) 3.3.2 "선박 제원을 반영한 충돌위험도 추론
알고리즘" 을 그대로 이식합니다. J. Lisowski 산출식이며 원 구현은 SV10 소스의
`Deal_Param.cpp:get_CollRisk*` 입니다.

    Ds = L x 3.0 / 1852                      안전영역 반경(NM). Circular Domain [3L]
    Ts = (L x 7.85 / 1852) / SOG x 60        회피기동 소요시간(분). Advance 4L -> 2Lpi/0.8
    R  = [a1(DCPA/Ds)^2 + a2(TCPA/Ts)^2 + a3(D/Ds)^2 + 1]^(-1/2)

핵심은 안전영역이 선박 길이에 비례한다는 점입니다. 같은 DCPA/TCPA 라도 150m
선박은 50m 선박보다 위험도가 크게 잡힙니다(명세서 표 3-3: DCPA 0.25NM,
TCPA 2분, 12kt 에서 0.67 vs 0.94).

SV10 은 조우쌍을 사전에 식별하지 않고 실시간 동적정보에 바로 적용하지만,
공식이 쌍 단위 입력만 쓰므로 이미 페어링된 우리 프레임에 적용해도 값은
동일합니다. 다만 8nm 밖 쌍이 빠져 있어 분포는 SV10 운영값보다 고위험 쪽으로
치우칩니다.

길이를 모르는 선박은 위험도를 내지 않습니다(NULL). SV10 은 이때 기본 80m 를
쓰지만(5.1.4), 우리 결측분은 어선 계열이 많아 80m 를 넣으면 안전영역이 실제의
여러 배로 잡혀 위험도가 왜곡됩니다. 값을 지어내는 대신 비운 뒤 `risk_valid`
로 표시합니다.

**TCPA 는 부호를 살려서 넣습니다.** 명세서 표는 접근 중 사례만 담고 있어
최근접을 지난 쌍의 처리는 우리가 정해야 합니다. pairing 이 저장하는
`tcpa_min`/`tcpa_raw` 는 음수를 0 으로 눌러 두는데, 그 0 을 그대로 쓰면 a2 항이
사라져 **멀어지는 쌍이 다가오는 쌍보다 위험하게** 나옵니다(실측 0.5nm 미만
구간 중앙값 이격 0.5124 vs 접근 0.4603, 상대운동 없음 0.8271). 부호를 복원해
넣으면 접근 0.4603 > 통과 0.3915 > 정지 0.2123 로 순서가 바로잡히고, 접근
구간의 값은 그대로입니다(최대차 1.3e-07 — 명세서 대조 그대로 통과).

`cpa_state` 로 접근(A)/통과(B)/상대운동없음(C) 을 명시합니다. C 는 복원값이
수치적으로 불안정해 위험도를 내지 않습니다.

출력
    data/risk/session_N/session_N_risk.parquet   (frames 와 1:1, sid+t 로 조인)

사용법
    python -m vts.sv10_risk
    python -m vts.sv10_risk session_9 --report
    python -m vts.sv10_risk --verify          # 명세서 표 3-3/3-4 대조만
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]

A1, A2, A3 = 0.0174932, 0.287459817, 0.000215982   # 명세서 5.1.6 Weight coefficients
DOMAIN = 3.0        # Ship Domain, circular domain [3L 적용]
ADVANCE = 7.85      # 2L x pi / 0.8
from vts.units import NM_M   # 단위 상수는 units.py 한 곳에서

SOG_FLOOR = 0.1     # kt. 정박/표류 시 Ts 발산 방지 — SV10 원본에는 가드가 없음

# 위험도 매크로. 길이를 모르면 NULL — 기본값으로 메우지 않습니다.
MACRO = f"""
CREATE OR REPLACE MACRO sv10_risk(loa, sog, dcpa, tcpa, dist) AS
    CASE WHEN loa IS NULL OR loa <= 0 THEN NULL ELSE
        pow(
            {A1} * pow(dcpa / (loa * {DOMAIN} / {NM_M}), 2)
          + {A2} * pow(tcpa / ((loa * {ADVANCE} / {NM_M})
                               / GREATEST(sog, {SOG_FLOOR}) * 60.0), 2)
          + {A3} * pow(dist / (loa * {DOMAIN} / {NM_M}), 2)
          + 1.0, -0.5)
    END
"""

# 공식은 TCPA 를 "최근접까지 남은 시간"으로 씁니다. 그런데 pairing 은 최근접을
# 이미 지난 쌍의 음수 TCPA 를 0 으로 눌러 저장합니다(tcpa_raw = max(tcpa_s, 0)).
# 그 0 이 a2 항을 통째로 지워 분모를 줄이므로, 멀어지는 쌍이 다가오는 쌍보다
# 위험하게 나옵니다 — 실측에서 0.5nm 미만 구간 위험도 중앙값이 이격 0.5124
# vs 접근 0.4603 으로 역전돼 있었고, 상대운동이 없는 쌍은 0.8271 로 최고였습니다.
#
# 부호는 저장된 컬럼만으로 정확히 복원됩니다. tcpa_s = -dot/|v|^2 이고
# dot = range_rate * rng, |v| = rel_speed 이므로:
#
#     tcpa_signed = -(range_rate * rng_m) / rel_speed^2
#
# 접근 구간에서 tcpa_raw 와 일치함을 확인했습니다(최대차 1.3e-07).
#
# 상대운동이 없는 쌍(tcpa_valid=false, rel_speed<1m/s)은 rel_speed^2 로 나누는
# 순간 값이 폭주해 쓸 수 없습니다 — 복원값이 p1 -618분 / p99 +629분, 프레임 간
# 변동 중앙값이 32.7분입니다(접근 구간은 0.8분). 위험도를 내지 않습니다.
TCPA_SIGNED = f"""
    CASE WHEN NOT f.tcpa_valid THEN NULL
         WHEN f.tcpa_min > 0 THEN f.tcpa_raw
         ELSE -(f.range_rate * f.rng_nm * {NM_M})
              / (f.rel_speed * f.rel_speed) / 60.0 END"""

SQL = f"""
WITH g AS (SELECT SHIP_CODE, t, sog FROM read_parquet({{grid}})),
j AS (
    SELECT f.sid, f.t, f.ship_a, f.ship_b, f.tcpa_valid,
           sa.loa AS loa_a, sb.loa AS loa_b,
           -- 접근 A / 통과 B / 상대운동없음 C. 하류에서 0 을 유효값으로
           -- 오독하지 않도록 상태를 명시적으로 남깁니다.
           CASE WHEN NOT f.tcpa_valid THEN 'C'
                WHEN f.tcpa_min > 0 THEN 'A' ELSE 'B' END AS cpa_state,
           {TCPA_SIGNED} AS tcpa_signed,
           sv10_risk(sa.loa, ga.sog, f.dcpa_nm, {TCPA_SIGNED}, f.rng_nm) AS risk_a,
           sv10_risk(sb.loa, gb.sog, f.dcpa_nm, {TCPA_SIGNED}, f.rng_nm) AS risk_b
    FROM read_parquet('{{frames}}') f
    JOIN g ga ON ga.SHIP_CODE = f.ship_a AND ga.t = f.t
    JOIN g gb ON gb.SHIP_CODE = f.ship_b AND gb.t = f.t
    LEFT JOIN ships sa ON sa.ship_code = f.ship_a
    LEFT JOIN ships sb ON sb.ship_code = f.ship_b
)
SELECT sid, t, ship_a, ship_b, cpa_state,
       tcpa_signed::FLOAT AS tcpa_signed,
       loa_a::FLOAT AS loa_a, loa_b::FLOAT AS loa_b,
       risk_a::FLOAT AS risk_a, risk_b::FLOAT AS risk_b,
       -- 한쪽이라도 길이를 모르면 쌍의 최대 위험도를 특정할 수 없음
       CASE WHEN risk_a IS NULL OR risk_b IS NULL THEN NULL
            ELSE GREATEST(risk_a, risk_b) END::FLOAT AS risk_max,
       (risk_a IS NOT NULL AND risk_b IS NOT NULL) AS risk_valid,
       tcpa_valid
FROM j
"""


# ---- 명세서 대조 -----------------------------------------------------------

# 표 3-3/3-4 의 행 순서. (DCPA NM, TCPA 분)
_ROWS = [(d, t) for d in (0.25, 0.50, 0.75, 1.00) for t in (2.0, 4.0, 6.0, 8.0, 10.0)]
# 표 3-3 열: 12kt 고정, 길이 50/80/100/120/150m
_T33_COLS = [(50, 12), (80, 12), (100, 12), (120, 12), (150, 12)]
_T33 = [
    [0.67, 0.83, 0.88, 0.91, 0.94], [0.44, 0.61, 0.69, 0.76, 0.82],
    [0.31, 0.46, 0.55, 0.62, 0.70], [0.24, 0.37, 0.44, 0.51, 0.59],
    [0.19, 0.30, 0.37, 0.43, 0.51], [0.61, 0.78, 0.84, 0.88, 0.92],
    [0.42, 0.59, 0.67, 0.74, 0.81], [0.30, 0.45, 0.54, 0.61, 0.69],
    [0.23, 0.36, 0.44, 0.50, 0.59], [0.19, 0.30, 0.36, 0.42, 0.50],
    [0.53, 0.71, 0.78, 0.83, 0.88], [0.39, 0.56, 0.64, 0.71, 0.78],
    [0.29, 0.44, 0.52, 0.59, 0.67], [0.23, 0.35, 0.43, 0.49, 0.58],
    [0.19, 0.29, 0.36, 0.42, 0.50], [0.46, 0.64, 0.72, 0.78, 0.84],
    [0.36, 0.52, 0.61, 0.68, 0.76], [0.28, 0.42, 0.50, 0.57, 0.66],
    [0.22, 0.34, 0.42, 0.48, 0.57], [0.18, 0.29, 0.35, 0.41, 0.49],
]
# 표 3-4 열: 80m(10/12/14kt), 150m(12/14/16kt)
_T34_COLS = [(80, 10), (80, 12), (80, 14), (150, 12), (150, 14), (150, 16)]
_T34 = [
    [0.86, 0.83, 0.79, 0.94, 0.92, 0.90], [0.68, 0.61, 0.55, 0.82, 0.78, 0.74],
    [0.53, 0.46, 0.41, 0.70, 0.64, 0.59], [0.43, 0.37, 0.32, 0.59, 0.53, 0.48],
    [0.35, 0.30, 0.26, 0.51, 0.45, 0.40], [0.81, 0.78, 0.74, 0.92, 0.90, 0.88],
    [0.65, 0.59, 0.54, 0.81, 0.77, 0.73], [0.51, 0.45, 0.40, 0.69, 0.64, 0.59],
    [0.42, 0.36, 0.32, 0.59, 0.53, 0.48], [0.35, 0.30, 0.26, 0.50, 0.45, 0.40],
    [0.73, 0.71, 0.68, 0.88, 0.87, 0.85], [0.61, 0.56, 0.51, 0.78, 0.75, 0.71],
    [0.49, 0.44, 0.39, 0.67, 0.62, 0.58], [0.41, 0.35, 0.31, 0.58, 0.52, 0.48],
    [0.34, 0.29, 0.26, 0.50, 0.44, 0.40], [0.66, 0.64, 0.62, 0.84, 0.83, 0.82],
    [0.56, 0.52, 0.49, 0.76, 0.72, 0.69], [0.47, 0.42, 0.38, 0.66, 0.61, 0.57],
    [0.39, 0.34, 0.30, 0.57, 0.51, 0.47], [0.33, 0.29, 0.25, 0.49, 0.44, 0.40],
]


def verify(con, tol: float = 0.01) -> bool:
    """명세서 표 3-3/3-4 의 전 조합을 대조합니다.

    표에 D(선박간 거리)가 없는데, a3 항은 a2 의 1/1300 규모라 D=0 으로 두면
    표와 소수 둘째 자리까지 맞습니다. 표 자체가 반올림값이라 tol 은 0.01.
    """
    bad, n = [], 0
    for name, cols, tbl in (("표 3-3", _T33_COLS, _T33), ("표 3-4", _T34_COLS, _T34)):
        for (dcpa, tcpa), row in zip(_ROWS, tbl):
            for (loa, sog), want in zip(cols, row):
                got = con.execute(
                    f"SELECT sv10_risk({loa}, {sog}, {dcpa}, {tcpa}, 0)").fetchone()[0]
                n += 1
                if abs(got - want) > tol:
                    bad.append((name, loa, sog, dcpa, tcpa, want, got))

    print(f"\n  명세서 대조 {n}개 조합  일치 {n - len(bad)}  불일치 {len(bad)}")
    for b in bad[:10]:
        print(f"    {b[0]} L={b[1]}m {b[2]}kt DCPA {b[3]} TCPA {b[4]}: "
              f"명세 {b[5]:.2f} vs 계산 {b[6]:.4f}")
    return not bad


# ---- 세션 처리 -------------------------------------------------------------

def run_session(con, frames: Path, grid_dir: Path, out_dir: Path, a) -> dict | None:
    name = frames.parent.name
    grid = sorted(str(p) for p in (grid_dir / name).glob("*.parquet"))
    if not grid:
        print(f"[warn] {name}: grid 없음 — 건너뜁니다", file=sys.stderr)
        return None

    t0 = time.time()
    sql = SQL.format(frames=frames, grid=grid)
    if a.dry_run:
        con.execute(f"CREATE OR REPLACE TEMP VIEW _r AS {sql}")
        rel = "_r"
    else:
        dst = out_dir / name
        dst.mkdir(parents=True, exist_ok=True)
        out = dst / f"{name}_risk.parquet"
        con.execute(f"COPY ({sql}) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        rel = f"read_parquet('{out}')"

    s = con.sql(f"""
        SELECT COUNT(*) n,
               SUM(risk_valid::INT) ok,
               AVG(risk_max) avg_r, QUANTILE_CONT(risk_max, 0.99) p99,
               MAX(risk_max) mx,
               SUM((risk_max > 0.5)::INT) hi
        FROM {rel}""").fetchone()
    return {"세션": name, "행": s[0], "유효": s[1],
            "결측률%": round(100 * (1 - s[1] / s[0]), 1) if s[0] else 0.0,
            "평균": round(s[2], 4) if s[2] else None,
            "p99": round(s[3], 4) if s[3] else None,
            "최대": round(s[4], 4) if s[4] else None,
            "R>0.5": s[5], "초": round(time.time() - t0, 1)}


def write_exclusions(con, risk_dir: Path, out: Path) -> dict:
    """길이 결측으로 위험도를 낼 수 없는 조우세션 목록을 남깁니다.

    조우세션(sid)은 선박 쌍이 고정이라 `risk_valid` 가 sid 안에서 섞이지
    않습니다(혼재 0건 확인). 그래서 프레임 단위 제외와 sid 단위 제외가 같고,
    조우가 중간에 잘리는 일이 없습니다.

    주의 — sid 는 `선박A|선박B|순번` 형식이라 세션 이름이 들어 있지 않습니다.
    같은 선박쌍이 다른 세션에서 다시 만나면 sid 가 겹치며, 실제로 44,150개가
    여러 세션에 걸쳐 있습니다(세션+sid 조합 471,370 vs sid 고유 409,789).
    이 목록으로 거를 때는 **반드시 (session, sid) 두 컬럼으로** 조인하세요.
    sid 만 쓰면 다른 세션의 멀쩡한 조우까지 함께 지워집니다.
    """
    files = sorted(str(q) for q in risk_dir.glob("*/*_risk.parquet"))
    if not files:
        raise SystemExit("[error] risk 파일이 없습니다")

    out.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"""
        COPY (
            SELECT regexp_extract(filename, 'session_[0-9]+') AS session,
                   sid, ship_a, ship_b, COUNT(*)::BIGINT AS n_frames,
                   CASE WHEN MAX(loa_a IS NULL)::BOOL AND MAX(loa_b IS NULL)::BOOL
                             THEN 'both'
                        WHEN MAX(loa_a IS NULL)::BOOL THEN 'ship_a'
                        ELSE 'ship_b' END AS reason
            FROM read_parquet({files}, filename=true)
            WHERE NOT risk_valid
            GROUP BY 1, 2, 3, 4
        ) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)""")

    s = con.sql(f"""
        SELECT COUNT(*) sid, SUM(n_frames) fr FROM read_parquet('{out}')""").fetchone()
    # 분모도 (session, sid) 조합이어야 합니다. sid 고유 수로 나누면 sid 중복
    # 때문에 제외 비율이 실제보다 크게 나옵니다.
    t = con.sql(f"""
        SELECT COUNT(*), SUM(n) FROM (
            SELECT regexp_extract(filename, 'session_[0-9]+') s, sid, COUNT(*) n
            FROM read_parquet({files}, filename=true) GROUP BY 1, 2)""").fetchone()
    return {"제외_sid": s[0], "제외_프레임": s[1], "전체_sid": t[0], "전체_프레임": t[1]}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("sessions", nargs="*", help="예: session_9 (기본: 전체)")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--ships", default=None, help="기본: <data-dir>/static/ship_specs.parquet")
    p.add_argument("--sessions-dir", default=None, help="기본: <data-dir>/sessions")
    p.add_argument("--grid-dir", default=None, help="기본: <data-dir>/grid")
    p.add_argument("--out-dir", default=None, help="기본: <data-dir>/risk")
    p.add_argument("--excluded", default=None,
                   help="기본: <data-dir>/static/excluded_sids.parquet")
    p.add_argument("--verify", action="store_true", help="명세서 표 대조만 하고 종료")
    p.add_argument("--dry-run", action="store_true", help="저장 없이 통계만")
    a = p.parse_args()

    data_dir = Path(a.data_dir)
    ships = Path(a.ships) if a.ships else data_dir / "static" / "ship_specs.parquet"

    con = duckdb.connect()
    con.execute(MACRO)

    if a.verify:
        return 0 if verify(con) else 1

    if not ships.exists():
        print(f"[error] {ships} 없음 — 먼저 `python -m vts.ship_specs` 를 실행하세요",
              file=sys.stderr)
        return 1
    con.execute(f"CREATE OR REPLACE TEMP VIEW ships AS "
                f"SELECT ship_code, loa FROM read_parquet('{ships}')")

    ok = verify(con)
    if not ok:
        print("[error] 명세서 대조 실패 — 계산식을 확인하세요", file=sys.stderr)
        return 1

    sess_dir = Path(a.sessions_dir) if a.sessions_dir else data_dir / "sessions"
    grid_dir = Path(a.grid_dir) if a.grid_dir else data_dir / "grid"
    risk_dir = Path(a.out_dir) if a.out_dir else data_dir / "risk"
    targets = sorted(sess_dir.glob("*/*_frames.parquet"),
                     key=lambda q: int(q.parent.name.split("_")[1]))
    if a.sessions:
        want = set(a.sessions)
        targets = [q for q in targets if q.parent.name in want]
    if not targets:
        print("[error] 대상 frames 없음", file=sys.stderr)
        return 1

    rows = [r for q in targets
            if (r := run_session(con, q, grid_dir, risk_dir, a))]
    if not rows:
        return 1

    w = 96
    print(f"\n{'=' * w}\n  SV10 충돌위험도\n{'=' * w}")
    hdr = ["세션", "행", "유효", "결측률%", "평균", "p99", "최대", "R>0.5", "초"]
    print("  " + "".join(f"{h:>12}" for h in hdr))
    for r in rows:
        print("  " + "".join(
            f"{r[h]:>12,}" if isinstance(r[h], int) else f"{str(r[h]):>12}"
            for h in hdr))
    tot, okc = sum(r["행"] for r in rows), sum(r["유효"] for r in rows)
    # 제외 사유는 둘입니다 — 길이 미상(loa NULL)과 상대운동 없음(cpa_state='C').
    # 뭉뚱그리면 어느 쪽이 늘었는지 못 보므로 나눠서 냅니다.
    print(f"\n  합계 {tot:,}행   위험도 산출 {okc:,} ({100 * okc / tot:.1f}%)   "
          f"제외 {tot - okc:,} ({100 * (tot - okc) / tot:.1f}%)")
    files = [str(risk_dir / q.parent.name / f"{q.parent.name}_risk.parquet")
             for q in targets]
    files = [f for f in files if Path(f).exists()]
    if files:
        ex = con.execute(f"""
            SELECT SUM(CASE WHEN cpa_state = 'C' THEN 1 ELSE 0 END) c_state,
                   SUM(CASE WHEN cpa_state <> 'C' THEN 1 ELSE 0 END) no_loa
            FROM read_parquet({files}) WHERE NOT risk_valid
        """).fetchone()
        print(f"    길이 미상 {ex[1] or 0:,}   상대운동 없음(C) {ex[0] or 0:,}")

    if not a.dry_run and not a.sessions:
        ex = (Path(a.excluded) if a.excluded
              else data_dir / "static" / "excluded_sids.parquet")
        s = write_exclusions(con, risk_dir, ex)
        print(f"\n  제외 목록: {ex}")
        print(f"    조우세션 {s['제외_sid']:,} / {s['전체_sid']:,} "
              f"({100 * s['제외_sid'] / s['전체_sid']:.1f}%)   "
              f"프레임 {s['제외_프레임']:,} / {s['전체_프레임']:,} "
              f"({100 * s['제외_프레임'] / s['전체_프레임']:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
