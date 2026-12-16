"""실시간 제원 판정 확인 — '그 시점까지 받은 제원'으로 낸 판정 표가 어디서, 왜 고정 제원표 판정과 다른지 따집니다.

같은 원문·같은 창을 두 번 판정한 표를 받습니다.
    실시간  run_file --source raw            (판정기가 정제 행의 제원을 받아 씀) + 제원 바뀐 기록 specs_*.parquet
    고정    run_file --source raw --specs 표  (기간 끝 제원표를 처음부터 앎 — 비교 기준일 뿐)

판정기에서 제원이 닿는 곳은 판정 후보 조건(양쪽 길이·폭, 관제대상 포함)과 정적 피처(길이·폭)뿐입니다. 그래서
    1. 키(시각·배 a·배 b)는 같아야 함                         — 쌍 찾기·이력은 제원과 무관
    2. 제원과 무관한 열(DCPA·TCPA·거리·육지·접근 속도·상대 속력)은 모든 행에서 같아야 함
    3. 그 틱에 판정기가 알던 두 배의 제원이 고정 표와 같은 행은 판정 열(점수·등급·관제대상·이력 비율)까지 같아야 함
    4. 달라진 행은 모두 '그 틱에 두 배 중 하나 이상의 제원을 아직 모르거나 다르게 알던' 행이어야 함
1~3 이 맞으면 실시간 제원 경로가 값을 제대로 전달하고, 4 의 차이가 곧 '미래 제원을 미리 알던 만큼'입니다.
그 틱에 알던 제원 = 제원 바뀐 기록에서 그 배의, 틱 시각 이하 마지막 기록 (틱 t 는 수신 시각 ≤ t 인 행까지 보고 판정).

사용 (vts-realtime 루트에서):
    python -m vts_realtime.check_live_specs --live out/engine_raw/stream_session_16_3s_live.parquet \\
        --log out/engine_raw/specs_session_16_3s_live.parquet --fixed out/engine_raw/stream_session_16_3s_fixed.parquet \\
        --specs ../vts-test/data/static/ship_specs_aisonly.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from vts.label import is_target, load_specs

KEY = ["ep", "ship_a", "ship_b"]
FREE = ["dcpa_nm", "tcpa_min", "rng_nm", "land", "range_rate_kt", "rel_speed_kt"]   # 제원과 무관한 열
JUDGE = ["r0", "r1", "g0", "g1", "scope", "fill"]                                  # 제원이 닿는 열


def same(x: pd.Series, y: pd.Series) -> np.ndarray:
    x, y = x.to_numpy(), y.to_numpy()
    if x.dtype.kind == "f" or y.dtype.kind == "f":
        x, y = x.astype(float), y.astype(float)
        return (x == y) | (np.isnan(x) & np.isnan(y))
    return x == y


def known_at(rows: pd.DataFrame, log: pd.DataFrame, side: str) -> pd.DataFrame:
    """행마다 그 틱에 판정기가 알던 배(side)의 제원 — (loa, beam, target), 기록이 없으면 모름."""
    q = rows[["ep", side]].rename(columns={side: "code"}).reset_index().sort_values("ep")
    lg = log.sort_values("ep")
    m = pd.merge_asof(q, lg, on="ep", by="code", direction="backward").set_index("index").sort_index()
    m["target"] = m["target"].astype("boolean").fillna(False).astype(bool)
    return m[["loa", "beam", "target"]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", required=True, help="실시간 제원 판정 표")
    ap.add_argument("--log", required=True, help="실시간 제원 판정의 제원 바뀐 기록")
    ap.add_argument("--fixed", required=True, help="고정 제원표 판정 표 (같은 창)")
    ap.add_argument("--specs", required=True, help="고정 판정에 쓴 제원표")
    a = ap.parse_args()

    L = pd.read_parquet(a.live).sort_values(KEY, ignore_index=True)
    F = pd.read_parquet(a.fixed).sort_values(KEY, ignore_index=True)
    log = pd.read_parquet(a.log)
    log["loa"] = log["loa"].astype(float); log["beam"] = log["beam"].astype(float)
    print(f"실시간 {len(L):,}행 · 고정 {len(F):,}행 · 제원 바뀐 기록 {len(log):,}건 ({log.code.nunique():,}척)")
    bad = 0

    # 1. 키
    if len(L) != len(F) or not all((L[k].to_numpy() == F[k].to_numpy()).all() for k in KEY):
        kl = set(map(tuple, L[KEY].to_numpy())); kf = set(map(tuple, F[KEY].to_numpy()))
        print(f"  실패  1. 키 다름: 실시간에만 {len(kl - kf):,} · 고정에만 {len(kf - kl):,}")
        return 1
    print(f"  통과  1. 키 {len(L):,}행이 양쪽에 모두 있음")

    # 2. 제원과 무관한 열
    nd = {c: int((~same(L[c], F[c])).sum()) for c in FREE}
    bad += sum(nd.values())
    print(f"  {'통과' if not sum(nd.values()) else '실패'}  2. 제원과 무관한 열 다른 행: " + " · ".join(f"{c} {v:,}" for c, v in nd.items()))

    # 3·4. 그 틱에 알던 제원
    sp = pd.read_parquet(a.specs, columns=["ship_code", "loa", "beam"])
    lab = load_specs(Path(a.specs))
    fix = pd.DataFrame({"loa": sp.loa.astype(float).to_numpy(), "beam": sp.beam.astype(float).to_numpy(),
                        "target": [is_target(c, lab) for c in sp.ship_code]}, index=sp.ship_code.astype(str))
    match = np.ones(len(L), bool)
    unk = np.zeros(len(L), bool); vdiff = np.zeros(len(L), bool); tdiff = np.zeros(len(L), bool)
    for side in ("ship_a", "ship_b"):
        k = known_at(L, log, side)
        f = fix.reindex(L[side].astype(str).to_numpy())
        f["target"] = f["target"].astype("boolean").fillna(False).astype(bool)
        dims = same(k.loa, f.loa) & same(k.beam, f.beam)
        tg = k.target.to_numpy() == f.target.to_numpy()
        match &= dims & tg
        unk |= k.loa.isna().to_numpy() & f.loa.notna().to_numpy()                     # 아직 모름
        vdiff |= k.loa.notna().to_numpy() & ~dims                                      # 알지만 기간 끝 값과 다름
        tdiff |= ~tg
    diff_judge = np.zeros(len(L), bool)
    for c in JUDGE:
        diff_judge |= ~same(L[c], F[c])
    # 점수는 모델을 반정밀도(AMP)로 틱마다 한 묶음으로 계산하므로, 그 틱에 판정하는 쌍 수(묶음 크기)가 다르면
    # 같은 입력이라도 마지막 자리가 달라질 수 있음 — 반정밀도 간격 2칸 안이면서 등급·관제대상·이력 비율이 같으면 수치 오차로 셈
    exact = np.ones(len(L), bool)
    for c in ("g0", "g1", "scope", "fill"):
        exact &= same(L[c], F[c])
    near = np.ones(len(L), bool); dmax = 0.0
    for c in ("r0", "r1"):
        x, y = L[c].to_numpy(float), F[c].to_numpy(float)
        tol = 2 * np.spacing(np.maximum(np.abs(x), np.abs(y)).astype(np.float16)).astype(float)
        ok = same(L[c], F[c]) | (np.abs(x - y) <= tol)
        near &= ok
        dd = np.abs(x - y)[match & ~same(L[c], F[c])]
        dmax = max(dmax, float(np.nanmax(dd)) if dd.size else 0.0)
    num = diff_judge & match & exact & near
    n3 = int((diff_judge & match & ~(exact & near)).sum()); bad += n3
    print(f"  {'통과' if n3 == 0 else '실패'}  3. 그 틱에 알던 제원이 고정 표와 같은 행 {int(match.sum()):,} 중 판정이 다른 행 {n3:,}"
          + (f"  (점수만 반정밀도 끝자리에서 다른 행 {int(num.sum()):,}, 최대 차이 {dmax:.1e}, 등급은 모두 같음)" if num.any() else ""))
    n4 = int((diff_judge & ~match).sum())
    print(f"  참고  4. 그 틱에 두 배 중 하나라도 제원을 아직 모르거나 다르게 알던 행 {int((~match).sum()):,} 중 판정 열이 다른 행 {n4:,}")
    mm = ~match
    print(f"           그 행들의 이유: 한 척 이상 길이를 아직 모름 {int((mm & unk).sum()):,} · "
          f"길이·폭은 알지만 기간 끝 값과 다름 {int((mm & ~unk & vdiff).sum()):,} · "
          f"길이·폭은 같고 관제대상 여부만 다름 {int((mm & ~unk & ~vdiff & tdiff).sum()):,}")

    # 차이의 내용
    jl, jf = L.g0.to_numpy() >= 0, F.g0.to_numpy() >= 0
    gl = np.maximum(L.g0.to_numpy(), L.g1.to_numpy()); gf = np.maximum(F.g0.to_numpy(), F.g1.to_numpy())
    print("\n판정 결과 비교 (6nm 안 쌍·틱)")
    tab = pd.DataFrame({
        "실시간 제원": [int(jl.sum()), int((gl >= 1).sum()), int((gl >= 2).sum()), int((gl >= 3).sum())],
        "고정 제원표": [int(jf.sum()), int((gf >= 1).sum()), int((gf >= 2).sum()), int((gf >= 3).sum())]},
        index=["모델로 판정", "Warning 이상", "Alarm 이상", "Emergency"])
    tab["차이"] = tab["실시간 제원"] - tab["고정 제원표"]
    print(tab.to_string())
    d = diff_judge & ~match
    print(f"\n판정 열이 다른 {n4:,}행의 내용")
    print(f"  고정 표로는 판정, 실시간은 판정 못 함 (그때 아직 제원을 모름)  {int((d & jf & ~jl).sum()):,}")
    print(f"  실시간만 판정                                                    {int((d & jl & ~jf).sum()):,}")
    print(f"  둘 다 판정했지만 점수·등급이 다름 (그때 알던 길이·폭이 다름)      {int((d & jl & jf).sum()):,}")
    print(f"  둘 다 판정 안 함 (관제대상 여부·이력 비율 열만 다름)              {int((d & ~jl & ~jf).sum()):,}")
    print(f"  그중 등급이 달라 경보가 바뀐 행 (Warning 이상 여부)               {int((d & ((gl >= 1) != (gf >= 1))).sum()):,}")
    print("\n결과: " + ("통과 — 차이는 모두 그 틱에 아직 받지 못한(또는 다르게 알던) 제원 때문" if bad == 0 else "실패 — 위 실패 항목부터 확인"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
