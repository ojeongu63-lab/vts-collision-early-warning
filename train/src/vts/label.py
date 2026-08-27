"""VTS 라벨 생성 — 조우 프레임 -> 실제 근접 사건 라벨.

사건 = 두 선박이 CLOSE_X(0.5nm) 안에 연속으로 머문 구간에서 최소 거리가 CLOSE_D(0.3nm)
이하인 것. T* = 최소 거리 시각, τ' = T* 까지 남은 시간. 등급은 τ' 하나로 정합니다 —
IALA G1110 2.3 이 세 등급을 같은 위험에 대한 회피 여유의 차이로 두기 때문입니다.

    Warning    5 < τ' ≤ WARN_MAX(15분)       "sufficient manoeuvring space to avoid"
    Alarm      0 < τ' ≤ ALARM_MIN(5분),      "minimum time and manoeuvring space"
               그리고 T* 뒤 CLOSE_X 안에 머무는 동안(≤ HOLD_MAX 5분)
    Emergency  τ' ≤ E_MIN(2분) 또는 거리 ≤ CLOSE_D   "not able to avoid"
    평시       그 밖. T* 뒤 유지가 끝나면 τ' 없음

등속 투영(DCPA/TCPA)은 라벨에 쓰지 않고 입력 피처와 CV 베이스라인(cv_tau/cv_ytau)으로만
남깁니다. 근거(학습 4세션 실측): 투영 "진입"(DCPA≤0.3 & TCPA≤15)의 41~51% 가 실제로는
0.5nm 안에 못 들어오고(진입 순간 거리 중앙 1.7nm·TCPA 11분), 통과 거리 5분위는 두 척 길이
합 250m 까지 0.16~0.28nm 로 크기와 무관합니다 → 거리 임계는 하나(0.3).

범위 = 관제대상선박(선박교통관제법 제13조) 한 척 이상 포함 쌍. 그 밖의 쌍과 제외 규칙
(R1 중복 트랙 · R2 동행 · R3 공식 해안선 교차 · R4 이미 붙어서 시작 · R5c 접현)에 걸린
구간은 마스크 y=-1 (mask_reason) — 평시가 아니라 표본에서 빠집니다. R5 예선류 일반은
유지합니다(데이터상 대부분 이동 중 근접).

라벨은 저장 열(tau_min · rng_nm · event_id · t_star · mask_reason)만으로 재계산됩니다.
verify.py [E2] 가 그 규칙을 독립 구현해 대조합니다.

출력
    <out-dir>/spec.json                     정의 기록 (dataset/verify/검토 서버가 읽음)
    <out-dir>/<name>/<name>_labels.parquet  원본 프레임 열 + scope, event_id, t_star, tau_min,
                                            y_tau, mask_reason, cv_tau, cv_ytau, hist_sec, future_sec

사용법
    python -m vts.label                                   # data/sessions -> data/labels_actual
    python -m vts.label session_2 session_6 session_9 session_12
    python -m vts.label --no-scope --no-coast             # 범위·육지 규칙을 끄고 민감도 확인
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from vts.geo import Coast, enu
from vts.units import KT_MS

ROOT = Path(__file__).resolve().parents[2]
GRADE_NAMES = ["평시", "Warning", "Alarm", "Emergency"]

# --- 사건 · 등급 ---------------------------------------------------------------
CLOSE_D = 0.3      # nm.  실제 근접 기준 (모든 급에서 통과거리 상위 5~8%)
CLOSE_X = 0.5      # nm.  근접 구간 경계 · 통과 뒤 유지 거리
WARN_MAX = 15.0    # 분.  Warning 상한. 페어링 8nm/25kt 의 물리적 상한 19분 안
ALARM_MIN = 5.0    # 분.  Alarm/Warning 경계 (관제 개입 소요: 인지+VHF+항해사 판단)
E_MIN = 2.0        # 분.  E = 최근접까지 τ' ≤ 2분 또는 거리 ≤ CLOSE_D (정상 조우의 0.3nm 안 체류 중앙값 2.0분)
HOLD_MAX = 5.0     # 분.  통과 뒤 A 유지 상한 (거리 ≤ CLOSE_X 인 동안)
RUN_GAP = 180      # 초.  근접 구간을 끊는 결측 공백 (조우세션 공백 기준과 동일)
# --- 범위: 관제대상선박 근사 (제원 671척 보정, 오분류 3.9%) ---------------------
TGT_GT = 300
TGT_LOA = 48       # m.  총톤수 미상일 때
TGT_TYPES = ("여객", "예선", "도선", "급수", "통선", "유조", "유류", "화학", "가스", "석유")
# --- 제외 규칙 (사건 단위, 프레임은 마스크 y=-1) ---------------------------------
DUP_D = 0.03       # nm.  R1 중복 트랙: 최근접 < 0.03 & 같은 침로 & 상대속도<2kt 가 구간의 80%+
COMP_FRAC = 0.8    #      R2 동행: 구간의 80%+ 상대속도 < 2kt
START_SEC = 60     # 초.  R4 이미 붙어서 시작: 세션 첫 프레임 ≤ CLOSE_X & 근접이 60초 안에 시작
ALONG_D, ALONG_MIN = 0.05, 1.0   # R5c 접현: 93m 안 & 상대속도<2kt 가 1분 이상
MASK_REASONS = ["", "scope", "dup", "comp", "land", "start", "along"]


def load_specs(path: Path) -> dict:
    """ship_code -> (gt, loa, ship_type). 관제대상 판정용."""
    sp = pd.read_parquet(path, columns=["ship_code", "gt", "loa", "ship_type"])
    out = {}
    for c, g, l, t in zip(sp["ship_code"], sp["gt"], sp["loa"], sp["ship_type"]):
        out[str(c)] = (None if pd.isna(g) else float(g), None if pd.isna(l) else float(l), "" if pd.isna(t) else str(t))
    return out


def is_target(code: str, specs: dict) -> bool:
    gt, loa, ty = specs.get(code, (None, None, ""))
    return (gt is not None and gt >= TGT_GT) or (gt is None and loa is not None and loa >= TGT_LOA) or any(k in ty for k in TGT_TYPES)


def run_session(con, src: Path, out_dir: Path, a, specs: dict, coast, grid_dir: Path) -> dict | None:
    """세션 하나를 numpy 로 처리하고 DuckDB 로 원본 프레임 열과 합쳐 씁니다."""
    fp = src / f"{src.name}_frames.parquet"
    if not fp.exists():
        return None
    name = src.name
    t0 = time.time()
    warn_sec, alarm_sec = a.warn_max * 60, ALARM_MIN * 60
    # 숫자만 numpy 로 (sid 는 정수 색인). 정렬은 (sid, ep).
    d = con.execute(f"""
        SELECT dense_rank() OVER (ORDER BY sid) - 1 AS sidx, epoch(t)::BIGINT AS ep, rng_nm, dcpa_nm, tcpa_min, tcpa_valid,
               rel_speed, hdg_rel_ab
        FROM read_parquet('{fp}') ORDER BY sid, ep""").df()
    sids = con.execute(f"SELECT sid, any_value(ship_a) a, any_value(ship_b) b FROM read_parquet('{fp}') GROUP BY sid ORDER BY sid").df()
    n = len(d)
    sidx = d.sidx.to_numpy(np.int64); ep = d.ep.to_numpy(np.int64)
    rng = d.rng_nm.to_numpy(np.float64); rs = d.rel_speed.to_numpy(np.float64) / KT_MS; hd = np.abs(d.hdg_rel_ab.to_numpy(np.float64))
    dcpa = d.dcpa_nm.to_numpy(np.float64); tcpa = d.tcpa_min.to_numpy(np.float64); tvalid = d.tcpa_valid.to_numpy(bool)
    newsid = np.r_[True, sidx[1:] != sidx[:-1]]
    starts = np.flatnonzero(newsid); ends = np.r_[starts[1:], n]
    sid_t0 = ep[starts]; sid_t1 = ep[ends - 1]
    hist = ep - sid_t0[sidx]; fut = sid_t1[sidx] - ep
    rng_first = rng[starts]
    # 범위: 관제대상 한 척 이상 (sid 단위)
    scope_sid = np.array([is_target(x, specs) or is_target(y, specs) for x, y in zip(sids.a, sids.b)], bool) if not a.no_scope else np.ones(len(sids), bool)
    # 근접 구간: rng ≤ CLOSE_X 연속 행. 다른 sid 이거나 사이에 RUN_GAP 넘는 틈이 있으면 새 구간.
    near = rng <= a.close_x
    prev_near = np.r_[False, near[:-1]]; prev_ep = np.r_[ep[0], ep[:-1]]
    run_start = near & (newsid | ~prev_near | ((ep - prev_ep) > RUN_GAP))
    run_id = np.cumsum(run_start) - 1
    nrun = int(run_start.sum())
    idx_near = np.flatnonzero(near)
    rid = run_id[idx_near]
    # 구간 통계 (reduceat — 구간은 연속 블록)
    blk = np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]])
    r_rmin = np.minimum.reduceat(rng[idx_near], blk) if nrun else np.array([])
    cnt = np.diff(np.r_[blk, len(idx_near)])
    lt2 = (rs[idx_near] < 2).astype(float); same = ((hd[idx_near] < 15) | (hd[idx_near] > 345)).astype(float)
    along = ((rng[idx_near] < ALONG_D) & (rs[idx_near] < 2)).astype(float)
    r_lt2 = np.add.reduceat(lt2, blk) / cnt; r_same = np.add.reduceat(same, blk) / cnt
    r_along_min = np.add.reduceat(along, blk) * 10 / 60.0
    r_sidx = sidx[idx_near][blk]; r_hist0 = hist[idx_near][blk]
    # T* = 구간 안 최소거리 행 (첫 최소)
    r_imin = np.empty(nrun, np.int64)
    for k in range(nrun):
        lo = blk[k]; hi = blk[k + 1] if k + 1 < nrun else len(idx_near)
        seg = idx_near[lo:hi]
        r_imin[k] = seg[np.argmin(rng[seg])]
    is_event = r_rmin <= a.close_d
    # 제외 규칙
    dup = is_event & (r_rmin < DUP_D) & (r_same >= COMP_FRAC) & (r_lt2 >= COMP_FRAC)
    comp = is_event & (r_lt2 >= COMP_FRAC) & ~dup
    start = is_event & (r_hist0 < START_SEC) & (rng_first[r_sidx] <= a.close_x)
    alng = is_event & (r_along_min >= ALONG_MIN)
    land = np.zeros(nrun, bool)
    ev_idx = np.flatnonzero(is_event)
    if len(ev_idx) and coast is not None:
        q = pd.DataFrame({"a": sids.a.to_numpy()[r_sidx[ev_idx]], "b": sids.b.to_numpy()[r_sidx[ev_idx]],
                          "t": pd.to_datetime(ep[r_imin[ev_idx]], unit="s"), "k": ev_idx})
        con.register("_q", q)
        pos = con.execute(f"""SELECT q.k, ga.lat la_a, ga.lon lo_a, gb.lat la_b, gb.lon lo_b FROM _q q
            LEFT JOIN read_parquet('{grid_dir}/{name}/*.parquet') ga ON ga.SHIP_CODE = q.a AND ga.t = q.t
            LEFT JOIN read_parquet('{grid_dir}/{name}/*.parquet') gb ON gb.SHIP_CODE = q.b AND gb.t = q.t""").df()
        con.unregister("_q")
        for r in pos.itertuples():
            if pd.notna(r.la_a) and pd.notna(r.la_b) and coast.cross_latlon(r.la_a, r.lo_a, r.la_b, r.lo_b):
                land[r.k] = True
    scope_run = scope_sid[r_sidx]
    reason_run = np.zeros(nrun, np.int8)      # MASK_REASONS 색인
    reason_run[is_event & ~scope_run] = 1
    for code, m in ((2, dup), (3, comp), (4, land), (5, start), (6, alng)):
        reason_run[(reason_run == 0) & m & scope_run] = code
    valid = is_event & scope_run & (reason_run == 0)
    # ---- 프레임 라벨 ----
    y = np.zeros(n, np.int8); tau = np.full(n, np.nan); reason = np.zeros(n, np.int8); event_id = np.full(n, -1, np.int64); tstar_f = np.full(n, -1, np.int64)
    has = np.zeros(n, bool); nt = np.full(n, np.nan); tau_sec = np.full(n, np.nan)
    # τ': 같은 sid 안 다음 유효 사건의 T* 까지
    vr = np.flatnonzero(valid)
    if len(vr):
        evdf = pd.DataFrame({"sidx": r_sidx[vr], "tstar": ep[r_imin[vr]], "run": vr}).sort_values("tstar")
        fr = pd.DataFrame({"sidx": sidx, "ep": ep, "i": np.arange(n)}).sort_values("ep")
        m = pd.merge_asof(fr, evdf, left_on="ep", right_on="tstar", by="sidx", direction="forward")
        m = m.sort_values("i")
        nt = m.tstar.to_numpy(np.float64)
        has = ~np.isnan(nt)
        tau_sec = np.where(has, nt - ep, np.nan)
        tau = tau_sec / 60.0
        y[has & (tau_sec > alarm_sec) & (tau_sec <= warn_sec)] = 1
        y[has & (tau_sec > 0) & (tau_sec <= alarm_sec)] = 2
        y[has & (tau_sec >= 0) & (tau_sec <= E_MIN * 60)] = 3
        # 사건 구간 안, T* 뒤 = 사건 진행 중(τ'=0): CLOSE_X 안 A 유지(상한 HOLD_MAX), 거리 ≤ CLOSE_D 면 E,
        # 유지가 끝나면 평시(τ' 없음). 같은 구간(≤ CLOSE_X)에 머무는 동안은 다음 사건을 미리 보지 않습니다 —
        # 라벨이 저장 열(tau_min·rng_nm·event_id·t_star·mask_reason)만으로 재계산되어야 verify 가 독립 검증할 수 있습니다.
        in_valid = near & valid[np.clip(run_id, 0, max(nrun - 1, 0))] if nrun else np.zeros(n, bool)
        ts_run = np.full(nrun, -1, np.int64); ts_run[vr] = ep[r_imin[vr]]
        ts_f = np.where(in_valid, ts_run[np.clip(run_id, 0, max(nrun - 1, 0))], -1)
        post = in_valid & (ep > ts_f)
        y[post] = 0
        y[post & ((ep - ts_f) <= HOLD_MAX * 60)] = 2
        y[in_valid & (rng <= a.close_d)] = 3
        event_id[in_valid] = run_id[in_valid]; tstar_f[in_valid] = ts_f[in_valid]
        tau[post] = np.where(y[post] > 0, 0.0, np.nan)
    # 마스크: 범위 밖 sid 전부, 제외 사건 구간 프레임
    reason[~scope_sid[sidx]] = 1
    excl = near & (reason_run[np.clip(run_id, 0, max(nrun - 1, 0))] >= 2) if nrun else np.zeros(n, bool)
    sel = excl & (reason == 0)
    if sel.any():
        reason[sel] = reason_run[run_id[sel]]
    # R3 프레임 단위: 라벨이 붙는 프레임·사건 구간 프레임에서 두 척 연결선이 공식 해안선과 교차하면 마스크(land).
    # 예고 프레임이라도 사이에 방파제가 있으면 그 순간의 DCPA/TCPA 는 물리적으로 무의미하고 관제사에게도 경보가 아니므로.
    if coast is not None:
        in_ev_run = near & is_event[np.clip(run_id, 0, max(nrun - 1, 0))] if nrun else np.zeros(n, bool)
        chk = np.flatnonzero(((y > 0) | in_ev_run) & (reason == 0))
        if len(chk):
            qf = pd.DataFrame({"a": sids.a.to_numpy()[sidx[chk]], "b": sids.b.to_numpy()[sidx[chk]], "t": pd.to_datetime(ep[chk], unit="s"), "k": chk})
            con.register("_qf", qf)
            posf = con.execute(f"""SELECT q.k, ga.lat la_a, ga.lon lo_a, gb.lat la_b, gb.lon lo_b FROM _qf q
                LEFT JOIN read_parquet('{grid_dir}/{name}/*.parquet') ga ON ga.SHIP_CODE = q.a AND ga.t = q.t
                LEFT JOIN read_parquet('{grid_dir}/{name}/*.parquet') gb ON gb.SHIP_CODE = q.b AND gb.t = q.t""").df()
            con.unregister("_qf")
            la_a, lo_a, la_b, lo_b = posf.la_a.to_numpy(), posf.lo_a.to_numpy(), posf.la_b.to_numpy(), posf.lo_b.to_numpy()
            kk = posf.k.to_numpy()
            ax_, ay_ = enu(np.nan_to_num(la_a), np.nan_to_num(lo_a)); bx_, by_ = enu(np.nan_to_num(la_b), np.nan_to_num(lo_b))
            okp = ~(np.isnan(la_a) | np.isnan(la_b))
            hit = np.array([bool(okp[i]) and coast.cross(ax_[i], ay_[i], bx_[i], by_[i]) for i in range(len(kk))])
            reason[kk[hit]] = 4
    y[reason > 0] = -1; tau[reason > 0] = np.nan
    # CV 베이스라인: 등속 투영으로 warn_max 안에 거리 ≤ CLOSE_D 도달 → 그 TCPA 가 cv_tau
    cv_ok = tvalid & (tcpa > 0) & (tcpa <= a.warn_max) & (dcpa <= a.close_d)
    cv_tau = np.where(cv_ok, tcpa, np.nan)
    cvy = np.zeros(n, np.int8)
    cvy[cv_ok] = 1; cvy[cv_ok & (tcpa <= ALARM_MIN)] = 2; cvy[cv_ok & (tcpa <= E_MIN)] = 3; cvy[rng <= a.close_d] = 3
    cvy[reason > 0] = -1
    # ---- 합쳐 쓰기 (DuckDB): 원본 프레임 열 + 라벨 열 ----
    res = pd.DataFrame({"sidx": sidx, "ep": ep, "hist_sec": hist.astype(np.int32), "future_sec": fut.astype(np.int32),
                        "scope": scope_sid[sidx], "event_id": event_id, "t_star": tstar_f, "tau_min": tau.astype(np.float32), "y_tau": y,
                        "mask_reason": np.array(MASK_REASONS)[reason], "cv_tau": cv_tau.astype(np.float32), "cv_ytau": cvy})
    con.register("_res", res); con.register("_sids", sids[["sid"]].reset_index().rename(columns={"index": "sidx"}))
    sql = f"""
    WITH f AS (SELECT f.*, epoch(f.t)::BIGINT AS ep FROM read_parquet('{fp}') f)
    SELECT f.* EXCLUDE (ep), r.hist_sec, r.future_sec, r.scope, r.event_id, CASE WHEN r.t_star < 0 THEN NULL ELSE r.t_star END AS t_star,
           r.tau_min, r.y_tau, r.mask_reason, r.cv_tau, r.cv_ytau
    FROM f JOIN _sids s ON s.sid = f.sid JOIN _res r ON r.sidx = s.sidx AND r.ep = f.ep"""
    if a.dry_run:
        con.execute(f"CREATE OR REPLACE TEMP VIEW _l AS {sql}")
        rel = "_l"
    else:
        dst = out_dir / name
        dst.mkdir(parents=True, exist_ok=True)
        out = dst / f"{name}_labels.parquet"
        con.execute(f"COPY ({sql}) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        rel = f"read_parquet('{out}')"
    con.unregister("_res"); con.unregister("_sids")
    chk = con.sql(f"SELECT count(*) FROM {rel}").fetchone()[0]
    assert chk == n, f"{name}: 출력 {chk} != 입력 {n}"
    sec = round(time.time() - t0, 1)
    # ---- 리포트 ----
    n_ev = int(is_event.sum()); n_in = int((is_event & scope_run).sum())
    rc = {MASK_REASONS[k]: int(((reason_run == k) & is_event & scope_run).sum()) for k in range(2, 7)}
    n_valid = int(valid.sum())
    print(f"\n{'=' * 74}\n  {name}   ({sec}s)\n{'=' * 74}")
    print(f"  프레임 {n:,}  조우세션 {len(sids):,} (관제대상 포함 {int(scope_sid.sum()):,})")
    print(f"  실제 근접 사건 {n_ev:,} → 관제대상 포함 {n_in:,} → 제외 " + " ".join(f"{k} {v}" for k, v in rc.items()) + f" → 유효 {n_valid:,}")
    tot_lab = int((y >= 0).sum())
    print("  등급(마스크 제외)  " + "  ".join(f"{GRADE_NAMES[gi]} {100 * (y == gi).sum() / max(tot_lab, 1):.2f}%" for gi in range(4))
          + f"   마스크 {100 * (y < 0).sum() / n:.1f}% (" + ", ".join(f"{MASK_REASONS[k]} {(reason == k).sum():,}" for k in range(1, 7) if (reason == k).any()) + ")")
    if n_valid:
        # 사건별 예고 시간 = 그 사건을 다음 사건으로 보는(next T* 가 같은) 첫 경보 프레임부터 T* 까지
        pre_mask = (y > 0) & has & (tau_sec > 0)
        first_pre = pd.DataFrame({"ts": nt[pre_mask].astype(np.int64), "ep": ep[pre_mask]}).groupby("ts").ep.min()
        lead = np.array([(ep[r_imin[k]] - first_pre.get(ep[r_imin[k]], ep[r_imin[k]])) / 60.0 for k in vr])
        print(f"  사건 예고 시간  중앙 {np.median(lead):.1f}분  ≥5분 {100 * (lead >= 5).mean():.0f}%  ≥10분 {100 * (lead >= 10).mean():.0f}%  예고 0 {100 * (lead == 0).mean():.0f}%")
        pre = (y > 0) & (tau > 0)
        print(f"  예고 프레임 {int(pre.sum()):,} 중 CV 도 예고 {100 * (cvy[pre] > 0).mean():.1f}%")
    return {"session": name, "n": n, "sec": sec}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("sessions", nargs="*")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--in-dir", default=None, help="기본: <data-dir>/sessions")
    p.add_argument("--out-dir", default=None, help="기본: <data-dir>/labels_actual")
    p.add_argument("--close-d", type=float, default=CLOSE_D, help="실제 근접 기준 거리(nm)")
    p.add_argument("--close-x", type=float, default=CLOSE_X, help="근접 구간 경계·통과 뒤 유지 거리(nm)")
    p.add_argument("--warn-max", type=float, default=WARN_MAX, help="Warning 상한(분)")
    p.add_argument("--no-scope", action="store_true", help="관제대상 범위 적용 안 함")
    p.add_argument("--specs", default=str(ROOT / "data/static/ship_specs.parquet"), help="제원(관제대상 판정)")
    p.add_argument("--grid-dir", default=None, help="격자 디렉터리(육지 판정 위치). 기본: <data-dir>/grid")
    p.add_argument("--no-coast", action="store_true", help="육지 가로지름 제외 규칙 끔")
    p.add_argument("--memory", default="8GB")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    data_dir = Path(a.data_dir)
    in_dir = Path(a.in_dir) if a.in_dir else data_dir / "sessions"
    out_dir = Path(a.out_dir) if a.out_dir else data_dir / "labels_actual"
    grid_dir = Path(a.grid_dir) if a.grid_dir else data_dir / "grid"
    if not in_dir.exists():
        print(f"[error] {in_dir} 없음. sessionize 먼저 실행하세요.", file=sys.stderr)
        return 1
    if not Path(a.specs).exists():
        print(f"[error] {a.specs} 없음. ship_specs 먼저 실행하세요 (관제대상 판정에 필요).", file=sys.stderr)
        return 1

    targets = ([in_dir / s for s in a.sessions] if a.sessions
               else sorted(d for d in in_dir.iterdir() if d.is_dir()))

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{a.memory}'")
    con.execute("SET preserve_insertion_order=false")

    specs = load_specs(Path(a.specs))
    coast = None if a.no_coast else Coast()
    if not a.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "spec.json").write_text(json.dumps({
            "label_mode": "actual",
            "event": {"close_d_nm": a.close_d, "close_x_nm": a.close_x, "run_gap_sec": RUN_GAP},
            "grades": {"warn_max_min": a.warn_max, "alarm_min": ALARM_MIN, "emergency_min": E_MIN, "hold_max_min": HOLD_MAX},
            "scope": None if a.no_scope else {"gt_min": TGT_GT, "loa_min_if_gt_unknown": TGT_LOA, "types": list(TGT_TYPES)},
            "exclusions": {"dup": {"rmin_nm": DUP_D, "frac": COMP_FRAC}, "comp": {"frac_relspd_lt2kt": COMP_FRAC},
                           "land": None if a.no_coast else "official coastline (bridges excluded), per frame + at T*",
                           "start": {"sec": START_SEC, "first_rng_nm": a.close_x}, "along": {"d_nm": ALONG_D, "min": ALONG_MIN}},
            "mask_value": -1, "mask_reasons": MASK_REASONS,
            "cv_baseline": f"등속 외삽으로 {a.warn_max}분 안에 거리 <= {a.close_d}nm 도달하면 cv_tau = TCPA",
            "columns": ["scope", "event_id", "t_star", "tau_min", "y_tau", "mask_reason", "cv_tau", "cv_ytau", "hist_sec", "future_sec"],
        }, ensure_ascii=False, indent=2))
    print(f"실제 근접 사건  거리 ≤{a.close_d}nm (구간 ≤{a.close_x}nm)   W τ'≤{a.warn_max:.0f}분 · A τ'≤{ALARM_MIN:.0f}분 · "
          f"E τ'≤{E_MIN:.0f}분 또는 거리 ≤{a.close_d}   통과 뒤 A ≤{HOLD_MAX:.0f}분   "
          f"범위 {'없음' if a.no_scope else '관제대상 포함 쌍'}   제외: dup·comp·{'land·' if coast else ''}start·along (마스크 y=-1)")

    tot = 0
    for t in targets:
        if not t.exists():
            print(f"[skip] {t} 없음", file=sys.stderr)
            continue
        try:
            r = run_session(con, t, out_dir, a, specs, coast, grid_dir)
            if r:
                tot += r["n"]
        except Exception as e:  # noqa: BLE001
            print(f"[error] {t.name}: {e}", file=sys.stderr)

    if tot:
        print(f"\n{'=' * 74}\n  합계 {tot:,}행\n{'=' * 74}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
