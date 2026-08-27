"""VTS 학습셋 변환 검증.

labels(조우 프레임, label.py) -> dataset(시퀀스 샘플) 변환이
정확한지 실제 값으로 대조합니다. 샘플 수만 맞는 것으로는 부족하고, 시퀀스가
올바른 시간 구간을 담고 있는지, 라벨이 원본 열 그대로인지, 라벨이 저장 열만으로
다시 계산되는지까지 확인해야 합니다.

검사 항목
    A. 배열 정합성      길이/차원/NaN, 등급 범위(마스크 표본 없음), τ 와 등급의 짝
    B. 방향 전개        dir 0/1 균형, 자선-타선 뒤바뀜
    C. 시퀀스 시간축    마지막 스텝이 기준시각인가, 과거 k분인가(완충지대 포함)
    D. 값 대조          X 의 값이 labels 원본과 일치하는가
    E. 라벨 대조        YTAU/TAU 가 labels 원본 y_tau/cv_ytau/tau_min/cv_tau 와 같은가
    E2. 라벨 독립 재계산  저장 열(tau_min·rng_nm·event_id·t_star·mask_reason)에 등급
                        규칙을 다시 적용해 y_tau 와 같은가 — 표본 sid 의 전 프레임
    F. 누설 검사        시퀀스·정적 피처에 라벨/미래 열이 없는가
    G. 필터 조건        마스크 표본 없음, 평시는 미래 warn_max 확보, min_fill

사용법
    python -m vts.verify
    python -m vts.verify session_2 --samples 300
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GRID = 10
OK, NG = "  [OK]", "  [NG]"
LABEL_LIKE = ("y_tau", "tau_min", "cv_tau", "cv_ytau", "future_sec", "hist_sec",
              "mask_reason", "event_id", "t_star", "scope")


def chk(cond: bool, msg: str, detail: str = "") -> bool:
    print(f"{OK if cond else NG} {msg}" + (f"   {detail}" if detail else ""))
    return cond


def regrade(L: pd.DataFrame, ev: dict, gr: dict) -> tuple[np.ndarray, np.ndarray]:
    """저장 열만으로 등급을 다시 매깁니다(label.py 의 규칙을 독립 구현).

    사건 구간 밖 또는 T* 이전: τ' ≤ warn_max → W, ≤ alarm → A, ≤ emergency → E.
    사건 구간 안(event_id ≥ 0) 거리 ≤ close_d → E.
    T* 뒤(사건 진행 중): (t − T*) ≤ hold → A, 거리 ≤ close_d → E, 그 뒤 평시.
    마스크(mask_reason ≠ '') → -1.

    두 번째 반환값은 τ' 일관성: 마스크·평시는 NaN(평시는 > warn_max 도 허용),
    진행 중 경보는 0, 그 밖의 경보는 값이 있어야 합니다.
    """
    tau = L["tau_min"].to_numpy(dtype=np.float64)
    rng = L["rng_nm"].to_numpy(dtype=np.float64)
    ep = L["ep"].to_numpy(dtype=np.int64)
    ts = L["t_star"].to_numpy(dtype=np.float64)
    inev = L["event_id"].to_numpy(dtype=np.float64) >= 0
    masked = L["mask_reason"].to_numpy().astype(str) != ""
    post = inev & (ep > ts)
    pre = ~post & ~np.isnan(tau)
    g = np.zeros(len(L), np.int8)
    g[pre & (tau <= gr["warn_max_min"])] = 1
    g[pre & (tau <= gr["alarm_min"])] = 2
    g[pre & (tau <= gr["emergency_min"])] = 3
    g[~post & inev & (rng <= ev["close_d_nm"])] = 3
    g[post & ((ep - ts) <= gr["hold_max_min"] * 60)] = 2
    g[post & (rng <= ev["close_d_nm"])] = 3
    g[masked] = -1
    nan = np.isnan(tau)
    tau_ok = np.where(masked, nan,
             np.where(post, np.where(g > 0, tau == 0, nan),
             np.where(g > 0, ~nan, nan | (tau > gr["warn_max_min"]))))
    return g, tau_ok


def verify(con, name: str, ds: Path, lab: Path, pairs: Path, spec: dict,
           lspec: dict, n_smp: int) -> bool:
    d = ds / name
    lp = lab / name / f"{name}_labels.parquet"
    if not d.exists() or not lp.exists():
        print(f"[skip] {name}")
        return True

    X = np.load(d / "X.npy", mmap_mode="r")
    S = np.load(d / "S.npy")
    YT = np.load(d / "YTAU.npy")
    TAU = np.load(d / "TAU.npy")
    M = pd.read_parquet(d / "meta.parquet")
    T, F = spec["T"], len(spec["seq_feats"])
    ev, gr = lspec["event"], lspec["grades"]
    need_future = int(gr["warn_max_min"] * 60)
    ok = True

    print(f"\n{'=' * 74}\n  {name}\n{'=' * 74}")

    # --- A. 배열 정합성 ---
    print("\n[A] 배열 정합성")
    ok &= chk(len(X) == len(S) == len(YT) == len(TAU) == len(M),
              "배열 길이 일치", f"{len(X):,}")
    ok &= chk(X.shape[1:] == (T, F), f"시퀀스 차원 (T={T}, F={F})", str(X.shape[1:]))
    ok &= chk(S.shape[1] == len(spec["static_feats"]),
              f"정적 차원 {len(spec['static_feats'])}", str(S.shape[1]))
    ok &= chk(YT.shape[1:] == (2,) and TAU.shape[1:] == (2,),
              "YTAU/TAU 는 (N,2) = [라벨, CV]", f"{YT.shape} {TAU.shape}")
    sub = np.asarray(X[np.linspace(0, len(X) - 1, min(n_smp, len(X))).astype(int)])
    ok &= chk(not np.isnan(sub).any() and not np.isinf(sub).any(), "NaN/Inf 없음")
    ok &= chk(int(YT.min()) >= 0 and int(YT.max()) <= 3,
              "등급 범위 0~3 (마스크 -1 표본 없음)", f"{YT.min()}~{YT.max()}")
    y0, t0 = YT[:, 0], TAU[:, 0]
    ok &= chk(bool(((y0 > 0) <= (t0 >= 0)).all()), "경보 표본은 τ' 보유",
              f"위반 {int(((y0 > 0) & (t0 < 0)).sum())}")
    ok &= chk(bool(((t0 == 0) <= (y0 > 0)).all()), "τ'=0(사건 진행 중) 표본은 경보",
              f"위반 {int(((t0 == 0) & (y0 == 0)).sum())}")

    # --- B. 방향 전개 ---
    print("\n[B] 방향 전개")
    vc = M.dir.value_counts().to_dict()
    ok &= chk(vc.get(0, 0) == vc.get(1, 0), "dir 0/1 균형", str(vc))
    g = M.groupby(["sid", "ep"]).dir.nunique()
    ok &= chk(bool((g == 2).all()), "모든 (sid,ep)가 양방향 보유",
              f"단방향 {int((g != 2).sum())}건")
    key = M.assign(i=np.arange(len(M))).sort_values(["sid", "ep", "dir"])
    pair = key.groupby(["sid", "ep"]).i.apply(list)
    smp = pair.iloc[np.linspace(0, len(pair) - 1, min(200, len(pair))).astype(int)]
    fi = {f: k for k, f in enumerate(spec["seq_feats"])}
    swap = all(M.ship_own[a] == M.ship_tgt[b] and M.ship_tgt[a] == M.ship_own[b]
               for a, b in smp)
    ok &= chk(swap, "자선/타선 뒤바뀜 정상")
    sw = all(abs(float(X[a, -1, fi["sog_own"]]) - float(X[b, -1, fi["sog_tgt"]])) < 0.05
             for a, b in smp[:50])
    ok &= chk(sw, "sog_own/sog_tgt 교차 일치")

    # --- C~G. labels 원본과 대조 ---
    print("\n[C] 시퀀스 시간축 + [D] 값 대조 + [E] 라벨 대조 + [G] 필터")
    idx = np.linspace(0, len(M) - 1, min(n_smp, len(M))).astype(int)
    sids = M.sid.iloc[idx].unique().tolist()
    L = con.sql(f"""
        SELECT sid, epoch(t)::BIGINT ep, rng_nm, hist_sec, future_sec,
               y_tau, tau_min, cv_ytau, cv_tau, mask_reason, event_id, t_star
        FROM read_parquet('{lp}')
        WHERE sid IN ({','.join(repr(s) for s in sids)})
    """).df()
    Lm = {(r.sid, r.ep): r for r in L.itertuples()}

    # 완충지대(6~8해리, sid 없음) 대조용. sid 문자열 규약(ship_a|ship_b|k)에서
    # 선박쌍을 파싱해 그 쌍만 data/pairs 에서 끌어옵니다 — 라벨 없는 과거
    # 구간(is_buf)도 C/G 체크가 실제로 검증할 수 있게 하기 위함입니다.
    ship_pairs = sorted({tuple(s.split("|")[:2]) for s in sids})
    pp = pairs / name
    if ship_pairs and pp.exists() and any(pp.glob("*.parquet")):
        vals = ",".join(f"('{a}','{b}')" for a, b in ship_pairs)
        P = con.sql(f"""
            SELECT p.ship_a, p.ship_b, epoch(p.t)::BIGINT AS ep, p.rng_nm
            FROM read_parquet('{pp}/*.parquet') p
            JOIN (VALUES {vals}) AS sp(sa, sb)
              ON p.ship_a = sp.sa AND p.ship_b = sp.sb
        """).df()
        Pm = {(r.ship_a, r.ship_b, r.ep): r.rng_nm for r in P.itertuples()}
    else:
        Pm = {}

    def same_tau(v: float, ref: float) -> bool:
        return (v < 0 and np.isnan(ref)) or (not np.isnan(ref) and abs(v - ref) < 1e-3)

    e_time = e_val = e_lab = e_tau = e_filt = 0
    for i in idx:
        sid, ep = M.sid[i], int(M.ep[i])
        pa, pb, _ = sid.split("|")
        r = Lm.get((sid, ep))
        if r is None:
            e_time += 1
            continue
        # C: 마지막 스텝이 기준시각의 값인가 (rng 로 대조)
        if abs(float(X[i, -1, fi["rng_nm"]]) - r.rng_nm) > 0.02:
            e_val += 1
        # C: 첫 스텝이 t-k분 인가. 세션(labels) 안에 없으면 완충지대(pairs)
        # 에서 같은 시각을 찾아 대조 — 둘 다 없을 때만 스킵.
        r0 = Lm.get((sid, ep - (T - 1) * GRID))
        r0_rng = r0.rng_nm if r0 is not None else Pm.get(
            (pa, pb, ep - (T - 1) * GRID))
        if r0_rng is not None and float(X[i, 0, fi["present"]]) > 0.5:
            if abs(float(X[i, 0, fi["rng_nm"]]) - r0_rng) > 0.02:
                e_time += 1
        # E: 등급·τ' 가 원본 열 그대로인가 (라벨, CV 둘 다)
        if int(YT[i, 0]) != int(r.y_tau) or int(YT[i, 1]) != int(r.cv_ytau):
            e_lab += 1
        if not (same_tau(float(TAU[i, 0]), r.tau_min)
                and same_tau(float(TAU[i, 1]), r.cv_tau)):
            e_tau += 1
        # G: 필터 조건. T스텝 중 라벨(Lm) 또는 완충지대(Pm)로 실제 채워진
        # 비율이 min_fill 이상인지 직접 재계산 — dataset.py(process_sid)가
        # 지키는 계약과 독립적으로 대조. 마스크는 표본 금지, 경보는 사후
        # 확정값이라 미래 조건 없음, 평시만 future >= warn_max.
        n_present = sum(
            1 for kk in range(T)
            if (sid, ep - kk * GRID) in Lm or (pa, pb, ep - kk * GRID) in Pm)
        bad_f = (r.y_tau < 0) or (r.y_tau == 0 and r.future_sec < need_future)
        if n_present / T < spec.get("min_fill", 0.8) or bad_f:
            e_filt += 1

    n = len(idx)
    ok &= chk(e_time == 0, f"시퀀스 시간축 정렬 ({n}건 표본)", f"불일치 {e_time}")
    ok &= chk(e_val == 0, "마지막 스텝 = 기준시각 값", f"불일치 {e_val}")
    ok &= chk(e_lab == 0, "YTAU = labels 원본 y_tau / cv_ytau", f"불일치 {e_lab}")
    ok &= chk(e_tau == 0, "TAU = labels 원본 tau_min / cv_tau (없음 = -1)", f"불일치 {e_tau}")
    ok &= chk(e_filt == 0, "마스크 제외 · 평시 미래 조건 · min_fill 준수", f"위반 {e_filt}")

    # --- E2. 라벨을 저장 열에서 독립 재계산 (표본 sid 의 전 프레임) ---
    print(f"\n[E2] 라벨 독립 재계산 (표본 sid {len(sids)}개, 프레임 {len(L):,})")
    g2, tau_ok = regrade(L, ev, gr)
    y_src = L["y_tau"].to_numpy(dtype=np.int64)
    bad = int((g2 != y_src).sum())
    ok &= chk(bad == 0, "등급 규칙 재적용 = y_tau", f"불일치 {bad}")
    ok &= chk(bool(tau_ok.all()), "τ' 일관성 (마스크·평시 없음 / 진행 중 0 / 경보 보유)",
              f"위반 {int((~tau_ok).sum())}")

    # --- F. 누설 ---
    print("\n[F] 누설 검사")
    feats = list(spec["seq_feats"]) + list(spec["static_feats"])
    leak = [f for f in feats
            if f in LABEL_LIKE or f.startswith(("y_h", "cv_h", "sv10"))]
    ok &= chk(len(leak) == 0, "시퀀스·정적 피처에 라벨/미래/옛 정의 열 없음", str(leak))
    lastd = np.asarray(X[idx, -1, fi["dcpa_nm"]])
    corr = np.corrcoef(lastd, YT[idx, 0])[0, 1]
    print(f"       참고: dcpa_last vs 등급 상관 {corr:+.3f} (강한 음상관은 정상)")

    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--dataset", default=None, help="기본: <data-dir>/dataset_actual")
    ap.add_argument("--labels", default=None,
                    help="기본: 학습셋 spec 의 labels_dir (없으면 <data-dir>/labels_actual)")
    ap.add_argument("--pairs-dir", default=None, help="완충지대 대조용. 기본: <data-dir>/pairs")
    ap.add_argument("--samples", type=int, default=500, help="세션당 대조 표본 수")
    ap.add_argument("--memory", default="16GB")
    a = ap.parse_args()

    dd = Path(a.data_dir)
    ds = Path(a.dataset) if a.dataset else dd / "dataset_actual"
    if not (ds / "spec.json").exists():
        print(f"[error] {ds}/spec.json 없음", file=sys.stderr)
        return 1
    spec = json.loads((ds / "spec.json").read_text())
    lab = Path(a.labels) if a.labels else Path(spec.get("labels_dir") or dd / "labels_actual")
    pairs = Path(a.pairs_dir) if a.pairs_dir else dd / "pairs"
    if not (lab / "spec.json").exists():
        print(f"[error] {lab}/spec.json 없음 — label.py 산출물이 아닙니다", file=sys.stderr)
        return 1
    lspec = json.loads((lab / "spec.json").read_text())
    names = a.sessions or sorted(d.name for d in ds.iterdir() if d.is_dir())

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{a.memory}'")
    print(f"spec: k={spec['k_min']}분 T={spec['T']} stride={spec['stride_sec']}초 "
          f"라벨 {spec.get('label_mode')}  {lab}"
          + (f"  완충지대 {spec['buffer']['sec']}초" if spec.get("buffer", {}).get("enabled") else ""))
    print("\n[0] 정의 일치")
    allok = chk(spec.get("label_mode") == "actual" and lspec.get("label_mode") == "actual",
                "학습셋·라벨 모두 실제 근접 사건 라벨(actual)")
    allok &= chk("horizons" not in spec and not any(k in spec.get("labels", {}) for k in ("Y", "CV")),
                 "학습셋에 옛 정의(구간최대 Y/CV, horizons) 없음")
    allok &= chk(spec.get("label_spec", {}).get("event") == lspec.get("event")
                 and spec.get("label_spec", {}).get("grades") == lspec.get("grades"),
                 "학습셋 spec 의 라벨 정의 = 라벨 디렉터리 spec")

    for n in names:
        try:
            allok &= verify(con, n, ds, lab, pairs, spec, lspec, a.samples)
        except Exception as e:  # noqa: BLE001
            print(f"[error] {n}: {e}", file=sys.stderr)
            allok = False

    print(f"\n{'=' * 74}\n  {'전체 통과' if allok else '실패 항목 있음 — 위 [NG] 확인'}"
          f"\n{'=' * 74}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
