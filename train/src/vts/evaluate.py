"""VTS 충돌위험 예측 평가.

모델 종류와 무관하게 예측 배열만 받아 동일한 잣대로 잽니다.

핵심 원칙: 전체 정확도는 의미가 없습니다.
등속직진(CV) 외삽만으로 87~90%가 맞기 때문에, 모델의 가치는
CV가 틀리는 구간에서 얼마나 맞히느냐에 있습니다.

지표
    1. 전체 정확도 / 순서형 MAE          vs CV 베이스라인
    2. CV 불일치 구간 정확도             <- 실질 성과
    3. 등급별 recall / precision
    4. 조우유형별 (HO/AM 집중)
    5. 기동 / 유지 구간 층화
    6. 시간당 경보·오경보 건수           <- 실무 수용성
    7. 조기경보시간 (lead time)
    8. 데이터 품질별 (gap)
    9. 세션별 (도메인 시프트)

사용법
    python -m vts.evaluate --pred preds/lgbm --sessions session_4 session_7
    python -m vts.evaluate --pred preds/tcn --horizon 10 --alert-level 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GRADES = ["평시", "Warning", "Alarm", "Emergency"]
ECM = ["NA", "SF", "OT", "CR", "HO", "AM"]
TURN_DEG = 10.0     # 윈도우 내 상대헤딩 변화가 이보다 크면 기동 구간
# 품질 층화는 고정 임계 대신 중앙값으로 분할 (윈도우 최댓값을 쓰면 95%가 한쪽에 몰림)


# ---- 기본 지표 -------------------------------------------------------------

def basic(y: np.ndarray, p: np.ndarray) -> dict:
    """정확도, 순서형 MAE, 인접 정확도(±1 이내)."""
    return {
        "n": len(y),
        "acc": float((y == p).mean()),
        "mae": float(np.abs(y.astype(int) - p.astype(int)).mean()),
        "adj": float((np.abs(y.astype(int) - p.astype(int)) <= 1).mean()),
    }


def per_class(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    rows = []
    for g in range(4):
        ty, tp = y == g, p == g
        tpn = int((ty & tp).sum())
        rows.append({
            "등급": GRADES[g], "실제": int(ty.sum()), "예측": int(tp.sum()),
            "recall": tpn / max(ty.sum(), 1),
            "precision": tpn / max(tp.sum(), 1),
        })
    d = pd.DataFrame(rows)
    d["f1"] = 2 * d.recall * d.precision / (d.recall + d.precision).replace(0, np.nan)
    return d


def confusion(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    m = np.zeros((4, 4), dtype=int)
    np.add.at(m, (y.astype(int), p.astype(int)), 1)
    return pd.DataFrame(m, index=[f"실제 {g}" for g in GRADES],
                        columns=[f"예측 {g}" for g in GRADES])


# ---- 층화 ------------------------------------------------------------------

def strata(X: np.ndarray, S: np.ndarray, spec: dict) -> dict:
    """시퀀스에서 층화 변수 추출."""
    f = spec["seq_feats"]
    hs, hc = f.index("hdg_sin"), f.index("hdg_cos")
    cs, cc = f.index("cog_own_sin"), f.index("cog_own_cos")
    gi = f.index("gap_max")

    def turn(si, ci):
        a0 = np.arctan2(X[:, 0, si], X[:, 0, ci])
        a1 = np.arctan2(X[:, -1, si], X[:, -1, ci])
        d = np.degrees(np.abs(np.arctan2(np.sin(a1 - a0), np.cos(a1 - a0))))
        return d

    return {
        "maneuver": np.maximum(turn(hs, hc), turn(cs, cc)) > TURN_DEG,
        "ecm": S[:, :6].argmax(1),
        "gap": np.median(X[:, :, gi], axis=1),
    }


def by_group(y, p, cv, key, names=None) -> pd.DataFrame:
    rows = []
    for k in np.unique(key):
        m = key == k
        if m.sum() < 30:
            continue
        rows.append({
            "그룹": names[int(k)] if names else str(k),
            "n": int(m.sum()),
            "비율%": round(100 * m.mean(), 2),
            "모델": round(100 * (y[m] == p[m]).mean(), 2),
            "CV": round(100 * (y[m] == cv[m]).mean(), 2),
            "차이": round(100 * ((y[m] == p[m]).mean() - (y[m] == cv[m]).mean()), 2),
            "경보율%": round(100 * (y[m] > 0).mean(), 2),
        })
    return pd.DataFrame(rows)


# ---- 운용 지표 -------------------------------------------------------------

KEY = ["session", "sid", "dir"]
# sid 는 VTS 세션 안에서만 고유합니다(README §7). session 을 빼고 묶으면 몇 주
# 떨어진 무관한 조우가 한 에피소드가 됩니다. 실측상 평가 4세션에서 425개 충돌.


def _keyed(meta: pd.DataFrame) -> pd.DataFrame:
    return meta if "session" in meta.columns else meta.assign(session="_")


def episodes(meta: pd.DataFrame, flag: np.ndarray, gap_sec: int = 180):
    """연속 경보 구간을 이벤트로 묶음. (session, sid, dir) 단위."""
    d = _keyed(meta).assign(flag=flag).reset_index(drop=True)
    d = d[d.flag].sort_values(KEY + ["ep"])
    if len(d) == 0:
        return pd.DataFrame(columns=KEY + ["t0", "t1", "idx"])
    gd = d.groupby(KEY).ep.diff()
    d["ev"] = (gd.isna() | (gd > gap_sec)).cumsum()
    return d.groupby("ev").agg(session=("session", "first"), sid=("sid", "first"),
                               dir=("dir", "first"),
                               t0=("ep", "min"), t1=("ep", "max"),
                               idx=("ep", "size")).reset_index(drop=True)


def alarm_rate(meta: pd.DataFrame, y: np.ndarray, p: np.ndarray, lvl: int) -> dict:
    """시간당 경보·오경보 건수. 관제사 수용성의 핵심 지표."""
    # 세션들은 몇 달씩 떨어져 있습니다. 전체 min~max 를 쓰면 관측하지 않은
    # 구간까지 분모에 들어가 경보율이 실제보다 낮게 나옵니다(실측 22.7배 차이).
    mk = _keyed(meta)
    hours = float(mk.groupby("session").ep.agg(lambda e: e.max() - e.min()).sum()) / 3600.0
    pe = episodes(mk, p >= lvl)
    if len(pe) == 0:
        return {"hours": hours, "alerts_h": 0.0, "false_h": 0.0, "precision": np.nan}

    # 각 예측 이벤트 구간에 실제 경보가 있었는지
    tv = mk.assign(t=y >= lvl)
    ok = []
    for _, e in pe.iterrows():
        m = ((tv.session == e.session) & (tv.sid == e.sid) & (tv.dir == e.dir) &
             (tv.ep >= e.t0) & (tv.ep <= e.t1))
        ok.append(bool(tv.loc[m, "t"].any()))
    ok = np.array(ok)
    te = episodes(meta, y >= lvl)
    return {
        "hours": hours,
        "true_events": len(te),
        "pred_events": len(pe),
        "alerts_h": len(pe) / hours,
        "false_h": (~ok).sum() / hours,
        "precision": ok.mean(),
    }


def lead_time(meta: pd.DataFrame, y_near: np.ndarray, p_far: np.ndarray,
              lvl: int) -> dict:
    """조기경보시간.

    가장 짧은 지평의 실제 라벨을 '위험 도달 시점'의 대용으로 두고,
    긴 지평 예측이 그보다 얼마나 앞서 울렸는지 잽니다.
    """
    d = _keyed(meta).assign(near=y_near >= lvl, far=p_far >= lvl)
    out = []
    for _, g in d.groupby(KEY, sort=False):
        if not g.near.any():
            continue
        t_true = g.loc[g.near, "ep"].min()
        pf = g[(g.far) & (g.ep <= t_true)]
        if len(pf) == 0:
            out.append(0.0)          # 사전 경보 실패
        else:
            out.append((t_true - pf.ep.min()) / 60.0)
    if not out:
        return {}
    a = np.array(out)
    hit = a[a > 0]
    return {
        "에피소드": len(a),
        "사전탐지율": round(float(len(hit) / len(a)), 3),
        "탐지시 중앙(분)": round(float(np.median(hit)), 2) if len(hit) else 0.0,
        "탐지시 평균(분)": round(float(hit.mean()), 2) if len(hit) else 0.0,
        "탐지시 p90(분)": round(float(np.quantile(hit, 0.9)), 2) if len(hit) else 0.0,
    }


# ---- 실행 ------------------------------------------------------------------

def load(ds: Path, names: list[str], pred: Path, hi: int):
    Y, P, C, S, X, M = [], [], [], [], [], []
    for n in names:
        d = ds / n
        f = pred / f"{n}.npy"
        if not d.exists() or not f.exists():
            print(f"[skip] {n} (예측 없음)", file=sys.stderr)
            continue
        p = np.load(f)
        if p.ndim == 3:                       # 확률이면 argmax
            p = p.argmax(-1)
        Y.append(np.load(d / "Y.npy")[:, hi]); P.append(p[:, hi] if p.ndim > 1 else p)
        C.append(np.load(d / "CV.npy")[:, hi])
        S.append(np.load(d / "S.npy")); X.append(np.load(d / "X.npy", mmap_mode="r"))
        m = pd.read_parquet(d / "meta.parquet"); m["session"] = n
        M.append(m)
    if not Y:
        return None
    return (np.concatenate(Y), np.concatenate(P), np.concatenate(C),
            np.concatenate(S), np.concatenate([np.asarray(x) for x in X]),
            pd.concat(M, ignore_index=True))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--pred", required=True, help="<pred>/<session>.npy")
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--alert-level", type=int, default=2,
                    help="경보로 간주할 등급 하한 (2=Alarm)")
    a = ap.parse_args()

    ds = Path(a.data_dir) / "dataset"
    spec = json.loads((ds / "spec.json").read_text())
    if a.horizon not in spec["horizons"]:
        print(f"[error] H={a.horizon} 없음. {spec['horizons']}", file=sys.stderr)
        return 1
    hi = spec["horizons"].index(a.horizon)

    r = load(ds, a.sessions, Path(a.pred), hi)
    if r is None:
        print("[error] 데이터 없음", file=sys.stderr)
        return 1
    y, p, cv, S, X, M = r
    st = strata(X, S, spec)
    W = 74

    print(f"\n{'=' * W}\n  H={a.horizon}분   샘플 {len(y):,}   "
          f"세션 {', '.join(a.sessions)}\n{'=' * W}")

    print("\n[1] 전체")
    bm, bc = basic(y, p), basic(y, cv)
    print(f"  {'':10} {'모델':>8} {'CV':>8} {'차이':>8}")
    for k, lab in (("acc", "정확도"), ("adj", "±1이내"), ("mae", "MAE")):
        print(f"  {lab:<10} {bm[k]:>8.4f} {bc[k]:>8.4f} {bm[k] - bc[k]:>+8.4f}")

    print("\n[2] CV 불일치 구간  <- 모델의 실질 기여 영역")
    mm = y != cv
    print(f"  구간 크기 {mm.sum():,} ({100 * mm.mean():.2f}%)")
    print(f"  모델 정확도 {100 * (y[mm] == p[mm]).mean():.2f}%   (CV는 정의상 0%)")
    print(f"  CV 일치 구간 정확도 {100 * (y[~mm] == p[~mm]).mean():.2f}%  "
          f"(여기서 떨어지면 손해)")

    print("\n[3] 등급별")
    print(per_class(y, p).to_string(index=False,
                                    float_format=lambda v: f"{v:.4f}"))

    print("\n[4] 혼동행렬")
    print(confusion(y, p).to_string())

    print("\n[5] 조우유형별")
    print(by_group(y, p, cv, st["ecm"], ECM).to_string(index=False))

    print("\n[6] 기동 / 유지 구간")
    print(by_group(y, p, cv, st["maneuver"].astype(int),
                   ["유지", "기동"]).to_string(index=False))

    print("\n[7] 데이터 품질 (윈도우 중앙 gap)")
    gq = float(np.median(st["gap"]))
    print(by_group(y, p, cv, (st["gap"] > gq).astype(int),
                   [f"양호(<={gq:.0f}s)", f"저품질(>{gq:.0f}s)"]).to_string(index=False))

    print(f"\n[8] 경보율  (등급>={a.alert_level} 이상을 경보로 간주)")
    for lab, pr in (("모델", p), ("CV", cv)):
        ar = alarm_rate(M, y, pr, a.alert_level)
        print(f"  {lab:<5} 시간당 경보 {ar['alerts_h']:6.2f}건  "
              f"오경보 {ar['false_h']:6.2f}건  "
              f"이벤트정밀도 {ar['precision']:.3f}  "
              f"(실제 {ar['true_events']:,} / 예측 {ar['pred_events']:,})")

    print(f"\n[9] 조기경보시간  (H={spec['horizons'][0]}분 라벨을 도달시점 대용)")
    y_near = np.concatenate([np.load(ds / n / "Y.npy")[:, 0] for n in a.sessions])
    lt = lead_time(M, y_near, p, a.alert_level)
    if lt:
        print("  " + "  ".join(f"{k} {v}" for k, v in lt.items()))

    print("\n[10] 세션별")
    print(by_group(y, p, cv, M.session.astype("category").cat.codes.to_numpy(),
                   list(M.session.astype("category").cat.categories)
                   ).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
