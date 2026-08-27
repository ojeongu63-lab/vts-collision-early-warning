"""VTS 충돌위험 예측 평가.

모델 종류와 무관하게 예측 배열만 받아 동일한 잣대로 잽니다.

핵심 원칙: 라벨의 85.5%가 평시라, 평시를 평시로 맞히는 것이 지배하는
지표는 전부 모델 비교에 쓸 수 없습니다. 실측으로 확인한 함정 셋:

    전체 정확도  등속직진(CV)만으로 89.16%. 모델이 오히려 낮게 나옴
    macroF1(4급) Emergency 가 1/4 지분인데 τ=0 은 현재 dcpa/tcpa 로
                 결정되는 산수라 어떤 모델이든 0.94~1.00. 남는 25% 가
                 모델 구분에 기여하지 않고 실제 차이를 희석함
    valid MAE    실제 평시가 MAE 의 53.8% 를 차지. 경보 등급은 소수 지분

그래서 주지표는 아래 둘입니다.

    누락   실제 경보(W 이상)인데 평시로 낸 비율. 화면에 아예 안 뜨는
           진짜 실패이고, 등급이 한 칸 어긋나는 것과 무게가 다릅니다
    A잡음  실제 Alarm 이상을 최소 Warning 으로라도 띄운 비율. 이게 높으면
           Alarm 재현율 하락은 "등급을 낮게 표시"이지 "위험을 놓침"이 아님

누락은 반드시 [8] 오경보와 짝으로 읽습니다. 임계를 낮추면 누락이 줄고
오경보가 늘어 한쪽만 보면 아무 말도 못 합니다.

F1 계열은 macroF1(E제외)까지도 이 축을 제대로 못 잽니다. 실측에서 C 는
A 보다 누락이 3.8%p 낮은데(16.6 vs 20.4) macroF1(E제외)은 0.5391 vs
0.5405 로 오히려 뒤집힙니다 — Warning 을 더 띄운 대가로 precision 이
깎여 상쇄되기 때문입니다. 모델 선택은 누락·오경보 쌍으로 하세요.

층화(조우유형·기동·품질·세션)도 정확도 차이만 보면 뒤집힙니다. 기동
구간에서 모델은 CV보다 정확도가 3.17%p 낮지만, CV 는 그 구간 실제
경보의 68.7% 를 놓칩니다(모델 20.5%). 그래서 각 층에 누락을 함께 냅니다.

지표
    1. 전체 — 정확도/MAE + macroF1(E제외) + 누락/A잡음
    2. CV 불일치 구간 정확도             <- 실질 성과
    3. 등급별 recall / precision
    4. 조우유형별 (HO/AM 집중)
    5. 기동 / 유지 구간 층화
    6. 시간당 경보·오경보 건수           <- 실무 수용성
    7. 조기경보시간 (lead time)
    8. 데이터 품질별 (gap)
    9. 세션별 (도메인 시프트)

사용법
    python -m vts.evaluate --pred preds/tcn_B_actual_op --label ytau \
        --sessions session_4 session_7 session_11 session_15
    python -m vts.evaluate --pred preds/lgbm --sessions session_4 session_7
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

def miss_rate(y: np.ndarray, p: np.ndarray) -> float:
    """실제 경보(W 이상)인데 평시로 낸 비율 — 화면에 아예 안 뜨는 실패."""
    al = y > 0
    return float((al & (p == 0)).sum() / max(al.sum(), 1))


def high_seen(y: np.ndarray, p: np.ndarray) -> float:
    """실제 Alarm 이상을 최소 Warning 으로라도 띄운 비율(A잡음)."""
    hi = y >= 2
    return float((hi & (p >= 1)).sum() / max(hi.sum(), 1))


def macro_f1(y: np.ndarray, p: np.ndarray, ks=(0, 1, 2, 3)) -> float:
    """등급별 F1 평균. ks=(0,1,2) 면 Emergency 를 뺍니다.

    E 를 넣으면 어떤 모델이든 0.94~1.00 을 받아 1/4 지분이 상수처럼 깔리고,
    정작 예측이 필요한 W/A 의 차이가 4분의 1로 희석됩니다.
    """
    f = []
    for k in ks:
        ty, tp = y == k, p == k
        n = (ty & tp).sum()
        r, pr = n / max(ty.sum(), 1), n / max(tp.sum(), 1)
        f.append(0.0 if r + pr == 0 else 2 * r * pr / (r + pr))
    return float(np.mean(f))


def basic(y: np.ndarray, p: np.ndarray) -> dict:
    """정확도·MAE 와 함께 누락/A잡음/macroF1 을 냅니다.

    앞의 셋은 평시 지분에 지배되므로 단독으로 읽으면 안 됩니다.
    """
    return {
        "n": len(y),
        "acc": float((y == p).mean()),
        "mae": float(np.abs(y.astype(int) - p.astype(int)).mean()),
        "adj": float((np.abs(y.astype(int) - p.astype(int)) <= 1).mean()),
        "mF1": macro_f1(y, p, (0, 1, 2)),
        "miss": miss_rate(y, p),
        "seen": high_seen(y, p),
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
    """층별 정확도와 누락을 함께 냅니다.

    정확도만 보면 뒤집힙니다 — 기동 구간에서 모델은 CV보다 정확도가
    3.17%p 낮지만 누락은 20.5% vs 68.7% 입니다. 층 안에 평시가 몰려
    있으면 평시만 잘 맞혀도 정확도가 높게 나오기 때문입니다.
    """
    rows = []
    for k in np.unique(key):
        m = key == k
        if m.sum() < 30:
            continue
        rows.append({
            "그룹": names[int(k)] if names else str(k),
            "n": int(m.sum()),
            "비율%": round(100 * m.mean(), 2),
            "경보율%": round(100 * (y[m] > 0).mean(), 2),
            "정확도": round(100 * (y[m] == p[m]).mean(), 2),
            "CV정확": round(100 * (y[m] == cv[m]).mean(), 2),
            "누락": round(100 * miss_rate(y[m], p[m]), 2),
            "CV누락": round(100 * miss_rate(y[m], cv[m]), 2),
            "A잡음": round(100 * high_seen(y[m], p[m]), 2),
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

    # 각 예측 이벤트 구간에 실제 경보가 있었는지.
    #
    # 이벤트마다 전체 프레임을 마스킹하면 O(이벤트 x 행) 입니다 — 68만 행에서
    # 한 번에 35초라 임계 스윕이 불가능했습니다. (그룹, ep) 를 하나의 정수
    # 정렬키로 합치면 구간 경계를 searchsorted 로 한 번에 찾을 수 있어
    # O((이벤트 + 행) log 행) 이 됩니다. 판정 결과는 완전히 동일합니다.
    tv = (y >= lvl)
    gk = (mk.session.astype(str) + "|" + mk.sid.astype(str)
          + "|" + mk.dir.astype(str))
    codes, uniq = pd.factorize(gk, sort=False)
    lut = {k: i for i, k in enumerate(uniq)}
    ec = (pe.session.astype(str) + "|" + pe.sid.astype(str)
          + "|" + pe.dir.astype(str)).map(lut).to_numpy(np.int64)

    # ep 는 epoch 초(약 1.7e9)라 2^32 로 자리를 띄우면 겹치지 않습니다.
    BIG = np.int64(1) << 32
    key = codes.astype(np.int64) * BIG + mk.ep.to_numpy(np.int64)
    o = np.argsort(key, kind="stable")
    ks, ts = key[o], tv[o]
    cum = np.concatenate(([0], np.cumsum(ts.astype(np.int64))))
    lo = np.searchsorted(ks, ec * BIG + pe.t0.to_numpy(np.int64), "left")
    hi = np.searchsorted(ks, ec * BIG + pe.t1.to_numpy(np.int64), "right")
    ok = (cum[hi] - cum[lo]) > 0
    te = episodes(meta, y >= lvl)
    return {
        "hours": hours,
        "true_events": len(te),
        "pred_events": len(pe),
        "alerts_h": len(pe) / hours,
        "false_h": (~ok).sum() / hours,
        "precision": ok.mean(),
    }


def flips(meta: pd.DataFrame, p: np.ndarray) -> dict:
    """조우당 등급 전환 횟수.

    tau 라벨은 시간이 흐르면 등급이 단조 상승하는 게 정상입니다. 예측이
    오르내리면 관제사 화면에서 경보가 깜빡여 신뢰를 잃습니다(G1110 2.4).
    """
    d = _keyed(meta).assign(p=p).sort_values(KEY + ["ep"])
    g = d.groupby(KEY, sort=False)["p"]
    ch = g.diff()
    n_enc = d.groupby(KEY, sort=False).ngroups
    return {
        "조우": n_enc,
        "전환/조우": float((ch != 0).sum() - n_enc) / max(n_enc, 1),
        "하강전환%": float(100 * (ch < 0).sum() / max((ch != 0).sum() - n_enc, 1)),
    }


def tau_error(t_true: np.ndarray, t_pred: np.ndarray) -> dict:
    """진입이 실제로 일어난 프레임에서의 도달시간 오차(분).

    등급으로 자르기 전 원값이라 "몇 분 틀렸나"를 직접 말할 수 있습니다.
    """
    m = (t_true >= 0) & (t_pred >= 0)
    if not m.any():
        return {}
    e = np.abs(t_pred[m] - t_true[m])
    return {"n": int(m.sum()), "MAE": float(e.mean()),
            "중앙": float(np.median(e)), "p90": float(np.percentile(e, 90))}


def warn_lead(meta: pd.DataFrame, p: np.ndarray, gap_sec: int = 180) -> dict:
    """Warning 선행률 — Alarm 이전에 Warning 이 떴는가.

    G1110 상 Warning 의 존재 이유가 "즉각 개입 전에 주의를 환기"하는 것이라,
    Warning 없이 Alarm 이 튀어나오면 그 등급 체계는 제 역할을 못 한 것입니다.
    """
    d = _keyed(meta).assign(p=p).sort_values(KEY + ["ep"])
    lead, direct = [], 0
    for _, g in d.groupby(KEY, sort=False):
        al = g.index[g.p >= 2]
        if len(al) == 0:
            continue
        t_al = g.loc[al[0], "ep"]
        wn = g[(g.p == 1) & (g.ep < t_al)]
        if len(wn) == 0:
            direct += 1
        else:
            lead.append((t_al - wn.ep.min()) / 60.0)
    tot = len(lead) + direct
    if tot == 0:
        return {}
    return {"Alarm조우": tot, "선행률": len(lead) / tot,
            "직행%": 100 * direct / tot,
            "선행중앙(분)": float(np.median(lead)) if lead else 0.0,
            "선행p90(분)": float(np.percentile(lead, 90)) if lead else 0.0}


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


def event_lead(meta: pd.DataFrame, y: np.ndarray, p: np.ndarray, tau: np.ndarray,
               horizon_min: float = 15.0, lvl: int = 1) -> dict:
    """사건 예고 시간 — τ 라벨이 가리키는 사건(T* = ep + τ)마다 모델이 얼마나 일찍 경보를 냈나.

    라벨의 뜻이 "사건까지 남은 시간"이므로 성능도 사건·시간 단위로 봅니다. 사건 = (session, sid, T*).
    사건마다 T* 이전 horizon 안의 표본(양 방향)에서 예측 등급 >= lvl 인 첫 표본까지의 시간이 예고 시간.
    없으면 0 (사전 경보 실패). 라벨 자신의 예고 시간(표본으로 가능한 최대)도 같이 냅니다.
    """
    mk = _keyed(meta)
    ep = mk.ep.to_numpy(np.int64)
    pre = (y > 0) & (tau > 0)
    if not pre.any():
        return {}
    tstar = np.round((ep + tau * 60.0) / 10.0).astype(np.int64) * 10
    key = mk.session.astype(str) + "|" + mk.sid.astype(str)
    d = pd.DataFrame({"key": key, "ep": ep, "ts": np.where(pre, tstar, -1), "hit": (p >= lvl) & pre})
    ev = d[pre].groupby(["key", "ts"]).agg(lab_first=("ep", "min")).reset_index()
    hit_first = d[d.hit].groupby(["key", "ts"]).ep.min().rename("mod_first").reset_index()
    ev = ev.merge(hit_first, on=["key", "ts"], how="left")
    lab_lead = (ev.ts - ev.lab_first) / 60.0
    mod_lead = np.where(ev.mod_first.notna(), (ev.ts - ev.mod_first.fillna(ev.ts)) / 60.0, 0.0)
    return {
        "사건": int(len(ev)),
        "사전경보율": float((mod_lead > 0).mean()),
        "예고 중앙(분)": float(np.median(mod_lead)),
        "≥5분": float((mod_lead >= 5).mean()),
        "≥10분": float((mod_lead >= 10).mean()),
        "라벨 예고 중앙(분)": float(np.median(lab_lead)),
        "라벨 ≥10분": float((lab_lead >= 10).mean()),
    }


# ---- 실행 ------------------------------------------------------------------

def load(ds: Path, names: list[str], pred: Path, hi: int, label: str = "y"):
    Y, P, C, S, X, M, T = [], [], [], [], [], [], []
    for n in names:
        d = ds / n
        f = pred / f"{n}.npy"
        if not d.exists() or not f.exists():
            print(f"[skip] {n} (예측 없음)", file=sys.stderr)
            continue
        p = np.load(f)
        if p.ndim == 3:                       # 확률이면 argmax
            p = p.argmax(-1)
        if label == "ytau":
            # YTAU/TAU 는 (N,2) = [실측, 등속직진 CV]. 지평 개념이 없습니다
            yc = np.load(d / "YTAU.npy")
            Y.append(yc[:, 0]); C.append(yc[:, 1])
            T.append(np.load(d / "TAU.npy"))
        else:
            Y.append(np.load(d / "Y.npy")[:, hi])
            C.append(np.load(d / "CV.npy")[:, hi])
            T.append(np.full((len(Y[-1]), 2), -1.0, dtype=np.float32))
        P.append(p[:, hi] if p.ndim > 1 and p.shape[1] > 1 else p.ravel())
        S.append(np.load(d / "S.npy")); X.append(np.load(d / "X.npy", mmap_mode="r"))
        m = pd.read_parquet(d / "meta.parquet"); m["session"] = n
        M.append(m)
    if not Y:
        return None
    return (np.concatenate(Y), np.concatenate(P), np.concatenate(C),
            np.concatenate(S), np.concatenate([np.asarray(x) for x in X]),
            pd.concat(M, ignore_index=True), np.concatenate(T))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--dataset", default=None,
                    help="학습셋 디렉터리. 기본 <data-dir>/dataset_actual")
    ap.add_argument("--pred", required=True, help="<pred>/<session>.npy")
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--horizon", type=int, default=10, help="--label y 에서만")
    ap.add_argument("--label", choices=["y", "ytau"], default="ytau",
                    help="ytau 등급(τ' 기준). y 는 옛 구간최대 학습셋에서만")
    ap.add_argument("--alert-level", type=int, default=2,
                    help="경보로 간주할 등급 하한 (2=Alarm)")
    a = ap.parse_args()

    ds = Path(a.dataset) if a.dataset else Path(a.data_dir) / "dataset_actual"
    spec = json.loads((ds / "spec.json").read_text())
    if a.label == "y":
        if "horizons" not in spec:
            print(f"[error] {ds}: 구간최대 라벨(Y/horizons)이 없는 학습셋입니다 — "
                  f"--label ytau 로 실행하세요", file=sys.stderr)
            return 1
        if a.horizon not in spec["horizons"]:
            print(f"[error] H={a.horizon} 없음. {spec['horizons']}", file=sys.stderr)
            return 1
    hi = spec["horizons"].index(a.horizon) if a.label == "y" else 0

    r = load(ds, a.sessions, Path(a.pred), hi, a.label)
    if r is None:
        print("[error] 데이터 없음", file=sys.stderr)
        return 1
    y, p, cv, S, X, M, T = r
    st = strata(X, S, spec)
    W = 74

    tag = f"H={a.horizon}분" if a.label == "y" else "tau (도달시간)"
    print(f"\n{'=' * W}\n  {tag}   샘플 {len(y):,}   "
          f"세션 {', '.join(a.sessions)}\n{'=' * W}")

    print("\n[1] 전체")
    bm, bc = basic(y, p), basic(y, cv)
    print(f"  {'':14} {'모델':>8} {'CV':>8} {'차이':>8}")
    print(f"  --- 주지표 (경보 성능) " + "-" * 26)
    for k, lab in (("miss", "누락"), ("seen", "A잡음"), ("mF1", "macroF1(E제외)")):
        d = bm[k] - bc[k]
        print(f"  {lab:<14} {bm[k]:>8.4f} {bc[k]:>8.4f} {d:>+8.4f}")
    print(f"  --- 참고 (평시 85.5% 에 지배됨) " + "-" * 18)
    for k, lab in (("acc", "정확도"), ("adj", "±1이내"), ("mae", "MAE")):
        print(f"  {lab:<14} {bm[k]:>8.4f} {bc[k]:>8.4f} {bm[k] - bc[k]:>+8.4f}")
    print(f"  참고: macroF1(4급) 모델 {macro_f1(y, p):.4f} / CV {macro_f1(y, cv):.4f}"
          f"  <- E 가 1/4 지분이라 모델 비교에 쓰지 마세요")
    print("  * 누락은 [8] 오경보와 짝으로 읽으세요. 임계를 낮추면 누락이 줄고 "
          "오경보가 늡니다.")

    print("\n[2] CV 불일치 구간  <- 모델의 실질 기여 영역")
    mm = y != cv
    print(f"  구간 크기 {mm.sum():,} ({100 * mm.mean():.2f}%)")
    print(f"  모델 정확도 {100 * (y[mm] == p[mm]).mean():.2f}%   (CV는 정의상 0%)")
    print(f"  CV 일치 구간 정확도 {100 * (y[~mm] == p[~mm]).mean():.2f}%  "
          f"(여기서 떨어지면 손해)")

    print("\n[3] 등급별   (Emergency = τ=0 = 현재 dcpa/tcpa 로 결정되는 상태 판정."
          "\n              예측이 아니라 산수라, 낮으면 결함이지만 높다고 성과가 아닙니다)")
    print(per_class(y, p).to_string(index=False,
                                    float_format=lambda v: f"{v:.4f}"))

    print("\n[4] 혼동행렬")
    print(confusion(y, p).to_string())

    print("\n  층화 표 읽는 법: 정확도는 층 안 평시 비율에 좌우되니 누락을 함께 보세요."
          "\n  누락 = 실제 경보인데 평시로 냄 / A잡음 = Alarm 이상을 최소 W 로 띄움")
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

    print("\n[9] 조기경보시간")
    if a.label == "ytau":
        # tau 자체가 도달시간이라 대용값이 필요 없습니다
        te = tau_error(T[:, 0], T[:, 1])
        if te:
            print(f"  CV  tau 오차  n {te['n']:,}  MAE {te['MAE']:.2f}분  "
                  f"중앙 {te['중앙']:.2f}분  p90 {te['p90']:.2f}분")
        print("  (모델 tau 오차는 τ 직접 회귀 학습이 있어야 채워집니다. "
              "<pred>/<session>_raw.npy 가\n"
              "   저장돼 있지만 지금 값은 등급을 실수로 회귀한 것이라 "
              "분으로 해석할 수 없습니다)")
        print("\n[9b] 사건 예고 시간  <- 사건(τ 가 가리키는 T*)마다 첫 경보(W 이상)가 T* 보다 얼마나 앞섰나")
        for lab, pr in (("모델", p), ("CV", cv)):
            el = event_lead(M, y, pr, T[:, 0], lvl=1)
            if el:
                print(f"  {lab:<5} 사건 {el['사건']:>6,}  사전경보율 {el['사전경보율']:.3f}  "
                      f"예고 중앙 {el['예고 중앙(분)']:.1f}분  ≥5분 {100 * el['≥5분']:.0f}%  ≥10분 {100 * el['≥10분']:.0f}%"
                      f"   (라벨 자체: 중앙 {el['라벨 예고 중앙(분)']:.1f}분, ≥10분 {100 * el['라벨 ≥10분']:.0f}%)")
    else:
        y_near = np.concatenate([np.load(ds / n / "Y.npy")[:, 0] for n in a.sessions])
        lt = lead_time(M, y_near, p, a.alert_level)
        if lt:
            print("  " + "  ".join(f"{k} {v}" for k, v in lt.items()))

    print("\n[10] Warning 선행률  <- G1110 상 Warning 의 존재 이유")
    for lab, pr in (("모델", p), ("CV", cv)):
        wl = warn_lead(M, pr)
        if wl:
            print(f"  {lab:<5} Alarm조우 {wl['Alarm조우']:>6,}  "
                  f"선행률 {wl['선행률']:.3f}  직행 {wl['직행%']:5.1f}%  "
                  f"선행 중앙 {wl['선행중앙(분)']:.1f}분  p90 {wl['선행p90(분)']:.1f}분")

    print("\n[11] 경보 안정성  <- 등급이 오르내리면 화면에서 깜빡임")
    for lab, pr in (("모델", p), ("CV", cv)):
        fl = flips(M, pr)
        print(f"  {lab:<5} 조우 {fl['조우']:>7,}  "
              f"전환/조우 {fl['전환/조우']:5.2f}회  "
              f"하강전환 {fl['하강전환%']:5.1f}%")

    print("\n[12] 세션별")
    print(by_group(y, p, cv, M.session.astype("category").cat.codes.to_numpy(),
                   list(M.session.astype("category").cat.categories)
                   ).to_string(index=False))

    print("\n[13] 조우 길이별  <- 짧은 조우는 Warning 이 구조적으로 불가능")
    dur = M.groupby(KEY[:3] if "session" in M else ["sid", "dir"])["ep"].transform(
        lambda s: (s.max() - s.min()) / 60.0).to_numpy()
    bins = np.digitize(dur, [10, 20, 40])
    print(by_group(y, p, cv, bins,
                   ["<10분", "10-20", "20-40", "40+"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
