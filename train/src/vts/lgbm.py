"""VTS LightGBM 베이스라인.

시퀀스 (T, F) 를 통계량으로 압축해 트리 모델에 넣습니다.
평탄화(T x F 개 피처)는 인접 스텝이 거의 동일해 분할점을 못 찾으므로 쓰지 않습니다.

출력은 회귀입니다. 위험도 스칼라를 예측하고 임계값으로 등급을 자릅니다.
분류로 하면 경보량을 조절하려 할 때마다 재학습해야 하지만,
회귀는 임계만 바꾸면 됩니다. 경보 폭주가 최대 과제이므로 이 유연성이 중요합니다.

출력은 tcn.py 와 같은 규약입니다 — 학습 세션·분할(선박쌍 해시 85/15)·타깃
(등급 회귀)이 같고, 평가셋 원출력 `{session}_raw.npy`·검증셋 원출력
`valid_raw.npz`·`thresholds.json` 을 같은 형식으로 남기므로 threshold.py(무릎
규칙)·evaluate.py 를 그대로 태워 TCN 과 같은 잣대로 비교할 수 있습니다.

사용법
    python -m vts.lgbm --cache                       # 피처만 추출
    python -m vts.lgbm --feat-set B                  # 등급(τ' 기준) 회귀 → models/preds/lgbm_B_actual
    python -m vts.lgbm --feat-set A                  # 제원 제외 ablation
    python -m vts.threshold --pred preds/lgbm_B_actual --fit-valid --knee \
        --save-preds preds/lgbm_B_actual_op
    python -m vts.evaluate --pred preds/lgbm_B_actual_op
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

TRAIN = ["session_2", "session_6", "session_9", "session_12"]
EVAL = ["session_4", "session_7", "session_11", "session_15"]
GRADES = ["평시", "Warning", "Alarm", "Emergency"]

RECENT = 12         # 최근 구간 = 12스텝 = 2분
VALID_Q = 0.85      # 세션 내 시간 분할 지점
BUFFER = 1500       # 초. (k + max_H) 만큼 떼어 조우세션 누설 차단

CORE = ["rng_nm", "dcpa_nm", "tcpa_min", "range_rate", "rel_speed"]
ANGLE = ["brg_sin", "brg_cos", "hdg_sin", "hdg_cos"]
STATE = ["sog_own", "sog_tgt", "cog_own_sin", "cog_own_cos"]
QUAL = ["interp_own", "interp_tgt", "gap_max", "tcpa_valid", "present"]

# tcn.py 와 같은 구성. 캐시는 전체 피처로 한 번만 만들고 여기서 이름으로
# 거릅니다 — extract() 가 피처를 독립적으로 통계 내므로 나중에 빼도
# 다른 피처의 값이 바뀌지 않습니다.
FEAT_SETS = {
    "A": {"loa": False},
    "B": {"loa": True},
}


def keep_cols(names: list[str], fs: dict) -> list[int]:
    """피처셋에 맞는 열 인덱스. 정적 제원은 st_loa_/st_lb_ 로 판별."""
    return [k for k, n in enumerate(names)
            if fs["loa"] or not n.startswith(("st_loa_", "st_lb_"))]

PARAMS = {
    "objective": "regression_l1",   # 순서형 라벨엔 L2보다 이상치에 강함
    "metric": "l1",
    "boosting_type": "gbdt",
    "num_leaves": 255,              # 기본 31은 450만 샘플에 심하게 과소적합
    "max_depth": -1,
    "min_data_in_leaf": 500,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "num_threads": -1,
    "max_bin": 255,
    "verbosity": -1,
}


# ---- 피처 추출 -------------------------------------------------------------

def _slope(a: np.ndarray) -> np.ndarray:
    """스텝당 선형 기울기. (N, T) -> (N,)"""
    t = np.arange(a.shape[1], dtype=np.float32)
    t = t - t.mean()
    return (a * t).sum(1) / (t * t).sum()


def _wrap(d: np.ndarray) -> np.ndarray:
    return np.degrees(np.abs(np.arctan2(np.sin(d), np.cos(d))))


def extract(X: np.ndarray, S: np.ndarray, feats: list[str]) -> tuple:
    """시퀀스 -> 통계 + 물리 파생 피처."""
    i = {f: k for k, f in enumerate(feats)}
    out, names = [], []

    def add(v, n):
        out.append(np.asarray(v, dtype=np.float32)); names.append(n)

    # 핵심 지표: 값·추세·변동을 모두. spec 에 없는 피처는 건너뜁니다
    for c in [c for c in CORE if c in i]:
        a = X[:, :, i[c]].astype(np.float32)
        add(a[:, -1], f"{c}_last")
        add(_slope(a), f"{c}_slope")
        add(_slope(a[:, -RECENT:]), f"{c}_slope_r")
        add(a.mean(1), f"{c}_mean")
        add(a.std(1), f"{c}_std")
        add(a.min(1), f"{c}_min")
        add(a.max(1), f"{c}_max")
        add(a[:, -1] - a[:, 0], f"{c}_delta")

    # 각도: min/max 는 의미 없음. 마지막값과 변화율만
    for c in ANGLE:
        a = X[:, :, i[c]].astype(np.float32)
        add(a[:, -1], f"{c}_last")
        add(_slope(a), f"{c}_slope")
        add(_slope(a[:, -RECENT:]), f"{c}_slope_r")

    for c in STATE:
        a = X[:, :, i[c]].astype(np.float32)
        add(a[:, -1], f"{c}_last")
        add(_slope(a), f"{c}_slope")
        add(a.std(1), f"{c}_std")

    for c in QUAL:
        add(X[:, :, i[c]].astype(np.float32).mean(1), f"{c}_mean")

    # ---- 물리 파생 ----
    tc = X[:, :, i["tcpa_min"]].astype(np.float32)
    # 등속직진이면 TCPA 는 분당 정확히 1분씩 감소. 이탈도가 기동의 직접 증거
    add(np.abs(_slope(tc) * 6.0 + 1.0), "tcpa_slope_dev")
    add(np.abs(_slope(tc[:, -RECENT:]) * 6.0 + 1.0), "tcpa_slope_dev_r")

    rr = X[:, :, i["range_rate"]].astype(np.float32)
    add(_slope(rr), "closing_accel")

    bs, bc = X[:, :, i["brg_sin"]].astype(np.float32), X[:, :, i["brg_cos"]].astype(np.float32)
    b0, b1 = np.arctan2(bs[:, 0], bc[:, 0]), np.arctan2(bs[:, -1], bc[:, -1])
    # 방위가 변하지 않으면서 거리가 줄면 충돌 코스 (항해술 기본 원리)
    add(_wrap(b1 - b0), "bearing_drift")
    br = np.arctan2(bs[:, -RECENT], bc[:, -RECENT])
    add(_wrap(b1 - br), "bearing_drift_r")

    hs, hc = X[:, :, i["hdg_sin"]].astype(np.float32), X[:, :, i["hdg_cos"]].astype(np.float32)
    h0, h1 = np.arctan2(hs[:, 0], hc[:, 0]), np.arctan2(hs[:, -1], hc[:, -1])
    add(_wrap(h1 - h0), "hdg_drift")

    rng = X[:, :, i["rng_nm"]].astype(np.float32)
    dc = X[:, :, i["dcpa_nm"]].astype(np.float32)
    add(rng[:, -1] / (dc[:, -1] + 1e-3), "rng_over_dcpa")
    add(rng[:, -1] / (np.abs(rr[:, -1]) + 1e-3), "t_to_close")

    F = np.stack(out, 1)
    return np.concatenate([F, S.astype(np.float32)], 1), names


def static_names(spec: dict) -> list[str]:
    return [f"st_{n}" for n in spec["static_feats"]]


# ---- 데이터 ----------------------------------------------------------------

def build_cache(ds: Path, cache: Path, names: list[str], spec: dict) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    fn = None
    for n in names:
        d, out = ds / n, cache / f"{n}.npy"
        if out.exists() or not d.exists():
            continue
        t0 = time.time()
        X = np.load(d / "X.npy", mmap_mode="r")
        S = np.load(d / "S.npy")
        chunks = []
        for s in range(0, len(X), 200_000):
            F, fn = extract(np.asarray(X[s:s + 200_000]), S[s:s + 200_000],
                            spec["seq_feats"])
            chunks.append(F)
        F = np.concatenate(chunks)
        np.save(out, F)
        print(f"  {n}: {F.shape}  ({time.time() - t0:.1f}s)")
    if fn is None and not (cache / "names.json").exists():
        fn = extract(np.zeros((1, spec["T"], len(spec["seq_feats"])), np.float16),
                     np.zeros((1, len(spec["static_feats"])), np.float32),
                     spec["seq_feats"])[1]
    if fn is not None:
        (cache / "names.json").write_text(
            json.dumps(fn + static_names(spec), ensure_ascii=False))


def pair_hash(own: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """방향 무관 선박쌍 해시. md5 로 실행 간/세션 간 재현성 확보."""
    key = np.where(own < tgt, own + "|" + tgt, tgt + "|" + own)
    return np.array([int(hashlib.md5(k.encode()).hexdigest()[:8], 16) % 100
                     for k in key], dtype=np.int16)


def load_split(ds: Path, cache: Path, names: list[str], a,
               names_all: list[str] | None = None):
    """선박쌍 단위 분할.

    같은 두 선박이 평균 6회 조우하므로 시간으로 자르면 학습에서 본 쌍이
    검증에 나타나 성능이 부풀려집니다.

    approaching_only 면 tcpa_last > 0 인 샘플만 남깁니다. 나머지 55%는
    최근접점을 이미 지났거나 CPA 계산이 불가한 구간으로, CV 가 무조건
    평시를 출력하고 실제로도 91~92% 가 평시입니다(예측이 불필요).
    """
    ti = names_all.index("tcpa_min_last") if names_all else None
    Xt, Yt, Xv, Yv, Cv, Iv = [], [], [], [], [], []
    for si, n in enumerate(names):
        F = np.load(cache / f"{n}.npy")
        YC = np.load(ds / n / "YTAU.npy")    # (N,2) = [실측, 등속직진 CV]
        Y, C = YC[:, 0], YC[:, 1]
        M = pd.read_parquet(ds / n / "meta.parquet")
        h = pair_hash(M.ship_own.to_numpy(), M.ship_tgt.to_numpy())
        tr, va = h < a.valid_pct, h >= a.valid_pct
        if a.approaching_only and ti is not None:
            appr = F[:, ti] > 0
            tr, va = tr & appr, va & appr
        Xt.append(F[tr]); Yt.append(Y[tr])
        Xv.append(F[va]); Yv.append(Y[va]); Cv.append(C[va])
        rows = np.flatnonzero(va)                  # (세션인덱스, 행) — tcn Enc.idx 와 같은 규약
        Iv.append(np.stack([np.full(len(rows), si), rows], 1))
    return (np.concatenate(Xt), np.concatenate(Yt),
            np.concatenate(Xv), np.concatenate(Yv), np.concatenate(Cv),
            np.concatenate(Iv))


# ---- 임계값 ----------------------------------------------------------------

def cut(p: np.ndarray, th: np.ndarray) -> np.ndarray:
    return np.searchsorted(th, p).astype(np.int8)


def macro_f1(y: np.ndarray, g: np.ndarray) -> float:
    f = []
    for k in range(4):
        ty, tp = y == k, g == k
        n = (ty & tp).sum()
        r, pr = n / max(ty.sum(), 1), n / max(tp.sum(), 1)
        f.append(0 if r + pr == 0 else 2 * r * pr / (r + pr))
    return float(np.mean(f))


def tune(p: np.ndarray, y: np.ndarray, rounds: int = 3) -> np.ndarray:
    """좌표하강으로 3개 임계 탐색. 전수 그리드는 조합이 과함."""
    th = np.array([0.5, 1.5, 2.5])
    best = macro_f1(y, cut(p, th))
    for _ in range(rounds):
        for k in range(3):
            lo = th[k - 1] + 0.05 if k > 0 else 0.05
            hi = th[k + 1] - 0.05 if k < 2 else 2.95
            for v in np.arange(lo, hi + 1e-9, 0.05):
                t2 = th.copy(); t2[k] = v
                s = macro_f1(y, cut(p, t2))
                if s > best:
                    best, th = s, t2
    return th


# ---- 실행 ------------------------------------------------------------------

def main() -> int:
    import lightgbm as lgb

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out", default=None,
                    help="평가셋 예측 저장. 기본 preds/lgbm_<feat-set>_actual")
    ap.add_argument("--model-dir", default=None,
                    help="모델·임계·검증 원출력 저장. 기본 models/lgbm_<feat-set>_actual "
                         "(threshold.py 는 preds 디렉터리 이름으로 models/ 를 찾으므로 둘의 이름을 맞출 것)")
    ap.add_argument("--train", nargs="+", default=TRAIN)
    ap.add_argument("--eval", nargs="+", default=EVAL)
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--leaves", type=int, default=PARAMS["num_leaves"])
    ap.add_argument("--min-leaf", type=int, default=PARAMS["min_data_in_leaf"])
    ap.add_argument("--lr", type=float, default=PARAMS["learning_rate"])
    ap.add_argument("--dataset", default=None,
                    help="학습셋 디렉터리. 기본 <data-dir>/dataset_actual")
    ap.add_argument("--feat-set", choices=list(FEAT_SETS), default="B",
                    help="A 항적만 / B +제원")
    ap.add_argument("--valid-pct", type=int, default=85,
                    help="선박쌍 해시 기준 학습 비율(퍼센트)")
    ap.add_argument("--approaching-only", action="store_true",
                    help="tcpa>0 인 접근중 구간만 학습 (나머지는 추론 시 평시)")
    ap.add_argument("--cache", action="store_true", help="피처 추출만 하고 종료")
    a = ap.parse_args()

    ds = Path(a.dataset) if a.dataset else Path(a.data_dir) / "dataset_actual"
    tag = f"lgbm_{a.feat_set}_actual"
    if a.out is None:
        a.out = str(ROOT / "preds" / tag)
    if a.model_dir is None:
        a.model_dir = str(ROOT / "models" / tag)
    # 피처 캐시는 학습셋별 — 다른 학습셋의 캐시를 집어 쓰지 않도록
    cache = Path(a.data_dir) / "features" / ds.name
    spec = json.loads((ds / "spec.json").read_text())

    print("피처 추출...")
    build_cache(ds, cache, a.train + a.eval, spec)
    names = json.loads((cache / "names.json").read_text())
    if a.cache:
        return 0

    keep = keep_cols(names, FEAT_SETS[a.feat_set])
    fn = [names[k] for k in keep]

    Xt, Yt, Xv, Yv, Cv, Iv = load_split(ds, cache, a.train, a, names)
    Xt, Xv = Xt[:, keep], Xv[:, keep]
    print(f"\n피처셋 {a.feat_set}  라벨 ytau(tau)")
    print(f"학습 {Xt.shape}  검증 {Xv.shape}  피처 {len(fn)}/{len(names)}")
    print(f"라벨 분포(학습) " + "  ".join(
        f"{GRADES[g]} {100 * (Yt == g).mean():.2f}%" for g in range(4)))

    p = {**PARAMS, "num_leaves": a.leaves,
         "min_data_in_leaf": a.min_leaf, "learning_rate": a.lr}
    t0 = time.time()
    m = lgb.train(p, lgb.Dataset(Xt, Yt.astype(np.float32), feature_name=fn),
                  num_boost_round=a.rounds,
                  valid_sets=[lgb.Dataset(Xv, Yv.astype(np.float32))],
                  callbacks=[lgb.early_stopping(100, verbose=False),
                             lgb.log_evaluation(200)])
    print(f"학습 완료 {time.time() - t0:.1f}s  트리 {m.best_iteration}")

    pv = m.predict(Xv, num_iteration=m.best_iteration)
    th = tune(pv, Yv)
    gv = cut(pv, th)
    print(f"\n임계값 {np.round(th, 2)}")
    print(f"검증 정확도 {100 * (gv == Yv).mean():.2f}%   "
          f"CV {100 * (Cv == Yv).mean():.2f}%   "
          f"macroF1 {macro_f1(Yv, gv):.4f}")
    mm = Yv != Cv
    print(f"CV 불일치 구간 {mm.sum():,}건에서 "
          f"{100 * (gv[mm] == Yv[mm]).mean():.2f}%")
    # 정확도·macroF1 은 평시가 지배해 모델 비교엔 못 씁니다(evaluate.py 독스트링).
    # 여기 임계는 macroF1 기준이라 참고값이고, 운용 임계는 threshold.py --knee 로.
    al = Yv >= 1
    print(f"누락(실제 경보를 평시로) 모델 {100 * (gv[al] == 0).mean():.1f}%   "
          f"CV {100 * (Cv[al] == 0).mean():.1f}%   (macroF1 임계 기준, 참고값)")

    imp = pd.DataFrame({"feat": fn, "gain": m.feature_importance("gain")})
    imp = imp.sort_values("gain", ascending=False)
    print("\n피처 중요도 상위 20")
    print(imp.head(20).to_string(index=False))

    md = Path(a.model_dir); md.mkdir(parents=True, exist_ok=True)
    m.save_model(str(md / "model.txt"))
    # thresholds.json 은 tcn.py 와 같은 형식 — threshold.py 가 ["thresholds"][0] 을 기준 임계로 읽습니다
    (md / "thresholds.json").write_text(json.dumps(
        {"mode": "regression", "model": "lgbm", "feat_set": a.feat_set,
         "label": "ytau", "target": "grade", "tau_max": None,
         "features": fn, "best_iteration": int(m.best_iteration),
         "thresholds": [th.tolist()]}, ensure_ascii=False))
    imp.to_csv(md / "importance.csv", index=False)
    # 검증셋 원출력 — threshold.py --fit-valid 가 임계를 여기서 고릅니다(평가셋 오염 방지)
    np.savez_compressed(md / "valid_raw.npz", P=pv.astype(np.float32),
                        Y=Yv.astype(np.int8), C=Cv.astype(np.int8),
                        idx=Iv.astype(np.int32), sessions=np.array(a.train))

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for n in a.eval:
        f = cache / f"{n}.npy"
        if not f.exists():
            continue
        Fa = np.load(f)
        F = Fa[:, keep]
        pe = m.predict(F, num_iteration=m.best_iteration).astype(np.float32)
        g = cut(pe, th)
        if a.approaching_only:
            # 통과후/CPA불가 구간은 모델을 태우지 않고 평시로 둠
            g = np.where(Fa[:, names.index("tcpa_min_last")] > 0, g, 0).astype(np.int8)
        # tcn.py 와 같은 (N,1) 형식: 등급 + 자르기 전 원출력
        np.save(out / f"{n}.npy", g.astype(np.int8)[:, None])
        np.save(out / f"{n}_raw.npy", pe[:, None])
        print(f"  {n}: 예측 저장 {g.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())