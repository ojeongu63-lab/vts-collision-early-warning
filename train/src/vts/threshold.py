"""임계 재조정 — 회귀 원출력을 운용 제약에 맞춰 자릅니다.

지금 임계는 macroF1 최대화로 잡습니다(tcn.py tune). macroF1 은 오경보와
미탐을 같은 비용으로 보는데, 관제 현장은 그렇지 않습니다. 실측에서
모델 손실의 94.6% 가 과경보(평시 -> Warning/Alarm)였고, 그 결과 오경보가
시간당 8.25건 — CV(1.72건)의 4.8배였습니다.

여기서는 임계를 스윕해 트레이드오프 곡선을 그리고, 운용 제약
(예: 오경보 <= 3건/h) 아래에서 재현율이 얼마나 남는지 봅니다.

사용법
    python -m vts.threshold --pred preds/tcn_hyst_C --dataset data/dataset_hyst \
        --fit-valid --false-ratio 2.0 2.0 --save-preds preds/tcn_hyst_C_op
    python -m vts.threshold --pred preds/tcn_hyst_C --sweep --target-false 3.0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EVAL = ["session_4", "session_7", "session_11", "session_15"]
KEY = ["session", "sid", "dir"]
GRADES = ["평시", "Warning", "Alarm", "Emergency"]


def load(ds: Path, names: list[str], pred: Path):
    """원출력 + 라벨 + meta. 원출력이 없으면 알려주고 중단합니다."""
    R, Y, C, M = [], [], [], []
    for n in names:
        f = pred / f"{n}_raw.npy"
        if not f.exists():
            raise SystemExit(
                f"[error] {f} 없음.\n"
                f"        tcn.py --eval-only 로 원출력을 먼저 저장하세요.")
        R.append(np.load(f).ravel())
        yc = np.load(ds / n / "YTAU.npy")
        Y.append(yc[:, 0]); C.append(yc[:, 1])
        m = pd.read_parquet(ds / n / "meta.parquet"); m["session"] = n
        M.append(m)
    return (np.concatenate(R), np.concatenate(Y).astype(int),
            np.concatenate(C).astype(int), pd.concat(M, ignore_index=True))


def load_valid(ds: Path, ck: Path):
    """검증셋 원출력 + meta. 임계는 여기서 골라야 평가셋이 안 오염됩니다.

    valid_raw.npz 의 idx 는 (세션인덱스, 행) 이라 학습 세션의 meta 를
    같은 순서로 되짚을 수 있습니다.
    """
    f = ck / "valid_raw.npz"
    if not f.exists():
        raise SystemExit(f"[error] {f} 없음. tcn.py --eval-only 를 먼저 돌리세요.")
    z = np.load(f, allow_pickle=False)
    idx, names = z["idx"], [str(s) for s in z["sessions"]]
    M = []
    for si, n in enumerate(names):
        rows = idx[idx[:, 0] == si, 1]
        m = pd.read_parquet(ds / n / "meta.parquet").iloc[rows].copy()
        m["session"] = n
        M.append(m)
    meta = pd.concat(M, ignore_index=True)
    # Enc.idx 는 세션 순으로 쌓이므로 P/Y 도 같은 순서입니다
    return (z["P"].ravel(), z["Y"].ravel().astype(int),
            z["C"].ravel().astype(int), meta)


def episode_stats(meta: pd.DataFrame, y: np.ndarray, p: np.ndarray,
                  lvl: int, gap_sec: int = 180) -> dict:
    """예측 경보 이벤트 수와 오경보 수.

    evaluate.py alarm_rate 와 같은 정의입니다 — 예측 경보 구간 [t0,t1] 안에
    실제 경보 프레임이 하나라도 있으면 참 경보. 다만 구간마다 전체를 훑는
    대신 merge 로 한 번에 판정해, 임계 스윕에 쓸 만큼 빠릅니다.
    """
    d = meta.assign(pf=p >= lvl).sort_values(KEY + ["ep"])
    dp = d[d.pf]
    if len(dp) == 0:
        return {"pred": 0, "false": 0, "true": 0}
    gd = dp.groupby(KEY).ep.diff()
    dp = dp.assign(ev=(gd.isna() | (gd > gap_sec)).cumsum())
    ep = dp.groupby("ev").agg(session=("session", "first"), sid=("sid", "first"),
                              dir=("dir", "first"),
                              t0=("ep", "min"), t1=("ep", "max")).reset_index()

    # 실제 경보 프레임을 구간에 붙여 참/거짓 판정
    tv = meta.loc[y >= lvl, KEY + ["ep"]]
    j = ep.merge(tv, on=KEY, how="left")
    hit = j[(j.ep >= j.t0) & (j.ep <= j.t1)].ev.unique()

    # 실제 이벤트 수 (임계와 무관, 분모용)
    dt = meta.assign(tf=y >= lvl).sort_values(KEY + ["ep"])
    dt = dt[dt.tf]
    gt = dt.groupby(KEY).ep.diff()
    n_true = int((gt.isna() | (gt > gap_sec)).sum())
    return {"pred": len(ep), "false": len(ep) - len(hit), "true": n_true}


def warn_lead_rate(meta: pd.DataFrame, p: np.ndarray) -> float:
    """Alarm 이 뜬 조우 중 그 전에 Warning 이 있었던 비율."""
    d = meta.assign(p=p).sort_values(KEY + ["ep"])
    first_al = d[d.p >= 2].groupby(KEY, sort=False).ep.min()
    if len(first_al) == 0:
        return float("nan")
    w = d[d.p == 1].groupby(KEY, sort=False).ep.min()
    j = pd.concat([first_al.rename("al"), w.rename("wn")], axis=1)
    j = j[j.al.notna()]
    return float((j.wn.notna() & (j.wn < j.al)).mean())


def metrics(y: np.ndarray, g: np.ndarray) -> dict:
    out = {}
    for k in (1, 2, 3):
        ty, tp = y == k, g == k
        n = (ty & tp).sum()
        r = n / max(ty.sum(), 1)
        pr = n / max(tp.sum(), 1)
        out[f"r{k}"], out[f"p{k}"] = r, pr
        out[f"f{k}"] = 0.0 if r + pr == 0 else 2 * r * pr / (r + pr)
    ty, tp = y == 0, g == 0
    n = (ty & tp).sum()
    r, pr = n / max(ty.sum(), 1), n / max(tp.sum(), 1)
    out["f0"] = 0.0 if r + pr == 0 else 2 * r * pr / (r + pr)
    out["acc"] = float((y == g).mean())
    out["mF1"] = float(np.mean([out[f"f{k}"] for k in range(4)]))
    out["mF1_noE"] = float(np.mean([out[f"f{k}"] for k in range(3)]))
    # 등급을 틀리는 것과 놓치는 것은 다릅니다. 실제 경보인데 평시로 낸
    # 프레임이 진짜 누락이고, 등급만 어긋난 건 화면에 뜨긴 뜹니다.
    al = y > 0
    out["누락"] = float((al & (g == 0)).sum() / max(al.sum(), 1))
    # Alarm 이상을 놓쳤을 때 Warning 으로라도 잡았는지
    hi = y >= 2
    out["A잡음"] = float((hi & (g >= 1)).sum() / max(hi.sum(), 1))
    return out


def hours(meta: pd.DataFrame) -> float:
    return float(meta.groupby("session").ep.agg(
        lambda e: e.max() - e.min()).sum()) / 3600.0


def evaluate_th(r, y, meta, th, hrs) -> dict:
    g = np.searchsorted(th, r).astype(np.int8)
    m = metrics(y, g)
    e2 = episode_stats(meta, y, g, 2)
    e1 = episode_stats(meta, y, g, 1)
    m["오경보2/h"] = e2["false"] / hrs
    m["경보2/h"] = e2["pred"] / hrs
    m["오경보1/h"] = e1["false"] / hrs
    m["경보1/h"] = e1["pred"] / hrs
    m["선행률"] = warn_lead_rate(meta, g)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--dataset", default=None,
                    help="학습셋 디렉터리. 기본 <data-dir>/dataset")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--sessions", nargs="+", default=EVAL)
    ap.add_argument("--base-th", type=float, nargs=3, default=None,
                    help="기준 임계. 생략하면 <pred>/../models 의 값을 찾습니다")
    ap.add_argument("--sweep-w", type=float, nargs=3,
                    default=[0.25, 1.30, 0.15], metavar=("LO", "HI", "STEP"),
                    help="Warning 경계 스윕 범위")
    ap.add_argument("--sweep-a", type=float, nargs="+", default=None,
                    help="Alarm 경계도 함께 스윕할 값들")
    ap.add_argument("--target-false", type=float, default=None,
                    help="오경보(Alarm 이상) 목표 건수/h. 그 이하 중 재현율 최대")
    ap.add_argument("--target-false1", type=float, default=None,
                    help="Warning 이상 오경보 목표 건수/h. 함께 걸면 2D 제약")
    ap.add_argument("--false-ratio", type=float, nargs="+", default=None,
                    metavar="R",
                    help="오경보를 CV 의 R 배 이하로. 검증셋은 선박쌍 15%% 만 "
                         "담고 있어 절대 건수가 평가셋과 다릅니다 — CV 를 "
                         "기준자로 쓰면 스케일이 상쇄됩니다. "
                         "값 2개면 (Alarm, Warning) 각각")
    ap.add_argument("--fit-valid", action="store_true",
                    help="검증셋에서 임계를 고르고 평가셋으로 확인합니다")
    ap.add_argument("--save-preds", default=None, metavar="DIR",
                    help="신규 임계로 자른 등급을 DIR 에 저장 (evaluate.py 용)")
    a = ap.parse_args()

    ds = Path(a.dataset) if a.dataset else Path(a.data_dir) / "dataset"
    ckd = ROOT / "models" / Path(a.pred).name
    if a.fit_valid:
        r, y, cv, meta = load_valid(ds, ckd)
        print("[임계 선택: 검증셋]")
    else:
        r, y, cv, meta = load(ds, a.sessions, Path(a.pred))
    hrs = hours(meta)

    th0 = a.base_th
    if th0 is None:
        ckd = ROOT / "models" / Path(a.pred).name
        f = ckd / "thresholds.json"
        th0 = (json.loads(f.read_text())["thresholds"][0]
               if f.exists() else [0.5, 1.5, 2.5])
    th0 = np.asarray(th0, dtype=float)

    print(f"샘플 {len(y):,}   관측 {hrs:.1f}h   기준임계 {np.round(th0, 2)}")
    base = evaluate_th(r, y, meta, th0, hrs)
    cvm = metrics(y, cv)
    cvf2 = episode_stats(meta, y, cv, 2)["false"] / hrs
    cvf1 = episode_stats(meta, y, cv, 1)["false"] / hrs
    print(f"\nCV 베이스라인   정확도 {100*cvm['acc']:.2f}%  "
          f"W재현 {100*cvm['r1']:.1f}%  A재현 {100*cvm['r2']:.1f}%  "
          f"오경보2 {cvf2:.2f}/h  오경보1 {cvf1:.2f}/h")

    print(f"\n  누락 = 실제 경보(W이상)인데 평시로 낸 비율   "
          f"A잡음 = 실제 Alarm이상을 최소 Warning으로라도 띄운 비율")
    hdr = (f"{'W임계':>6}{'A임계':>6} | {'정확도':>8}{'mF1(E제외)':>11} | "
           f"{'W재현':>7}{'A재현':>7}{'A정밀':>7}{'누락':>7}{'A잡음':>7} | "
           f"{'경보2/h':>8}{'오경보2/h':>10}{'오경보1/h':>10}{'선행률':>7}")
    print(f"\n{hdr}\n{'-' * len(hdr)}")

    ws = np.arange(a.sweep_w[0], a.sweep_w[1] + 1e-9, a.sweep_w[2])
    as_ = a.sweep_a if a.sweep_a else [th0[1]]
    rows = []
    for av in as_:
        for w in ws:
            if w >= av:
                continue
            th = np.array([w, av, th0[2]])
            m = evaluate_th(r, y, meta, th, hrs)
            m["th"] = th
            rows.append(m)
            mark = " <-기준" if np.allclose(th, th0) else ""
            print(f"{w:>6.2f}{av:>6.2f} | {100*m['acc']:>7.2f}%{m['mF1_noE']:>11.4f} | "
                  f"{100*m['r1']:>6.1f}%{100*m['r2']:>6.1f}%{100*m['p2']:>6.1f}%"
                  f"{100*m['누락']:>6.1f}%{100*m['A잡음']:>6.1f}% | "
                  f"{m['경보2/h']:>8.2f}{m['오경보2/h']:>10.2f}"
                  f"{m['오경보1/h']:>10.2f}{m['선행률']:>7.3f}{mark}")

    if a.target_false is None and a.target_false1 is None and a.false_ratio is None:
        return 0

    ok, lab = rows, []
    if a.false_ratio is not None:
        r2 = a.false_ratio[0]
        ok = [m for m in ok if m["오경보2/h"] <= r2 * cvf2]
        lab.append(f"Alarm오경보<=CV의{r2}배({r2 * cvf2:.2f}/h)")
        if len(a.false_ratio) > 1:
            r1 = a.false_ratio[1]
            ok = [m for m in ok if m["오경보1/h"] <= r1 * cvf1]
            lab.append(f"Warning오경보<=CV의{r1}배({r1 * cvf1:.2f}/h)")
    if a.target_false is not None:
        ok = [m for m in ok if m["오경보2/h"] <= a.target_false]
        lab.append(f"Alarm오경보<={a.target_false}/h")
    if a.target_false1 is not None:
        ok = [m for m in ok if m["오경보1/h"] <= a.target_false1]
        lab.append(f"Warning오경보<={a.target_false1}/h")
    if not ok:
        print(f"\n[!] {' & '.join(lab)} 를 만족하는 점이 스윕 범위에 없습니다")
        return 0

    # 제약 안에서는 놓치지 않는 쪽이 우선입니다. 누락은 화면에 아예 안 뜨는
    # 프레임이고, 등급이 한 칸 어긋나는 것과는 무게가 다릅니다.
    b = min(ok, key=lambda m: (m["누락"], -m["r1"] - m["r2"]))
    print(f"\n{' & '.join(lab)} 제약 최적: 임계 {np.round(b['th'], 2)}")
    print(f"  W재현 {100*b['r1']:.1f}% (기준 {100*base['r1']:.1f}%)   "
          f"A재현 {100*b['r2']:.1f}% (기준 {100*base['r2']:.1f}%)   "
          f"누락 {100*b['누락']:.1f}% (기준 {100*base['누락']:.1f}%)   "
          f"오경보2 {b['오경보2/h']:.2f}/h (기준 {base['오경보2/h']:.2f}/h)")

    if a.fit_valid:
        # 검증셋에서 고른 임계를 평가셋에 그대로 적용 — 이게 정직한 수치입니다
        re_, ye, cve, me = load(ds, a.sessions, Path(a.pred))
        he = hours(me)
        t_new, t_old = evaluate_th(re_, ye, me, b["th"], he), \
                       evaluate_th(re_, ye, me, th0, he)
        print(f"\n--- 평가셋 확인 ({len(ye):,} 샘플, {he:.1f}h) ---")
        print(f"{'':10}{'정확도':>9}{'W재현':>8}{'A재현':>8}{'A정밀':>8}"
              f"{'누락':>8}{'오경보2/h':>11}{'오경보1/h':>11}{'선행률':>8}")
        for nm, m in (("기존임계", t_old), ("신규임계", t_new)):
            print(f"{nm:<10}{100*m['acc']:>8.2f}%{100*m['r1']:>7.1f}%"
                  f"{100*m['r2']:>7.1f}%{100*m['p2']:>7.1f}%{100*m['누락']:>7.1f}%"
                  f"{m['오경보2/h']:>11.2f}{m['오경보1/h']:>11.2f}{m['선행률']:>8.3f}")
        (ckd / "thresholds_op.json").write_text(json.dumps(
            {"thresholds": b["th"].tolist(), "fit_on": "valid",
             "constraint": lab}, ensure_ascii=False))
        print(f"  저장: {ckd / 'thresholds_op.json'}")

        if a.save_preds:
            # 신규 임계로 등급을 다시 잘라 저장 — evaluate.py 로 13지표 전체를
            # 볼 수 있게 합니다. 원본은 건드리지 않고 별도 디렉터리로.
            out = Path(a.save_preds); out.mkdir(parents=True, exist_ok=True)
            for n in a.sessions:
                raw = np.load(Path(a.pred) / f"{n}_raw.npy").ravel()
                g = np.searchsorted(b["th"], raw).astype(np.int8)
                np.save(out / f"{n}.npy", g[:, None])
            print(f"  예측 저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
