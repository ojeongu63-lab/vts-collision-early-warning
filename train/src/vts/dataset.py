"""VTS 학습셋 구축 — 라벨 parquet -> 시퀀스 memmap.

각 기준시각 t 마다 [t-k, t] 구간을 입력 시퀀스로 잘라냅니다.
t 이후 정보는 라벨에만 쓰이고 입력에는 절대 들어가지 않습니다.

무방향 저장(ship_a < ship_b)을 자선/타선 순서쌍 2행으로 펼칩니다.
DCPA/TCPA는 대칭이지만 방위·헤딩·조우유형은 비대칭이므로,
같은 조우라도 두 선박이 보는 상황이 다릅니다.

TCPA는 클리핑 없는 원본(tcpa_raw)을 씁니다. 세션반경 6nm 와
REL_SPEED_MIN 1m/s 가 상한을 약 185분으로 이미 물리적으로 제한하므로
발산하지 않습니다(실측 최대 184분, p999 = 140~146분).
30분 클리핑은 샘플의 14~17%를 눌러 tcpa_slope_dev 피처를 무력화시킵니다.

출력 (세션별)
    X.npy      (N, T, F) float16   시퀀스
    S.npy      (N, S)    float32   정적 피처
    Y.npy      (N, H)    int8      라벨
    CV.npy     (N, H)    int8      CV 베이스라인
    meta.parquet                   sid/선박/시각/방향
    spec.json                      피처명·설정

사용법
    python -m vts.dataset
    python -m vts.dataset session_2 --k 10 --stride 60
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

ROOT = Path(__file__).resolve().parents[2]

GRID_SEC = 10
K_MIN = 10          # 입력 길이(분)
STRIDE_SEC = 60     # 기준시각 간격. 10초로 뽑으면 인접 샘플이 59/60 중복
HORIZONS = [3, 5, 10, 15]
MIN_FILL = 0.8      # 윈도우 내 실제 프레임 비율 하한

# tcpa_min 이라는 이름은 유지하되 값은 클리핑 전 원본을 담습니다.
# 이름을 바꾸면 lgbm/tcn/explore/evaluate 가 모두 참조하므로 그대로 둡니다.
SEQ_FEATS = [
    "rng_nm", "dcpa_nm", "tcpa_min", "range_rate", "rel_speed",
    "brg_sin", "brg_cos", "hdg_sin", "hdg_cos",
    "sog_own", "sog_tgt", "cog_own_sin", "cog_own_cos",
    "interp_own", "interp_tgt", "gap_max", "tcpa_valid", "present",
    # SV10 3.3.2 충돌위험도. 물리 공식 산출값이라 cv_h* 와 성격이 같으므로
    # 학습 시 ablation 으로 기여를 확인해야 합니다(재생성 없이 열 선택으로).
    "sv10_own", "sv10_tgt",
]
STATIC_FEATS = [
    "ecm_NA", "ecm_SF", "ecm_OT", "ecm_CR", "ecm_HO", "ecm_AM",
    "bsec", "hsec", "cv_h3", "cv_h5", "cv_h10", "cv_h15",
    # 선박 제원. 라벨 임계에는 넣지 않습니다 — 실측상 Ds 비례 임계는 소형선
    # 위험을 놓쳐 손실이 7배였습니다. 피처로 두면 모델이 스스로 반영합니다.
    "loa_own", "loa_tgt", "lb_own", "lb_tgt",
]

# 길이는 2~317m 로 두 자릿수 차이가 나고 소형에 쏠려 있어(중앙 51m) 선형
# 스케일이면 대부분 0 근처에 뭉칩니다. log1p(317)=5.76 이라 6 으로 나눕니다.
LOA_LOG_SCALE = 6.0
LB_SCALE = 10.0     # 길이/너비. 예인선 3, 어선 4~5, 컨테이너선 7 → 0.3~0.7


def load_sql(lab: str, grid: str, risk: str | None, specs: str | None) -> str:
    """라벨에 양쪽 선박 상태(sog/cog)·위험도·제원을 붙여 sid/시각 순으로.

    risk / specs 는 LEFT JOIN 입니다. 길이를 모르는 선박(v2.1 의 13%)도
    학습에서 빼지 않고 해당 피처만 0 으로 둡니다 — 제외하면 소형선 위험
    상황이 통째로 사라집니다.
    """
    rsel = ("r.risk_a, r.risk_b" if risk else "NULL::FLOAT AS risk_a, NULL::FLOAT AS risk_b")
    rjoin = (f"LEFT JOIN read_parquet('{risk}') r ON r.sid = l.sid AND r.t = l.t"
             if risk else "")
    ssel = ("sa.loa AS loa_a, sa.beam AS beam_a, sb.loa AS loa_b, sb.beam AS beam_b"
            if specs else
            "NULL::DOUBLE AS loa_a, NULL::DOUBLE AS beam_a, "
            "NULL::DOUBLE AS loa_b, NULL::DOUBLE AS beam_b")
    sjoin = (f"LEFT JOIN read_parquet('{specs}') sa ON sa.ship_code = l.ship_a\n"
             f"LEFT JOIN read_parquet('{specs}') sb ON sb.ship_code = l.ship_b"
             if specs else "")
    return f"""
SELECT l.sid, l.ship_a, l.ship_b, epoch(l.t)::BIGINT AS ep,
       l.rng_nm, l.dcpa_nm, l.tcpa_raw, l.range_rate, l.rel_speed,
       l.tcpa_valid, l.brg_rel_ab, l.hdg_rel_ab, l.brg_rel_ba, l.hdg_rel_ba,
       l.bsec_ab, l.hsec_ab, l.ecm_ab, l.bsec_ba, l.hsec_ba, l.ecm_ba,
       l.interp_a, l.interp_b, l.gap_max,
       l.y_h3, l.y_h5, l.y_h10, l.y_h15,
       l.cv_h3, l.cv_h5, l.cv_h10, l.cv_h15,
       l.y_tau, l.tau_min, l.cv_ytau, l.cv_tau,
       l.hist_sec, l.future_sec,
       ga.sog AS sog_a, ga.cog AS cog_a,
       gb.sog AS sog_b, gb.cog AS cog_b,
       {rsel},
       {ssel}
FROM read_parquet('{lab}') l
JOIN read_parquet('{grid}') ga ON ga.SHIP_CODE = l.ship_a AND ga.t = l.t
JOIN read_parquet('{grid}') gb ON gb.SHIP_CODE = l.ship_b AND gb.t = l.t
{rjoin}
{sjoin}
ORDER BY l.sid, ep
"""


def build_seq(d: pd.DataFrame, own_is_a: bool, T: int) -> np.ndarray:
    """한 sid의 프레임을 (T_full, F) 배열로. 방향에 따라 컬럼을 바꿔 채움."""
    n = len(d)
    out = np.zeros((n, len(SEQ_FEATS)), dtype=np.float32)
    brg = d["brg_rel_ab"] if own_is_a else d["brg_rel_ba"]
    hdg = d["hdg_rel_ab"] if own_is_a else d["hdg_rel_ba"]
    so = d["sog_a"] if own_is_a else d["sog_b"]
    st = d["sog_b"] if own_is_a else d["sog_a"]
    co = d["cog_a"] if own_is_a else d["cog_b"]
    io = d["interp_a"] if own_is_a else d["interp_b"]
    it = d["interp_b"] if own_is_a else d["interp_a"]
    ro = d["risk_a"] if own_is_a else d["risk_b"]
    rt = d["risk_b"] if own_is_a else d["risk_a"]

    br, hr, cr = np.radians(brg), np.radians(hdg), np.radians(co)
    cols = {
        "rng_nm": d["rng_nm"], "dcpa_nm": d["dcpa_nm"],
        "tcpa_min": d["tcpa_raw"],          # 클리핑 없는 원본
        "range_rate": d["range_rate"], "rel_speed": d["rel_speed"],
        "brg_sin": np.sin(br), "brg_cos": np.cos(br),
        "hdg_sin": np.sin(hr), "hdg_cos": np.cos(hr),
        "sog_own": so, "sog_tgt": st,
        "cog_own_sin": np.sin(cr), "cog_own_cos": np.cos(cr),
        "interp_own": io.astype(np.float32), "interp_tgt": it.astype(np.float32),
        "gap_max": d["gap_max"], "tcpa_valid": d["tcpa_valid"].astype(np.float32),
        "present": 1.0,
        # 길이 미상이면 NULL — 0 으로 두면 "위험도 0"(= 안전)과 구분되지 않지만,
        # 실제로 위험도 0 은 나올 수 없어(공식상 하한이 0 초과) 구분됩니다.
        "sv10_own": ro.fillna(0.0), "sv10_tgt": rt.fillna(0.0),
    }
    for i, k in enumerate(SEQ_FEATS):
        out[:, i] = np.asarray(cols[k], dtype=np.float32)
    return out


def process_sid(d: pd.DataFrame, own_is_a: bool, a) -> tuple | None:
    """한 sid에서 기준시각을 stride 간격으로 뽑아 윈도우 생성."""
    T = a.k * 60 // GRID_SEC
    ep = d["ep"].to_numpy()
    idx = (ep - ep[0]) // GRID_SEC          # 10초 격자 인덱스
    full = int(idx[-1]) + 1
    if full < T:
        return None

    # 결측 격자를 0으로 둔 완전 배열 (present=0 이 마스크 역할)
    raw = build_seq(d, own_is_a, T)
    buf = np.zeros((full, len(SEQ_FEATS)), dtype=np.float32)
    buf[idx] = raw

    # 기준시각 후보: 이력 k분 + 라벨 지평 확보
    need_future = max(a.horizons) * 60
    ok = (d["hist_sec"].to_numpy() >= a.k * 60) & \
         (d["future_sec"].to_numpy() >= need_future)
    step = a.stride // GRID_SEC
    sel = np.flatnonzero(ok)
    if len(sel) == 0:
        return None
    sel = sel[(idx[sel] - idx[sel][0]) % step == 0]
    sel = sel[idx[sel] >= T - 1]
    if len(sel) == 0:
        return None

    pos = idx[sel]
    win = np.stack([buf[p - T + 1: p + 1] for p in pos])       # (n, T, F)
    fill = win[:, :, SEQ_FEATS.index("present")].mean(axis=1)
    keep = fill >= a.min_fill
    if not keep.any():
        return None
    win, sel = win[keep], sel[keep]

    dd = d.iloc[sel]
    ecm = (dd["ecm_ab"] if own_is_a else dd["ecm_ba"]).to_numpy()
    bs = (dd["bsec_ab"] if own_is_a else dd["bsec_ba"]).to_numpy()
    hs = (dd["hsec_ab"] if own_is_a else dd["hsec_ba"]).to_numpy()
    st = np.zeros((len(dd), len(STATIC_FEATS)), dtype=np.float32)
    st[np.arange(len(dd)), ecm] = 1.0                           # ecm one-hot
    st[:, 6] = bs / 8.0
    st[:, 7] = hs / 7.0
    for i, h in enumerate(a.horizons):
        st[:, 8 + i] = dd[f"cv_h{h}"].to_numpy()

    # 제원 — 결측(v2.1 의 13%)은 0. log1p(0)=0 이라 실측 최솟값(2m → 0.18)과
    # 겹치지 않아 모델이 결측을 구분할 수 있습니다.
    n0 = 8 + len(a.horizons)
    lo = (dd["loa_a"] if own_is_a else dd["loa_b"]).to_numpy(dtype=np.float64)
    lt = (dd["loa_b"] if own_is_a else dd["loa_a"]).to_numpy(dtype=np.float64)
    bo = (dd["beam_a"] if own_is_a else dd["beam_b"]).to_numpy(dtype=np.float64)
    bt = (dd["beam_b"] if own_is_a else dd["beam_a"]).to_numpy(dtype=np.float64)
    st[:, n0] = np.nan_to_num(np.log1p(lo) / LOA_LOG_SCALE)
    st[:, n0 + 1] = np.nan_to_num(np.log1p(lt) / LOA_LOG_SCALE)
    with np.errstate(divide="ignore", invalid="ignore"):
        st[:, n0 + 2] = np.nan_to_num(lo / bo / LB_SCALE, posinf=0.0)
        st[:, n0 + 3] = np.nan_to_num(lt / bt / LB_SCALE, posinf=0.0)

    y = np.stack([dd[f"y_h{h}"].to_numpy() for h in a.horizons], 1).astype(np.int8)
    cv = np.stack([dd[f"cv_h{h}"].to_numpy() for h in a.horizons], 1).astype(np.int8)
    # 등급 라벨과 CV 등급을 (N,2) 로 묶습니다 — Y/CV 와 형태를 맞춰
    # evaluate.py 가 같은 방식으로 읽을 수 있게.
    ytau = np.stack([dd["y_tau"].to_numpy(), dd["cv_ytau"].to_numpy()],
                    1).astype(np.int8)
    # 미진입은 NULL → -1. 회귀로 쓸 때 마스크가 필요합니다.
    tv = dd["tau_min"].to_numpy(dtype=np.float64)
    tc = dd["cv_tau"].to_numpy(dtype=np.float64)
    tau = np.stack([np.where(np.isnan(tv), -1.0, tv),
                    np.where(np.isnan(tc), -1.0, tc)], 1).astype(np.float32)
    meta = pd.DataFrame({
        "sid": dd["sid"].to_numpy(),
        "ship_own": (dd["ship_a"] if own_is_a else dd["ship_b"]).to_numpy(),
        "ship_tgt": (dd["ship_b"] if own_is_a else dd["ship_a"]).to_numpy(),
        "ep": dd["ep"].to_numpy(),
        "dir": np.int8(0 if own_is_a else 1),
    })
    return win.astype(np.float16), st, y, cv, ytau, tau, meta


def run_session(con, name: str, in_dir: Path, grid_dir: Path,
                out_dir: Path, a) -> dict | None:
    lab = in_dir / name / f"{name}_labels.parquet"
    grid = grid_dir / name / "*.parquet"
    if not lab.exists():
        return None
    t0 = time.time()

    risk = Path(a.risk_dir) / name / f"{name}_risk.parquet"
    specs = Path(a.specs)
    df = con.sql(load_sql(str(lab), str(grid),
                          str(risk) if risk.exists() else None,
                          str(specs) if specs.exists() else None)).df()
    if len(df) == 0:
        return None

    # 제원 결측은 v2.1 세션에만 몰려 있어(v1.7 0% / v2.1 12~36%) 무작위가
    # 아닙니다. 섞어서 학습하면 loa=0 이 "이 샘플은 2024년 9월 이후"라는
    # 신호가 되어, 제원의 기여와 시기의 기여를 분리할 수 없습니다.
    # loa 는 선박 속성이라 sid 안에서 일정하므로 조우가 중간에 잘리지 않습니다.
    n_all = len(df)
    if not a.allow_missing_specs:
        df = df[df["loa_a"].notna() & df["loa_b"].notna()]
        if len(df) == 0:
            print(f"  {name}: 제원 확보 조우 없음")
            return None

    Xs, Ss, Ys, Cs, Ts, Us, Ms = [], [], [], [], [], [], []
    for _, d in df.groupby("sid", sort=False):
        for own_is_a in (True, False):
            r = process_sid(d, own_is_a, a)
            if r:
                Xs.append(r[0]); Ss.append(r[1]); Ys.append(r[2]); Cs.append(r[3])
                Ts.append(r[4]); Us.append(r[5]); Ms.append(r[6])
    if not Xs:
        print(f"  {name}: 샘플 없음")
        return None

    X = np.concatenate(Xs); S = np.concatenate(Ss)
    Y = np.concatenate(Ys); C = np.concatenate(Cs)
    YT = np.concatenate(Ts); TAU = np.concatenate(Us)
    M = pd.concat(Ms, ignore_index=True)

    dst = out_dir / name
    dst.mkdir(parents=True, exist_ok=True)
    for nm, arr in (("X", X), ("S", S), ("Y", Y), ("CV", C),
                    ("YTAU", YT), ("TAU", TAU)):
        np.lib.format.open_memmap(dst / f"{nm}.npy", mode="w+",
                                  dtype=arr.dtype, shape=arr.shape)[:] = arr
    M.to_parquet(dst / "meta.parquet", index=False)

    sec = round(time.time() - t0, 1)
    ti = SEQ_FEATS.index("tcpa_min")
    tv = X[:, -1, ti].astype(np.float32)
    dist = {h: np.bincount(Y[:, i], minlength=4) / len(Y) * 100
            for i, h in enumerate(a.horizons)}
    print(f"\n{'=' * 74}\n  {name}   ({sec}s)\n{'=' * 74}")
    print(f"  샘플 {len(X):,}   시퀀스 {X.shape[1]}x{X.shape[2]}   "
          f"{X.nbytes / 1e9:.2f}GB")
    print(f"  TCPA(원본)  max {tv.max():.0f}분  p99 {np.percentile(tv, 99):.0f}분  "
          f"30분초과 {100 * (tv > 30).mean():.1f}%")
    for h in a.horizons:
        p = dist[h]
        acc = (Y[:, a.horizons.index(h)] == C[:, a.horizons.index(h)]).mean() * 100
        print(f"  H={h:>2}  평시 {p[0]:5.2f}%  W {p[1]:5.2f}%  A {p[2]:5.2f}%  "
              f"E {p[3]:5.2f}%   CV일치 {acc:5.2f}%")

    pt = np.bincount(YT[:, 0], minlength=4) / len(YT) * 100
    lo_i = STATIC_FEATS.index("loa_own")
    ent = TAU[:, 0] >= 0
    print(f"  tau   평시 {pt[0]:5.2f}%  W {pt[1]:5.2f}%  A {pt[2]:5.2f}%  "
          f"E {pt[3]:5.2f}%   진입 {100 * ent.mean():5.2f}%  "
          f"중앙 {np.median(TAU[ent, 0]) if ent.any() else -1:.1f}분")
    both = ent & (TAU[:, 1] >= 0)
    print(f"  CV    등급일치 {100 * (YT[:, 0] == YT[:, 1]).mean():5.2f}%   "
          f"경보재현 {100 * ((YT[:, 0] > 0) & (YT[:, 1] > 0)).sum() / max((YT[:, 0] > 0).sum(), 1):5.2f}%   "
          f"|오차| 중앙 {np.median(np.abs(TAU[both, 1] - TAU[both, 0])) if both.any() else -1:.2f}분")
    print(f"  제원   프레임 {n_all:,} -> {len(df):,} "
          f"(제원미상 {100 * (1 - len(df) / n_all):.1f}% 제외)   "
          f"샘플 loa 결측 {100 * (S[:, lo_i] == 0).mean():.1f}%")
    return {"session": name, "n": len(X), "sec": sec}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("sessions", nargs="*")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--out-dir", default=None, help="기본: <data-dir>/dataset")
    p.add_argument("--k", type=int, default=K_MIN, help="입력 길이(분)")
    p.add_argument("--stride", type=int, default=STRIDE_SEC, help="기준시각 간격(초)")
    p.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    p.add_argument("--min-fill", type=float, default=MIN_FILL)
    p.add_argument("--risk-dir", default=None, help="기본: <data-dir>/risk")
    p.add_argument("--specs", default=None,
                   help="기본: <data-dir>/static/ship_specs.parquet")
    p.add_argument("--allow-missing-specs", action="store_true",
                   help="제원 미상 선박이 낀 조우도 포함 (기본: 제외)")
    p.add_argument("--memory", default="32GB")
    a = p.parse_args()

    data_dir = Path(a.data_dir)
    in_dir, grid_dir = data_dir / "labels", data_dir / "grid"
    out_dir = Path(a.out_dir) if a.out_dir else data_dir / "dataset"
    if a.risk_dir is None:
        a.risk_dir = str(data_dir / "risk")
    if a.specs is None:
        a.specs = str(data_dir / "static" / "ship_specs.parquet")
    if not in_dir.exists():
        print(f"[error] {in_dir} 없음. label 먼저 실행하세요.", file=sys.stderr)
        return 1
    if not Path(a.specs).exists():
        print(f"[warn] {a.specs} 없음 — 제원 피처가 0 으로 채워집니다",
              file=sys.stderr)

    names = a.sessions or sorted(d.name for d in in_dir.iterdir() if d.is_dir())
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{a.memory}'")
    con.execute("SET preserve_insertion_order=false")

    print(f"k={a.k}분({a.k * 60 // GRID_SEC}스텝)  stride={a.stride}초  "
          f"H={a.horizons}  min_fill={a.min_fill}  TCPA=원본(클리핑 없음)")

    tot = 0
    for n in names:
        try:
            r = run_session(con, n, in_dir, grid_dir, out_dir, a)
            if r:
                tot += r["n"]
        except Exception as e:  # noqa: BLE001
            print(f"[error] {n}: {e}", file=sys.stderr)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "spec.json").write_text(json.dumps({
        "grid_sec": GRID_SEC, "k_min": a.k, "T": a.k * 60 // GRID_SEC,
        "stride_sec": a.stride, "horizons": a.horizons, "min_fill": a.min_fill,
        "seq_feats": SEQ_FEATS, "static_feats": STATIC_FEATS,
        "grades": ["평시", "Warning", "Alarm", "Emergency"],
        "tcpa_source": "tcpa_raw (clipping removed)",
        "labels": {
            "Y": "구간최대 (N,H) — [t, t+H] 최대 등급",
            "CV": "등속직진 베이스라인 (N,H)",
            "YTAU": "도달시간 등급 (N,2) — [모델용, 등속직진 CV]",
            "TAU": "진입까지 남은 시간(분) (N,2) — [실측, CV]. 미진입 = -1",
        },
        "loa_log_scale": LOA_LOG_SCALE, "lb_scale": LB_SCALE,
        "specs_src": a.specs, "risk_dir": a.risk_dir,
        "require_specs": not a.allow_missing_specs,
    }, ensure_ascii=False, indent=2))
    print(f"\n{'=' * 74}\n  합계 {tot:,} 샘플\n{'=' * 74}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())