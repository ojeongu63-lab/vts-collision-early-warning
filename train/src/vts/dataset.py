"""VTS 학습셋 구축 — 실제 근접 사건 라벨 parquet -> 시퀀스 memmap.

각 기준시각 t 마다 [t-k, t] 구간을 입력 시퀀스로 잘라냅니다.
t 이후 정보는 라벨에만 쓰이고 입력에는 절대 들어가지 않습니다.

무방향 저장(ship_a < ship_b)을 자선/타선 순서쌍 2행으로 펼칩니다.
DCPA/TCPA는 대칭이지만 방위·헤딩·조우유형은 비대칭이므로,
같은 조우라도 두 선박이 보는 상황이 다릅니다.

TCPA는 클리핑 없는 원본(tcpa_raw)을 씁니다. 세션반경 6nm 와
REL_SPEED_MIN 1m/s 가 상한을 약 185분으로 이미 물리적으로 제한하므로
발산하지 않습니다(실측 최대 184분, p999 = 140~146분).
30분 클리핑은 샘플의 14~17%를 눌러 tcpa_slope_dev 피처를 무력화시킵니다.

라벨은 `label.py`(실제 근접 사건) 산출물만 받습니다 — 라벨 디렉터리의 spec.json
이 label_mode=actual 이어야 하고 프레임 열 y_tau / tau_min / cv_ytau / cv_tau /
mask_reason 이 있어야 합니다. 다른 라벨이면 중단합니다(대체 없음).

표본 규칙
    마스크(y_tau = -1: 범위 밖·중복·동행·육지·같이 출항·접현)는 표본이 아닙니다.
    경보(W/A/E)는 사후에 확정된 값이라 미래 길이 조건이 없습니다.
    평시(y_tau = 0)는 앞으로 warn_max(15분) 동안 세션이 이어져 사건이 없음이
    확인된 프레임만 — 사건 직전인데 세션이 끊겨 평시로 남은 프레임을 뺍니다.

출력 (세션별)
    X.npy      (N, T, F) float16   시퀀스
    S.npy      (N, S)    float32   정적 피처
    YTAU.npy   (N, 2)    int8      등급 [라벨 y_tau, 등속 투영 CV cv_ytau]
    TAU.npy    (N, 2)    float32   최근접까지 남은 분 [tau_min, cv_tau]. 없음 = -1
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
MIN_FILL = 0.3      # 윈도우 내 실제 프레임 비율 하한 = 3분 이력이면 표본. (0.8 이면 완충지대 없는 세션의
                    # 첫 표본이 10분 뒤라 라벨 경보 프레임의 40% 를 못 봄. 0.3 으로 같은 오경보에서 누락 3~4%p 감소, 2026-08-27)

LABEL_COLS = ("y_tau", "tau_min", "cv_ytau", "cv_tau", "mask_reason",
              "hist_sec", "future_sec")

# tcpa_min 이라는 이름은 유지하되 값은 클리핑 전 원본을 담습니다.
# 이름을 바꾸면 tcn/explore/evaluate 가 모두 참조하므로 그대로 둡니다.
SEQ_FEATS = [
    "rng_nm", "dcpa_nm", "tcpa_min", "range_rate", "rel_speed",
    "brg_sin", "brg_cos", "hdg_sin", "hdg_cos",
    "sog_own", "sog_tgt", "cog_own_sin", "cog_own_cos",
    "interp_own", "interp_tgt", "gap_max", "tcpa_valid", "present",
]
STATIC_FEATS = [
    "ecm_NA", "ecm_SF", "ecm_OT", "ecm_CR", "ecm_HO", "ecm_AM",
    "bsec", "hsec",
    # 선박 제원. 라벨 임계에는 넣지 않습니다 — 실측상 Ds 비례 임계는 소형선
    # 위험을 놓쳐 손실이 7배였습니다. 피처로 두면 모델이 스스로 반영합니다.
    "loa_own", "loa_tgt", "lb_own", "lb_tgt",
]
N_ECM = 6
I_LOA = STATIC_FEATS.index("loa_own")

# 길이는 2~317m 로 두 자릿수 차이가 나고 소형에 쏠려 있어(중앙 51m) 선형
# 스케일이면 대부분 0 근처에 뭉칩니다. log1p(317)=5.76 이라 6 으로 나눕니다.
LOA_LOG_SCALE = 6.0
LB_SCALE = 10.0     # 길이/너비. 예인선 3, 어선 4~5, 컨테이너선 7 → 0.3~0.7


def load_sql(lab: str, grid: str, specs: str, pairs: str | None = None,
             buf_sec: int = 0) -> str:
    """라벨에 양쪽 선박 상태(sog/cog)·제원을 붙여 sid/시각 순으로.

    specs 는 LEFT JOIN — 제원이 없는 선박은 loa/beam 이 NULL 로 남고,
    run_session() 이 기본값(require_specs)에서 그 쌍을 통째로 뺍니다.

    pairs 를 주면 각 sid 진입(6nm) 이전 buf_sec 초를 8nm 전 구간 페어
    프레임(data/pairs, sid 없음)에서 끌어와 컨텍스트로만 붙입니다
    (is_buf=TRUE). 라벨 컬럼은 자동으로 NULL 이 되고, process_sid() 가
    is_buf 행을 기준시각 후보로 절대 뽑지 않으므로 세션·라벨 정의는
    건드리지 않습니다 — 입력 시퀀스의 과거 방향만 넓어집니다.
    """
    buf_cte = ""
    buf_union = ""
    if pairs:
        # (ship_a,ship_b) 동등조건 + 시간범위를 일반 JOIN 으로 걸면, 같은
        # 선박쌍이 세션 내내 여러 번 재조우(sid)한 경우 pairs 의 한 행이
        # 그 쌍의 모든 sid 후보와 매치를 시도해 팬아웃이 폭발합니다(실측
        # session_2 에서 한 쌍이 88개 sid — 디스크 spill로 실패 확인).
        # ASOF JOIN 은 각 pairs 행을 "그 시각 이후 가장 가까운 sid_start"
        # 딱 하나에만 매칭해 팬아웃이 없습니다.
        buf_cte = f""",
bounds AS (          -- sid 당 1행. 세션(라벨) 자신의 시작 시각
    SELECT sid, ship_a, ship_b, MIN(t) AS sid_start
    FROM lab GROUP BY 1, 2, 3
),
buf AS (              -- 진입 이전 buf_sec 초, 8nm 원천에서(라벨 없음)
    SELECT p.*, b.sid, TRUE AS is_buf
    FROM read_parquet('{pairs}') p
    ASOF JOIN bounds b
      ON p.ship_a = b.ship_a AND p.ship_b = b.ship_b AND p.t <= b.sid_start
    WHERE p.t >= b.sid_start - INTERVAL '{buf_sec} seconds'
      AND p.t <  b.sid_start
)"""
        buf_union = "\n    UNION ALL BY NAME\n    SELECT * FROM buf"
    return f"""
WITH lab AS (
    SELECT *, FALSE AS is_buf FROM read_parquet('{lab}')
){buf_cte},
combined AS (
    SELECT * FROM lab{buf_union}
)
SELECT combined.sid, combined.ship_a, combined.ship_b,
       epoch(combined.t)::BIGINT AS ep, combined.is_buf,
       combined.rng_nm, combined.dcpa_nm, combined.tcpa_raw, combined.range_rate, combined.rel_speed,
       combined.tcpa_valid, combined.brg_rel_ab, combined.hdg_rel_ab, combined.brg_rel_ba, combined.hdg_rel_ba,
       combined.bsec_ab, combined.hsec_ab, combined.ecm_ab, combined.bsec_ba, combined.hsec_ba, combined.ecm_ba,
       combined.interp_a, combined.interp_b, combined.gap_max,
       combined.y_tau, combined.tau_min, combined.cv_ytau, combined.cv_tau,
       combined.hist_sec, combined.future_sec,
       ga.sog AS sog_a, ga.cog AS cog_a,
       gb.sog AS sog_b, gb.cog AS cog_b,
       sa.loa AS loa_a, sa.beam AS beam_a, sb.loa AS loa_b, sb.beam AS beam_b
FROM combined
JOIN read_parquet('{grid}') ga ON ga.SHIP_CODE = combined.ship_a AND ga.t = combined.t
JOIN read_parquet('{grid}') gb ON gb.SHIP_CODE = combined.ship_b AND gb.t = combined.t
LEFT JOIN read_parquet('{specs}') sa ON sa.ship_code = combined.ship_a
LEFT JOIN read_parquet('{specs}') sb ON sb.ship_code = combined.ship_b
ORDER BY combined.sid, ep
"""


def build_seq(d: pd.DataFrame, own_is_a: bool) -> np.ndarray:
    """한 sid의 프레임을 (n, F) 배열로. 방향에 따라 컬럼을 바꿔 채움."""
    n = len(d)
    out = np.zeros((n, len(SEQ_FEATS)), dtype=np.float32)
    brg = d["brg_rel_ab"] if own_is_a else d["brg_rel_ba"]
    hdg = d["hdg_rel_ab"] if own_is_a else d["hdg_rel_ba"]
    so = d["sog_a"] if own_is_a else d["sog_b"]
    st = d["sog_b"] if own_is_a else d["sog_a"]
    co = d["cog_a"] if own_is_a else d["cog_b"]
    io = d["interp_a"] if own_is_a else d["interp_b"]
    it = d["interp_b"] if own_is_a else d["interp_a"]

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
    }
    for i, k in enumerate(SEQ_FEATS):
        out[:, i] = np.asarray(cols[k], dtype=np.float32)
    return out


def process_sid(d: pd.DataFrame, own_is_a: bool, a) -> tuple | None:
    """한 sid에서 기준시각을 stride 간격으로 뽑아 윈도우 생성.

    d 에는 sid 진입 이전 완충지대 프레임(is_buf=True, data/pairs 원본, 라벨
    없음)이 섞여 있을 수 있습니다. 입력 시퀀스(buf 배열)를 채우는 데는 그대로
    쓰지만, 기준시각 후보(sel)는 반드시 세션 자신의 라벨 프레임(is_buf=False)
    중에서만 고릅니다 — 라벨 정의는 손대지 않습니다.
    """
    T = a.k * 60 // GRID_SEC
    ep = d["ep"].to_numpy()
    idx = (ep - ep[0]) // GRID_SEC          # 10초 격자 인덱스 (버퍼가 있으면 원점이 앞당겨짐)
    full = int(idx[-1]) + 1

    # 결측 격자를 0으로 둔 완전 배열 (present=0 이 마스크 역할). 앞에 T-1 칸을 비워 두어
    # 세션 첫 프레임부터 표본 후보가 되게 합니다 — 이력이 얼마나 차야 표본인지는 min_fill
    # 하나로만 정합니다. (사건 세션의 48% 는 정지해 있던 배가 움직이며 시작해 완충지대가
    # 없고, 10분 이력을 요구하면 그 세션의 경보 프레임 58% 가 표본이 못 됩니다.)
    pad = T - 1
    raw = build_seq(d, own_is_a)
    buf = np.zeros((full + pad, len(SEQ_FEATS)), dtype=np.float32)
    buf[idx + pad] = raw

    # 기준시각 후보: 버퍼 프레임 제외, 마스크 제외, 평시는 미래 warn_max 확보.
    # 과거 방향은 버퍼가 메울 수 있으므로 hist_sec 조건은 없고, k분이 실제로
    # 채워졌는지는 아래 min_fill 이 검사합니다.
    is_buf = d["is_buf"].to_numpy(dtype=bool)
    yt = d["y_tau"].to_numpy(dtype=np.float64)          # 버퍼 행은 NaN
    future_sec = d["future_sec"].to_numpy(dtype=np.float64)
    hist_sec = d["hist_sec"].to_numpy(dtype=np.float64)
    ok = ~is_buf & (yt >= 0) & ((yt > 0) | (future_sec >= a.need_future))
    step = a.stride // GRID_SEC
    sel = np.flatnonzero(ok)
    if len(sel) == 0:
        return None
    # stride 위상 기준점: 세션 자체 이력만으로 k분을 채우는 첫 후보가 있으면
    # 그것, 없으면(버퍼 덕에만 살아난 세션) 첫 후보. 결측이 있는 세션은 위상에
    # 따라 min_fill 통과 여부가 갈리므로 규칙을 고정해 둡니다.
    own_ok = ok & (hist_sec >= a.k * 60)
    phase = idx[np.flatnonzero(own_ok)[0]] if own_ok.any() else idx[sel[0]]
    sel = sel[(idx[sel] - phase) % step == 0]
    if len(sel) == 0:
        return None

    pos = idx[sel] + pad
    win = np.stack([buf[p - T + 1: p + 1] for p in pos])       # (n, T, F)
    fill = win[:, :, SEQ_FEATS.index("present")].mean(axis=1)
    keep = fill >= a.min_fill
    if not keep.any():
        return None
    win, sel = win[keep], sel[keep]

    dd = d.iloc[sel]
    ecm = (dd["ecm_ab"] if own_is_a else dd["ecm_ba"]).to_numpy(dtype=np.int64)
    bs = (dd["bsec_ab"] if own_is_a else dd["bsec_ba"]).to_numpy()
    hs = (dd["hsec_ab"] if own_is_a else dd["hsec_ba"]).to_numpy()
    st = np.zeros((len(dd), len(STATIC_FEATS)), dtype=np.float32)
    st[np.arange(len(dd)), ecm] = 1.0                           # ecm one-hot
    st[:, N_ECM] = bs / 8.0
    st[:, N_ECM + 1] = hs / 7.0

    # 제원 — 결측은 0. log1p(0)=0 이라 실측 최솟값(2m → 0.18)과 겹치지 않아
    # 모델이 결측을 구분할 수 있습니다(--allow-missing-specs 일 때만 생김).
    lo = (dd["loa_a"] if own_is_a else dd["loa_b"]).to_numpy(dtype=np.float64)
    lt = (dd["loa_b"] if own_is_a else dd["loa_a"]).to_numpy(dtype=np.float64)
    bo = (dd["beam_a"] if own_is_a else dd["beam_b"]).to_numpy(dtype=np.float64)
    bt = (dd["beam_b"] if own_is_a else dd["beam_a"]).to_numpy(dtype=np.float64)
    st[:, I_LOA] = np.nan_to_num(np.log1p(lo) / LOA_LOG_SCALE)
    st[:, I_LOA + 1] = np.nan_to_num(np.log1p(lt) / LOA_LOG_SCALE)
    with np.errstate(divide="ignore", invalid="ignore"):
        st[:, I_LOA + 2] = np.nan_to_num(lo / bo / LB_SCALE, posinf=0.0)
        st[:, I_LOA + 3] = np.nan_to_num(lt / bt / LB_SCALE, posinf=0.0)

    # 등급 [라벨, 등속 투영 CV] 와 남은 시간 [라벨, CV]. 사건 없음(NULL) → -1.
    ytau = np.stack([dd["y_tau"].to_numpy(dtype=np.float64),
                     dd["cv_ytau"].to_numpy(dtype=np.float64)], 1).astype(np.int8)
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
    return win.astype(np.float16), st, ytau, tau, meta


def check_label_file(con, lab: Path) -> None:
    cols = set(con.sql(f"SELECT * FROM read_parquet('{lab}') LIMIT 0").columns)
    missing = [c for c in LABEL_COLS if c not in cols]
    if missing:
        raise RuntimeError(f"{lab}: 실제 근접 사건 라벨 열 없음 {missing} — "
                           f"label.py 산출물이 아닙니다")


def run_session(con, name: str, in_dir: Path, grid_dir: Path,
                out_dir: Path, a) -> dict | None:
    lab = in_dir / name / f"{name}_labels.parquet"
    grid = grid_dir / name / "*.parquet"
    if not lab.exists():
        return None
    check_label_file(con, lab)
    t0 = time.time()

    pairs_dir = Path(a.pairs_dir) / name
    has_pairs = (not a.no_buffer) and pairs_dir.exists() \
        and any(pairs_dir.glob("*.parquet"))
    buf_sec = (a.k * 60 // GRID_SEC - 1) * GRID_SEC
    df = con.sql(load_sql(str(lab), str(grid), a.specs,
                          str(pairs_dir / "*.parquet") if has_pairs else None,
                          buf_sec)).df()
    if len(df) == 0:
        return None

    n_all = int((~df["is_buf"]).sum())
    ym = df.loc[~df["is_buf"], "y_tau"].to_numpy(dtype=np.float64)
    print(f"  {name}: 프레임 {n_all:,}  마스크 {100 * (ym < 0).mean():.1f}%  "
          f"경보 {100 * (ym > 0).mean():.2f}%")
    # 제원 결측은 v2.1 세션에만 몰려 있어(v1.7 0% / v2.1 12~36%) 무작위가
    # 아닙니다. 섞어서 학습하면 loa=0 이 "이 샘플은 2024년 9월 이후"라는
    # 신호가 되어, 제원의 기여와 시기의 기여를 분리할 수 없습니다.
    # loa 는 선박 속성이라 sid 안에서 일정하므로 조우가 중간에 잘리지 않습니다.
    if not a.allow_missing_specs:
        df = df[df["loa_a"].notna() & df["loa_b"].notna()]
        if len(df) == 0:
            print(f"  {name}: 제원 확보 조우 없음")
            return None

    Xs, Ss, Ys, Us, Ms = [], [], [], [], []
    for _, d in df.groupby("sid", sort=False):
        for own_is_a in (True, False):
            r = process_sid(d, own_is_a, a)
            if r:
                Xs.append(r[0]); Ss.append(r[1]); Ys.append(r[2])
                Us.append(r[3]); Ms.append(r[4])
    if not Xs:
        print(f"  {name}: 샘플 없음")
        return None

    X = np.concatenate(Xs); S = np.concatenate(Ss)
    YT = np.concatenate(Ys); TAU = np.concatenate(Us)
    M = pd.concat(Ms, ignore_index=True)

    dst = out_dir / name
    dst.mkdir(parents=True, exist_ok=True)
    for stale in ("Y.npy", "CV.npy"):
        (dst / stale).unlink(missing_ok=True)
    for nm, arr in (("X", X), ("S", S), ("YTAU", YT), ("TAU", TAU)):
        np.lib.format.open_memmap(dst / f"{nm}.npy", mode="w+",
                                  dtype=arr.dtype, shape=arr.shape)[:] = arr
    M.to_parquet(dst / "meta.parquet", index=False)

    sec = round(time.time() - t0, 1)
    tv = X[:, -1, SEQ_FEATS.index("tcpa_min")].astype(np.float32)
    print(f"\n{'=' * 74}\n  {name}   ({sec}s)\n{'=' * 74}")
    print(f"  샘플 {len(X):,}   시퀀스 {X.shape[1]}x{X.shape[2]}   "
          f"{X.nbytes / 1e9:.2f}GB")
    print(f"  TCPA(원본)  max {tv.max():.0f}분  p99 {np.percentile(tv, 99):.0f}분  "
          f"30분초과 {100 * (tv > 30).mean():.1f}%")
    pt = np.bincount(YT[:, 0], minlength=4) / len(YT) * 100
    ent = TAU[:, 0] >= 0
    print(f"  등급  평시 {pt[0]:5.2f}%  W {pt[1]:5.2f}%  A {pt[2]:5.2f}%  "
          f"E {pt[3]:5.2f}%   τ 있음 {100 * ent.mean():5.2f}%  "
          f"중앙 {np.median(TAU[ent, 0]) if ent.any() else -1:.1f}분")
    both = ent & (TAU[:, 1] >= 0)
    print(f"  CV    등급일치 {100 * (YT[:, 0] == YT[:, 1]).mean():5.2f}%   "
          f"경보재현 {100 * ((YT[:, 0] > 0) & (YT[:, 1] > 0)).sum() / max((YT[:, 0] > 0).sum(), 1):5.2f}%   "
          f"|오차| 중앙 {np.median(np.abs(TAU[both, 1] - TAU[both, 0])) if both.any() else -1:.2f}분")
    n_kept = int((~df["is_buf"]).sum())
    print(f"  제원   프레임 {n_all:,} -> {n_kept:,} "
          f"(제원미상 {100 * (1 - n_kept / n_all):.1f}% 제외)   "
          f"샘플 loa 결측 {100 * (S[:, I_LOA] == 0).mean():.1f}%")
    if has_pairs:
        print(f"  완충지대  {buf_sec}초 ({pairs_dir})   "
              f"버퍼 프레임 {int(df['is_buf'].sum()):,}")
    return {"session": name, "n": len(X), "sec": sec}


def load_label_spec(in_dir: Path) -> dict:
    f = in_dir / "spec.json"
    if not f.exists():
        raise SystemExit(f"[error] {f} 없음 — label.py 로 만든 라벨 디렉터리가 아닙니다")
    ls = json.loads(f.read_text())
    if ls.get("label_mode") != "actual":
        raise SystemExit(f"[error] {f}: label_mode={ls.get('label_mode')!r} — "
                         f"실제 근접 사건 라벨(actual)만 받습니다")
    return ls


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("sessions", nargs="*")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--labels-dir", default=None, help="기본: <data-dir>/labels_actual")
    p.add_argument("--out-dir", default=None, help="기본: <data-dir>/dataset_actual")
    p.add_argument("--k", type=int, default=K_MIN, help="입력 길이(분)")
    p.add_argument("--stride", type=int, default=STRIDE_SEC, help="기준시각 간격(초)")
    p.add_argument("--min-fill", type=float, default=MIN_FILL)
    p.add_argument("--specs", default=None,
                   help="기본: <data-dir>/static/ship_specs.parquet")
    p.add_argument("--allow-missing-specs", action="store_true",
                   help="제원 미상 선박이 낀 조우도 포함 (기본: 제외)")
    p.add_argument("--grid-dir", default=None, help="기본: <data-dir>/grid")
    p.add_argument("--pairs-dir", default=None,
                   help="완충지대(세션 진입 이전) 컨텍스트 소스. "
                        "기본: <data-dir>/pairs")
    p.add_argument("--no-buffer", action="store_true",
                   help="완충지대를 쓰지 않음")
    p.add_argument("--memory", default="32GB")
    a = p.parse_args()

    data_dir = Path(a.data_dir)
    in_dir = Path(a.labels_dir) if a.labels_dir else data_dir / "labels_actual"
    grid_dir = Path(a.grid_dir) if a.grid_dir else data_dir / "grid"
    out_dir = Path(a.out_dir) if a.out_dir else data_dir / "dataset_actual"
    if a.specs is None:
        a.specs = str(data_dir / "static" / "ship_specs.parquet")
    if a.pairs_dir is None:
        a.pairs_dir = str(data_dir / "pairs")
    if not in_dir.exists():
        print(f"[error] {in_dir} 없음. label 먼저 실행하세요.", file=sys.stderr)
        return 1
    if not Path(a.specs).exists():
        print(f"[error] {a.specs} 없음. ship_specs 먼저 실행하세요.", file=sys.stderr)
        return 1
    lspec = load_label_spec(in_dir)
    warn_max = float(lspec["grades"]["warn_max_min"])
    a.need_future = int(warn_max * 60)

    names = a.sessions or sorted(d.name for d in in_dir.iterdir() if d.is_dir())
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{a.memory}'")
    con.execute("SET preserve_insertion_order=false")

    buf_sec = (a.k * 60 // GRID_SEC - 1) * GRID_SEC
    print(f"라벨 {in_dir} (실제 근접 사건: 거리 ≤{lspec['event']['close_d_nm']}nm, "
          f"W ≤{warn_max:.0f}분)   마스크 제외, 평시는 미래 {warn_max:.0f}분 확보")
    print(f"k={a.k}분({a.k * 60 // GRID_SEC}스텝)  stride={a.stride}초  "
          f"min_fill={a.min_fill}  TCPA=원본(클리핑 없음)  "
          + ("완충지대 미사용" if a.no_buffer
             else f"완충지대 {buf_sec}초 ({a.pairs_dir})"))

    tot, failed = 0, []
    for n in names:
        try:
            r = run_session(con, n, in_dir, grid_dir, out_dir, a)
            if r:
                tot += r["n"]
        except Exception as e:  # noqa: BLE001
            print(f"[error] {n}: {e}", file=sys.stderr)
            failed.append(n)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "spec.json").write_text(json.dumps({
        "grid_sec": GRID_SEC, "k_min": a.k, "T": a.k * 60 // GRID_SEC,
        "stride_sec": a.stride, "min_fill": a.min_fill,
        "seq_feats": SEQ_FEATS, "static_feats": STATIC_FEATS,
        "grades": ["평시", "Warning", "Alarm", "Emergency"],
        "tcpa_source": "tcpa_raw (clipping removed)",
        "label_mode": "actual",
        "labels_dir": str(in_dir),
        "label_spec": {k: lspec[k] for k in ("event", "grades", "scope", "exclusions")
                       if k in lspec},
        "need_future_sec": a.need_future,
        "labels": {
            "YTAU": "등급 (N,2) — [라벨 y_tau, 등속 투영 CV cv_ytau]",
            "TAU": "최근접까지 남은 시간(분) (N,2) — [라벨 tau_min, CV cv_tau]. 없음 = -1",
        },
        "loa_log_scale": LOA_LOG_SCALE, "lb_scale": LB_SCALE,
        "specs_src": a.specs,
        "require_specs": not a.allow_missing_specs,
        "buffer": {"enabled": not a.no_buffer, "sec": buf_sec,
                   "pairs_dir": a.pairs_dir},
    }, ensure_ascii=False, indent=2))
    print(f"\n{'=' * 74}\n  합계 {tot:,} 샘플"
          + (f"   실패 {failed}" if failed else "") + f"\n{'=' * 74}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
