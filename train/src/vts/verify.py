"""VTS 학습셋 변환 검증.

labels(조우 프레임) -> dataset(시퀀스 샘플) 변환이 정확한지 실제 값으로 대조합니다.
샘플 수만 맞는 것으로는 부족하고, 시퀀스가 올바른 시간 구간을 담고 있는지
라벨이 실제 미래 구간의 최대 등급인지까지 확인해야 합니다.

검사 항목
    A. 배열 정합성      길이/차원/dtype/NaN
    B. 방향 전개        dir 0/1 균형, 자선-타선 뒤바뀜
    C. 시퀀스 시간축    마지막 스텝이 기준시각인가, 과거 k분인가
    D. 값 대조          X 의 값이 labels 원본과 일치하는가
    E. 라벨 재계산      Y 가 실제 [t, t+H] 최대 등급인가
    F. 누설 검사        미래 정보가 입력에 섞이지 않았는가
    G. 필터 조건        hist/future 조건이 지켜졌는가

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


def chk(cond: bool, msg: str, detail: str = "") -> bool:
    print(f"{OK if cond else NG} {msg}" + (f"   {detail}" if detail else ""))
    return cond


def verify(con, name: str, ds: Path, lab: Path, spec: dict, n_smp: int) -> bool:
    d = ds / name
    lp = lab / name / f"{name}_labels.parquet"
    if not d.exists() or not lp.exists():
        print(f"[skip] {name}")
        return True

    X = np.load(d / "X.npy", mmap_mode="r")
    S = np.load(d / "S.npy")
    Y = np.load(d / "Y.npy")
    C = np.load(d / "CV.npy")
    M = pd.read_parquet(d / "meta.parquet")
    T, F = spec["T"], len(spec["seq_feats"])
    hs = spec["horizons"]
    fi = {f: k for k, f in enumerate(spec["seq_feats"])}
    ok = True

    print(f"\n{'=' * 74}\n  {name}\n{'=' * 74}")

    # --- A. 배열 정합성 ---
    print("\n[A] 배열 정합성")
    ok &= chk(len(X) == len(S) == len(Y) == len(C) == len(M),
              "배열 길이 일치", f"{len(X):,}")
    ok &= chk(X.shape[1:] == (T, F), f"시퀀스 차원 (T={T}, F={F})", str(X.shape[1:]))
    ok &= chk(Y.shape[1] == len(hs), f"지평 수 {len(hs)}", str(Y.shape[1]))
    sub = np.asarray(X[np.linspace(0, len(X) - 1, min(n_smp, len(X))).astype(int)])
    ok &= chk(not np.isnan(sub).any() and not np.isinf(sub).any(), "NaN/Inf 없음")
    ok &= chk(int(Y.min()) >= 0 and int(Y.max()) <= 3, "라벨 범위 0~3",
              f"{Y.min()}~{Y.max()}")

    # --- B. 방향 전개 ---
    print("\n[B] 방향 전개")
    vc = M.dir.value_counts().to_dict()
    ok &= chk(vc.get(0, 0) == vc.get(1, 0), "dir 0/1 균형", str(vc))
    g = M.groupby(["sid", "ep"]).dir.nunique()
    ok &= chk(bool((g == 2).all()), "모든 (sid,ep)가 양방향 보유",
              f"단방향 {int((g != 2).sum())}건")
    # 같은 (sid,ep) 쌍에서 자선/타선이 서로 뒤바뀌었는지
    key = M.assign(i=np.arange(len(M))).sort_values(["sid", "ep", "dir"])
    pair = key.groupby(["sid", "ep"]).i.apply(list)
    smp = pair.iloc[np.linspace(0, len(pair) - 1, min(200, len(pair))).astype(int)]
    swap = all(M.ship_own[a] == M.ship_tgt[b] and M.ship_tgt[a] == M.ship_own[b]
               for a, b in smp if len([a, b]) == 2)
    ok &= chk(swap, "자선/타선 뒤바뀜 정상")
    sw = all(abs(float(X[a, -1, fi["sog_own"]]) - float(X[b, -1, fi["sog_tgt"]])) < 0.05
             for a, b in smp[:50])
    ok &= chk(sw, "sog_own/sog_tgt 교차 일치")

    # --- C~F. labels 원본과 대조 ---
    print("\n[C] 시퀀스 시간축 + [D] 값 대조 + [E] 라벨 재계산")
    idx = np.linspace(0, len(M) - 1, min(n_smp, len(M))).astype(int)
    sids = M.sid.iloc[idx].unique().tolist()
    L = con.sql(f"""
        SELECT sid, epoch(t)::BIGINT ep, rng_nm, dcpa_nm, tcpa_min, rel_speed,
               range_rate, g, hist_sec, future_sec,
               {', '.join(f'y_h{h}' for h in hs)}
        FROM read_parquet('{lp}')
        WHERE sid IN ({','.join(repr(s) for s in sids)})
    """).df()
    Lm = {(r.sid, r.ep): r for r in L.itertuples()}

    e_time = e_val = e_lab = e_filt = 0
    for i in idx:
        sid, ep = M.sid[i], int(M.ep[i])
        r = Lm.get((sid, ep))
        if r is None:
            e_time += 1
            continue
        # C: 마지막 스텝이 기준시각의 값인가 (rng 로 대조)
        if abs(float(X[i, -1, fi["rng_nm"]]) - r.rng_nm) > 0.02:
            e_val += 1
        # C: 첫 스텝이 t-k분 인가
        r0 = Lm.get((sid, ep - (T - 1) * GRID))
        if r0 is not None and float(X[i, 0, fi["present"]]) > 0.5:
            if abs(float(X[i, 0, fi["rng_nm"]]) - r0.rng_nm) > 0.02:
                e_time += 1
        # E: 라벨 일치
        for k, h in enumerate(hs):
            if int(Y[i, k]) != int(getattr(r, f"y_h{h}")):
                e_lab += 1
                break
        # G: 필터 조건
        if r.hist_sec < spec["k_min"] * 60 or r.future_sec < max(hs) * 60:
            e_filt += 1

    n = len(idx)
    ok &= chk(e_time == 0, f"시퀀스 시간축 정렬 ({n}건 표본)", f"불일치 {e_time}")
    ok &= chk(e_val == 0, "마지막 스텝 = 기준시각 값", f"불일치 {e_val}")
    ok &= chk(e_lab == 0, "Y = labels 원본 라벨", f"불일치 {e_lab}")
    ok &= chk(e_filt == 0, "hist/future 필터 준수", f"위반 {e_filt}")

    # --- E2. 라벨을 원본에서 직접 재계산 ---
    print("\n[E2] 라벨 독립 재계산 (labels 원본에서 구간최대)")
    h = hs[-1] if len(hs) > 2 else hs[0]
    hi = hs.index(h)
    re = con.sql(f"""
        WITH f AS (SELECT sid, epoch(t)::BIGINT ep, g,
                          MAX(g) OVER (PARTITION BY sid ORDER BY epoch(t)::BIGINT
                               RANGE BETWEEN CURRENT ROW AND {h * 60} FOLLOWING) ymax
                   FROM read_parquet('{lp}')
                   WHERE sid IN ({','.join(repr(s) for s in sids)}))
        SELECT sid, ep, ymax FROM f
    """).df()
    Rm = {(r.sid, r.ep): int(r.ymax) for r in re.itertuples()}
    bad = sum(1 for i in idx
              if Rm.get((M.sid[i], int(M.ep[i])), -1) not in (-1, int(Y[i, hi])))
    ok &= chk(bad == 0, f"H={h} 구간최대 재계산 일치", f"불일치 {bad}")

    # --- F. 누설 ---
    print("\n[F] 누설 검사")
    fut = [f for f in spec["seq_feats"]
           if f.startswith(("y_h", "cv_h")) or f in ("g", "grade", "future_sec")]
    ok &= chk(len(fut) == 0, "시퀀스에 미래/라벨 피처 없음", str(fut))
    ok &= chk(np.array_equal(S[:, 8:12].astype(np.int8), C),
              "정적 cv 피처 = CV 배열 (의도된 입력)")
    # 시퀀스 마지막 스텝의 tcpa 가 라벨과 결정적 관계인지(과도한 상관 경고)
    lastd = np.asarray(X[idx, -1, fi["dcpa_nm"]])
    corr = np.corrcoef(lastd, Y[idx, hi])[0, 1]
    print(f"       참고: dcpa_last vs Y 상관 {corr:+.3f} (강한 음상관은 정상)")

    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--samples", type=int, default=500, help="세션당 대조 표본 수")
    ap.add_argument("--memory", default="16GB")
    a = ap.parse_args()

    dd = Path(a.data_dir)
    ds, lab = dd / "dataset", dd / "labels"
    if not (ds / "spec.json").exists():
        print(f"[error] {ds}/spec.json 없음", file=sys.stderr)
        return 1
    spec = json.loads((ds / "spec.json").read_text())
    names = a.sessions or sorted(d.name for d in ds.iterdir() if d.is_dir())

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{a.memory}'")
    print(f"spec: k={spec['k_min']}분 T={spec['T']} stride={spec['stride_sec']}초 "
          f"H={spec['horizons']}")

    allok = True
    for n in names:
        try:
            allok &= verify(con, n, ds, lab, spec, a.samples)
        except Exception as e:  # noqa: BLE001
            print(f"[error] {n}: {e}", file=sys.stderr)
            allok = False

    print(f"\n{'=' * 74}\n  {'전체 통과' if allok else '실패 항목 있음 — 위 [NG] 확인'}"
          f"\n{'=' * 74}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
