"""VTS 라벨 교체 — 학습셋의 tau 라벨만 갈아끼웁니다.

라벨 정의를 바꾸면 `YTAU.npy` / `TAU.npy` 만 달라지고 `X.npy`(시퀀스)와
`S.npy`(정적 피처)는 그대로입니다. 그런데 X 가 학습셋 용량의 99% 라
`dataset.py` 를 다시 돌리면 11GB 를 다시 쓰고 수십 분을 씁니다.

이 도구는 라벨 배열만 새로 만들고 나머지는 하드링크로 잇습니다. 몇 초에
끝나고 디스크도 안 씁니다.

행 정렬은 `meta.parquet` 이 보장합니다. dataset.py 가 (sid, ep) 순서 그대로
저장했으므로 새 라벨을 같은 키로 붙이면 배열 순서가 유지됩니다. 결측이 하나라도
나오면 정렬이 깨진 것이라 중단합니다.

출력
    <out>/<session>/YTAU.npy   (N,2) int8    [모델용, CV]
    <out>/<session>/TAU.npy    (N,2) float32 [실측, CV]. 미진입 = -1
    나머지 배열은 원본 학습셋으로의 하드링크

사용법
    python -m vts.relabel --labels data/labels_hyst --out data/dataset_hyst
    python -m vts.relabel --labels data/labels_hyst --out data/dataset_hyst \
        --verify data/labels        # 재구성 경로가 기존 배열을 그대로 재현하는지
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

LINK = ["X.npy", "S.npy", "Y.npy", "CV.npy", "meta.parquet"]
COLS = ["y_tau", "cv_ytau", "tau_min", "cv_tau"]


def load_labels(lab_dir: Path, name: str) -> pd.DataFrame:
    fp = lab_dir / name / f"{name}_labels.parquet"
    if not fp.exists():
        raise FileNotFoundError(fp)
    d = pd.read_parquet(fp, columns=["sid", "t", *COLS])
    # parquet 은 timestamp("s") 인데 pandas 가 datetime64[us] 로 읽습니다.
    # 단위를 가정하지 말고 초로 내린 뒤 정수화해야 합니다.
    d["ep"] = d["t"].values.astype("datetime64[s]").astype("int64")
    return d.drop(columns=["t"])


def build(meta: pd.DataFrame, lab: pd.DataFrame, name: str):
    """meta 순서를 유지한 채 라벨을 붙여 (YTAU, TAU) 를 만듭니다."""
    j = meta[["sid", "ep"]].merge(lab, on=["sid", "ep"], how="left", validate="m:1")
    if len(j) != len(meta):
        raise RuntimeError(f"{name}: 병합 후 행수가 {len(meta):,} -> {len(j):,}")
    miss = j[COLS[:2]].isna().any(axis=1).sum()
    if miss:
        raise RuntimeError(f"{name}: 등급 결측 {miss:,}행 — 라벨/학습셋 불일치")

    ytau = np.stack([j["y_tau"].to_numpy(), j["cv_ytau"].to_numpy()], 1).astype(np.int8)
    # 미진입은 NULL -> -1. 회귀로 쓸 때 마스크가 필요합니다.
    tv = j["tau_min"].to_numpy(dtype=np.float64)
    tc = j["cv_tau"].to_numpy(dtype=np.float64)
    tau = np.stack([np.where(np.isnan(tv), -1.0, tv),
                    np.where(np.isnan(tc), -1.0, tc)], 1).astype(np.float32)
    return ytau, tau


def link(src: Path, dst: Path) -> None:
    """하드링크. 파일시스템이 다르면 심볼릭으로 물러섭니다."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        dst.symlink_to(src.resolve())


def run_session(name: str, lab_dir: Path, ds: Path, out: Path,
                verify: Path | None) -> dict:
    src = ds / name
    meta = pd.read_parquet(src / "meta.parquet")
    ytau, tau = build(meta, load_labels(lab_dir, name), name)

    if verify is not None:
        # 재구성 경로 자체를 검증합니다. 원본 라벨로 만든 배열이 학습셋에
        # 저장된 것과 한 칸도 다르지 않아야 교체 결과를 믿을 수 있습니다.
        y0, t0 = build(meta, load_labels(verify, name), name)
        old_y = np.load(src / "YTAU.npy")
        old_t = np.load(src / "TAU.npy")
        dy = int((y0 != old_y).sum())
        dt = int((np.abs(t0 - old_t) > 1e-6).sum())
        if dy or dt:
            raise RuntimeError(f"{name}: 재구성 불일치 YTAU {dy:,} TAU {dt:,}")

    dst = out / name
    dst.mkdir(parents=True, exist_ok=True)
    np.save(dst / "YTAU.npy", ytau)
    np.save(dst / "TAU.npy", tau)
    for f in LINK:
        link(src / f, dst / f)

    old = np.load(src / "YTAU.npy")[:, 0]
    n = len(ytau)
    return {"session": name, "n": n,
            "old": np.bincount(old, minlength=4) / n * 100,
            "new": np.bincount(ytau[:, 0], minlength=4) / n * 100,
            "changed": float((ytau[:, 0] != old).mean() * 100)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("sessions", nargs="*")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--labels", required=True, help="새 라벨 디렉터리")
    p.add_argument("--dataset", default=None, help="기본: <data-dir>/dataset")
    p.add_argument("--out", required=True, help="출력 학습셋 디렉터리")
    p.add_argument("--verify", default=None,
                   help="원본 라벨 디렉터리. 주면 재구성 경로를 먼저 검증")
    a = p.parse_args()

    data_dir = Path(a.data_dir)
    ds = Path(a.dataset) if a.dataset else data_dir / "dataset"
    lab_dir, out = Path(a.labels), Path(a.out)
    ver = Path(a.verify) if a.verify else None
    if not ds.exists():
        print(f"[error] {ds} 없음. dataset 먼저 실행하세요.", file=sys.stderr)
        return 1

    names = a.sessions or sorted(d.name for d in ds.iterdir() if d.is_dir())
    out.mkdir(parents=True, exist_ok=True)
    if (ds / "spec.json").exists():
        shutil.copy2(ds / "spec.json", out / "spec.json")

    print(f"라벨 {lab_dir}  ->  학습셋 {out}"
          + ("   (재구성 검증 켬)" if ver else ""))
    print(f"\n{'세션':<12}{'샘플':>11}  {'평시':>6}{'W':>6}{'A':>6}{'E':>6}"
          f"  {'등급바뀜':>8}")
    tot = 0
    rows = []
    for n in names:
        try:
            r = run_session(n, lab_dir, ds, out, ver)
        except Exception as e:  # noqa: BLE001
            print(f"[error] {n}: {e}", file=sys.stderr)
            return 1
        tot += r["n"]
        rows.append(r)
        print(f"{n:<12}{r['n']:>11,}  " + "".join(f"{x:>6.2f}" for x in r["new"])
              + f"  {r['changed']:>7.2f}%")

    if rows:
        w = np.array([r["n"] for r in rows], dtype=np.float64)
        o = (np.stack([r["old"] for r in rows]) * w[:, None]).sum(0) / w.sum()
        e = (np.stack([r["new"] for r in rows]) * w[:, None]).sum(0) / w.sum()
        ch = float((np.array([r["changed"] for r in rows]) * w).sum() / w.sum())
        print(f"\n{'합계':<12}{tot:>11,}")
        print(f"  {'기존':<8}" + "".join(f"{x:>6.2f}" for x in o))
        print(f"  {'신규':<8}" + "".join(f"{x:>6.2f}" for x in e)
              + f"   등급이 바뀐 샘플 {ch:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
