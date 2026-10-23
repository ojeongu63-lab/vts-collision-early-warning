"""판정 표 두 개를 행 단위로 대조 — 같은 창을 두 길(예: vts.stream 과 판정기, parquet 입력과 원문 입력)로 돌린 결과가 같은가.

키 (ep, ship_a, ship_b) 로 맞춘 뒤 판정 열을 하나씩 비교합니다. 실수 열은 값이 정확히 같은지(NaN 끼리는 같음으로)
보고, 다르면 최대 차이를 냅니다. 라벨 주석(sid·y)은 판정이 아니라서 비교하지 않습니다.

사용 (vts-realtime 루트에서):
    python -m vts_realtime.compare_tables out/vts_stream/stream_session_4_3s.parquet out/engine/stream_session_4_3s.parquet
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

KEY = ["ep", "ship_a", "ship_b"]
COLS = ["r0", "r1", "g0", "g1", "dcpa_nm", "tcpa_min", "rng_nm", "land", "scope", "fill", "range_rate_kt", "rel_speed_kt"]


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    fa, fb = sys.argv[1], sys.argv[2]
    A = pd.read_parquet(fa, columns=KEY + COLS); B = pd.read_parquet(fb, columns=KEY + COLS)
    print(f"기준   {fa}: {len(A):,}행")
    print(f"판정기 {fb}: {len(B):,}행")
    for nm, d in (("기준", A), ("판정기", B)):
        dup = int(d.duplicated(KEY).sum())
        if dup:
            print(f"  [주의] {nm} 에 같은 키가 두 번 이상: {dup:,}행")
    m = A.merge(B, on=KEY, how="outer", suffixes=("_a", "_b"), indicator=True)
    only_a = int((m._merge == "left_only").sum()); only_b = int((m._merge == "right_only").sum())
    both = m[m._merge == "both"]
    print(f"\n키 대조  양쪽 {len(both):,}  기준에만 {only_a:,}  판정기에만 {only_b:,}")
    print(f"\n{'열':<14}{'다른 행':>10}   최대 차이")
    n_diff = 0
    for c in COLS:
        a, b = both[f"{c}_a"].to_numpy(), both[f"{c}_b"].to_numpy()
        if a.dtype.kind == "f" or b.dtype.kind == "f":
            a, b = a.astype(float), b.astype(float)
            same = (a == b) | (np.isnan(a) & np.isnan(b))
            dmax = np.nanmax(np.abs(a[~same] - b[~same])) if (~same).any() else 0.0
        else:
            same = a == b
            dmax = np.abs(a[~same].astype(float) - b[~same].astype(float)).max() if (~same).any() else 0
        nd = int((~same).sum()); n_diff += nd
        print(f"{c:<14}{nd:>10,}   {dmax:g}")
    ok = only_a == 0 and only_b == 0 and n_diff == 0
    print("\n결과: " + ("완전히 같음 — 두 판정 표의 판정이 행 단위로 같습니다" if ok else "차이 있음 — 위 표의 열부터 확인"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
