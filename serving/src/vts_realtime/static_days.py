"""정적 정보 날짜별 집계 — 원문을 날짜별로 해독(ais.Decoder)해 정적 정보를 제원 누적기(specs.ShipSpecs)에 쌓고 개수를 저장.

날짜 D 를 판정할 때 D 이전 날짜의 개수를 더하면 '그때까지 받은 제원'이 됩니다(날짜별 동시 채점·재시작의 시작 상태).
전부 더한 상태가 기간 끝의 제원 = 정답(라벨)의 관제대상 판정용 표입니다.
날짜마다 해독기를 새로 만듭니다(두 줄 메시지 조각 맞추기가 자정에서 끊김 — vts-test 의 pyais 일괄 해독과 같은 조건).

    <out>/counts/YYYYMMDD.parquet   그날 받은 정적 정보의 개수 (배·유형·항목·값·개수)
    <out>/ship_specs.parquet        전 기간 합 → 제원표 (build_specs_ais.py 와 같은 열)

사용 (vts-realtime 루트에서):
    python -m vts_realtime.static_days
    python -m vts_realtime.static_days --check out/static/ship_specs_batch.parquet   # pyais 일괄 해독(build_specs_ais.py) 결과와 대조
"""

from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from vts_realtime.ais import Decoder, Static
from vts_realtime.raw import DATA_DIR, read_lines
from vts_realtime.specs import ShipSpecs

REPO = Path(__file__).resolve().parents[2]
CHECK_COLS = ["loa", "beam", "ais_type", "dims_src", "n_dims", "n_len"]


def run_day(args):
    day, files = args
    dec, sp = Decoder(), ShipSpecs()
    for ts_ms, rcv, sentence, _src in read_lines(files):
        for r in dec.feed(ts_ms, sentence, rcv):
            if isinstance(r, Static):
                sp.update(r)
    return day, sp.counts(), dec.stat


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR), help="원문 폴더 (시 단위 YYYYMMDDHH00.data)")
    ap.add_argument("--out", default=str(REPO / "out" / "static"))
    ap.add_argument("--jobs", type=int, default=16, help="동시에 해독할 날짜 수")
    ap.add_argument("--check", default=None, help="대조할 제원표 (build_specs_ais.py 출력)")
    a = ap.parse_args()

    days = defaultdict(list)
    for f in sorted(Path(a.data_dir).glob("*.data")):
        days[f.stem[:8]].append(f)
    out = Path(a.out); (out / "counts").mkdir(parents=True, exist_ok=True)
    print(f"원문 {sum(map(len, days.values()))}개 파일 · {len(days)}일 ({min(days)} ~ {max(days)}) → {out}", flush=True)
    t0 = time.time(); tot = Counter(); counts = {}
    with Pool(a.jobs) as pool:
        for day, c, st in pool.imap_unordered(run_day, sorted(days.items())):
            c.to_parquet(out / "counts" / f"{day}.parquet", index=False)
            counts[day] = c; tot.update(st)
            print(f"  {day}  정적 {st['정적']:,}  배 {c.code.nunique():,}  ({time.time() - t0:.0f}s)", flush=True)

    sp = ShipSpecs()
    for day in sorted(counts):
        sp.add_counts(counts[day])
    t = sp.table()
    t.to_parquet(out / "ship_specs.parquet", index=False)
    print(f"\n해독: 문장 {tot['문장']:,} → 정적 {tot['정적']:,} · 위치 {tot['위치']:,}  거른 것 "
          + " · ".join(f"{k} {v:,}" for k, v in tot.most_common() if k not in ("문장", "정적", "위치")))
    print(f"제원표 {len(t):,}척 → {out / 'ship_specs.parquet'}  ({time.time() - t0:.0f}s)")
    print(f"  치수(길이·폭) {int(t.usable.sum()):,}척  선종 {int(t.ship_type.notna().sum()):,}척  관제대상 {len(sp.target):,}척")

    if a.check:
        B = pd.read_parquet(a.check).set_index("ship_code")
        A = t.set_index("ship_code").reindex(B.index)          # 대조표에 있는 배(세션에 나온 배)만
        print(f"\n대조: {a.check} {len(B):,}척 (세션에 나온 배)")
        n_diff = 0
        for c in CHECK_COLS:
            x, y = A[c], B[c]
            if c == "dims_src":
                same = (x == y).fillna(False) | (x.isna() & y.isna())
            else:
                x, y = x.astype(float).to_numpy(), y.astype(float).to_numpy()
                same = pd.Series((x == y) | (np.isnan(x) & np.isnan(y)), index=A.index)
            nd = int((~same).sum()); n_diff += nd
            print(f"  {c:<9} 다른 배 {nd:,}")
            if nd:
                print(pd.DataFrame({"누적기": A[c][~same], "대조표": B[c][~same]}).head(5).to_string())
        print("\n결과: " + ("완전히 같음 — 누적기의 기간 끝 상태가 일괄 해독 결과와 같습니다" if n_diff == 0 else "차이 있음 — 위 열부터 확인"))
        return 0 if n_diff == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
