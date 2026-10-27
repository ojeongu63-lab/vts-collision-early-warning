"""해독기 대조 — 원문을 Decoder 로 해독한 위치 메시지가 vts-test 의 세션 parquet(옛 방식)과 같은가.

옛 방식: 원문 → pyais 전수 해독(data/ais_parsed) → convert_sessions(6열 세션 parquet). 같은 원문·같은 pyais 판이므로
판정기에 들어가는 값(배·초·위경도·속력·침로)이 행 단위로 같아야 합니다.
세션 parquet 쪽은 판정기에 넣기 전 run_file 과 같은 처리(위치 결측·해역 박스 밖 제외)를 하고,
결측 표기 차이(속력 102.3 ↔ NaN, 침로 3600 ↔ NaN)는 같은 것으로 봅니다.

사용 (vts-realtime 루트에서):
    python -m vts_realtime.check_decode --session session_16 --start "2026-01-08 00:00" --hours 24
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from vts_realtime.ais import Decoder, Position
from vts_realtime.raw import DATA_DIR, KST, files_for, read_lines

COLS = ["lat", "lon", "sog", "cog"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True, help="vts-test 의 세션 이름 (session_16 · session_17)")
    ap.add_argument("--start", required=True, help="원문 시각(KST), 예: '2026-01-08 00:00'")
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--data-dir", default=str(DATA_DIR), help="원문 폴더")
    ap.add_argument("--sessions-root", default=str(DATA_DIR.parent / "data"), help="세션 parquet 루트 (vts-test/data)")
    a = ap.parse_args()

    start = datetime.strptime(a.start, "%Y-%m-%d %H:%M"); end = start + timedelta(hours=a.hours)
    ep0, ep1 = int(pd.Timestamp(start).timestamp()), int(pd.Timestamp(end).timestamp())   # vts 규약 (KST 벽시계 = UTC 처럼)

    # 새 방식 — 원문 줄을 차례로 Decoder 에. 앞뒤 한 시간 파일을 더 읽어 경계의 같은 초 중복까지 같은 조건으로
    files = files_for(Path(a.data_dir), start.replace(tzinfo=KST) - timedelta(hours=1), end.replace(tzinfo=KST) + timedelta(hours=1))
    dec = Decoder(); rows = []; t0 = time.time()
    for ts_ms, rcv, sentence, _src in read_lines(files):
        for p in dec.feed(ts_ms, sentence, rcv):
            if isinstance(p, Position) and ep0 <= p.ep < ep1:
                rows.append((p.code, p.ep, p.lat, p.lon, p.sog, p.cog))
    el = time.time() - t0
    A = pd.DataFrame(rows, columns=["code", "ep"] + COLS)
    n_sent = dec.stat["문장"]
    print(f"새 방식: 원문 파일 {len(files)}개 · 문장 {n_sent:,} → 위치 {len(A):,} (창 안)  {el:.0f}s (초당 {n_sent/el:,.0f}문장)")
    print("  거른 것: " + " · ".join(f"{k} {v:,}" for k, v in dec.stat.most_common() if k not in ("문장", "위치", "정적")))

    # 옛 방식 — 세션 parquet 을 run_file 과 같은 조건으로 읽고 결측 표기를 NaN 으로
    src = Path(a.sessions_root) / a.session
    B = duckdb.sql(f"""
        SELECT SHIP_CODE code, epoch(szMsgSendDT)::BIGINT ep, dLat::DOUBLE lat, dLon::DOUBLE lon, dSOG::DOUBLE sog, dCOG::INTEGER cog
        FROM read_parquet('{src}/*.parquet')
        WHERE epoch(szMsgSendDT) >= {ep0} AND epoch(szMsgSendDT) < {ep1}
          AND dLat IS NOT NULL AND dLon IS NOT NULL AND NOT isnan(dLat) AND NOT isnan(dLon)
          AND dLat BETWEEN 31 AND 40 AND dLon BETWEEN 120 AND 136""").df()
    B["sog"] = np.where(B.sog >= 102.25, np.nan, B.sog)
    B["cog"] = np.where(B.cog >= 3600, np.nan, B.cog / 10.0)
    print(f"옛 방식: {src.name} parquet → 위치 {len(B):,} (창 안)")

    # 대조 — (배, 초) 로 맞춘 뒤 값 비교
    m = A.merge(B, on=["code", "ep"], how="outer", suffixes=("_a", "_b"), indicator=True)
    only_a = int((m._merge == "left_only").sum()); only_b = int((m._merge == "right_only").sum())
    both = m[m._merge == "both"]
    dup = int(A.duplicated(["code", "ep"]).sum()) + int(B.duplicated(["code", "ep"]).sum())
    print(f"\n키 (배, 초)  양쪽 {len(both):,}  새 방식에만 {only_a:,}  옛 방식에만 {only_b:,}  중복 키 {dup}")
    n_diff = 0
    for c in COLS:
        x, y = both[f"{c}_a"].to_numpy(float), both[f"{c}_b"].to_numpy(float)
        same = (x == y) | (np.isnan(x) & np.isnan(y))
        nd = int((~same).sum()); n_diff += nd
        print(f"  {c:<4} 다른 행 {nd:,}" + (f"  최대 차이 {np.abs(x[~same] - y[~same]).max():g}" if nd else ""))
    ok = only_a == 0 and only_b == 0 and dup == 0 and n_diff == 0
    print("\n결과: " + ("완전히 같음 — 새 해독기가 옛 방식과 같은 위치 메시지를 만듭니다" if ok else "차이 있음 — 위 숫자부터 확인"))
    if not ok:
        for nm, part in (("새 방식에만", m[m._merge == "left_only"]), ("옛 방식에만", m[m._merge == "right_only"])):
            if len(part):
                print(f"\n{nm} 예시:\n{part.head(5).to_string(index=False)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
