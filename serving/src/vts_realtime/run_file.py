"""파일 실행기 — 6열 세션 parquet 을 수신 시각 순으로 판정기에 넣고 판정 표를 parquet 로 저장.

vts.stream.run() 의 ① 읽기 · ③ 저장 부분이고, 판정은 engine.Engine 이 합니다.
같은 창을 vts.stream 과 이것으로 돌려 판정 표가 같은지 보는 것이 1단계 검증입니다.
판정 표 형식(열·이름)은 vts.stream 과 같아서 평가 콘솔이 그대로 읽습니다.

    ① 읽기   세션 parquet → 좌표 검사 → (수신 시각, 선박) 순 정렬            (stream.py 180~187줄과 같은 조회)
    ② 넣기   틱 t 마다: 수신 시각 ≤ t 인 메시지를 push → tick(t)
    ③ 저장   판정 행에 라벨 주석(y·sid, 있으면)을 붙여 parquet 로 이어 씀

사용 (vts-realtime 루트에서):
    python -m vts_realtime.run_file --session session_4 --start "2024-02-09 09:00" --hours 1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from vts.stream import COG_SENTINEL, FLUSH_TICKS, MOV_HOLD, ROW_SCHEMA, SHIP_SCHEMA
from vts.stream import ROOT as VTS
from vts_realtime.engine import Engine

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="session_4")
    ap.add_argument("--start", default=None, help="창 시작(예: '2024-02-09 09:00', 원본 시각 = KST). 생략하면 세션 전체")
    ap.add_argument("--hours", type=float, default=1.0, help="창 길이(시간). --start 를 줄 때만")
    ap.add_argument("--tick", type=int, default=3)
    ap.add_argument("--lead-min", type=int, default=15, help="창 시작 전에 미리 밀어 넣을 분(이력 확보)")
    ap.add_argument("--model", default=str(VTS / "models/tcn_B_actual"), help="체크포인트 폴더 (best.pt + thresholds_op.json)")
    ap.add_argument("--dataset", default=str(VTS / "data/dataset_actual"), help="학습셋 spec.json 폴더 (피처·T·min_fill)")
    ap.add_argument("--data-dir", default=str(VTS / "data"), help="원본 세션 루트 — <루트>/<세션>/*.parquet (6열)")
    ap.add_argument("--specs", default=str(VTS / "data/static/ship_specs.parquet"), help="제원표 (관제대상 판정·길이/폭)")
    ap.add_argument("--labels-dir", default=None, help="행 주석(y·sid)용 라벨 루트 — 판정엔 안 씀. 생략하면 y=-9")
    ap.add_argument("--out-dir", default=str(REPO / "out/engine"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--land-every", type=int, default=5, help="육지 가로지름 재판정 간격(틱)")
    ap.add_argument("--mov-hold", type=float, default=MOV_HOLD, help="정지 유예(초)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--ships", action="store_true", help="틱별 선박 위치도 저장 (콘솔 지도용)")
    a = ap.parse_args()

    spec = json.loads((Path(a.dataset) / "spec.json").read_text())
    eng = Engine(Path(a.model), spec, Path(a.specs), tick=a.tick, mov_hold=a.mov_hold, land_every=a.land_every, amp=not a.no_amp)
    print(f"모델 {eng.model.name}  임계 {eng.model.th.tolist()}  이력 하한 {eng.min_fill:.0%}  정지 유예 {eng.hold:.0f}초  "
          f"해안선 선분 {eng.coast.n:,}  device {eng.dev}", flush=True)
    t0 = time.time()

    # ① 읽기
    src = f"read_parquet('{a.data_dir}/{a.session}/*.parquet')"
    con = duckdb.connect(); con.execute("SET memory_limit='24GB'")
    if a.start:
        ep0 = int(pd.Timestamp(a.start).timestamp()); ep1 = ep0 + int(a.hours * 3600)
    else:   # 세션 전체
        lo, hi = con.execute(f"SELECT epoch(min(szMsgSendDT))::BIGINT, epoch(max(szMsgSendDT))::BIGINT FROM {src}").fetchone()
        ep0 = int(lo) // eng.grid * eng.grid; ep1 = int(hi) + 1
        a.start = str(pd.Timestamp(ep0, unit="s")); a.hours = round((ep1 - ep0) / 3600, 2)
    lead = ep0 - a.lead_min * 60
    raw = con.execute(f"""
        SELECT SHIP_CODE code, epoch(szMsgSendDT)::BIGINT ep, dLat::DOUBLE lat, dLon::DOUBLE lon,
               dSOG::DOUBLE sog, dCOG::INTEGER cog
        FROM {src}
        WHERE epoch(szMsgSendDT) >= {lead} AND epoch(szMsgSendDT) < {ep1}
          AND dLat IS NOT NULL AND dLon IS NOT NULL AND NOT isnan(dLat) AND NOT isnan(dLon)
          AND dLat BETWEEN 31 AND 40 AND dLon BETWEEN 120 AND 136
        ORDER BY ep, code""").df()
    print(f"원본 {len(raw):,}행 ({a.session}, {a.start} −{a.lead_min}분 ~ +{a.hours}h)", flush=True)
    LABEL = {}
    if a.labels_dir:
        lab = con.execute(f"""
            SELECT ship_a, ship_b, epoch(t)::BIGINT ep, y_tau::INT y, sid
            FROM read_parquet('{Path(a.labels_dir) / a.session}/*.parquet')
            WHERE epoch(t) >= {ep0 - 10} AND epoch(t) < {ep1 + 10}""").df()
        LABEL = {(r.ship_a, r.ship_b, int(r.ep)): (int(r.y), r.sid) for r in lab.itertuples(index=False)}

    # ③ 저장 준비
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    pf = out / f"stream_{a.session}_{a.tick}s{a.tag}.parquet"
    writer = pq.ParquetWriter(pf, ROW_SCHEMA, compression="zstd")
    ships_w = pq.ParquetWriter(out / f"ships_{a.session}_{a.tick}s{a.tag}.parquet", SHIP_SCHEMA, compression="zstd") if a.ships else None
    rows, ship_rows = [], []
    n_rows = n_judged = 0

    def flush():
        nonlocal n_rows, n_judged
        if ship_rows and ships_w is not None:
            ships_w.write_table(pa.Table.from_pandas(pd.DataFrame(ship_rows, columns=SHIP_SCHEMA.names), schema=SHIP_SCHEMA, preserve_index=False))
            ship_rows.clear()
        if rows:
            df = pd.DataFrame(rows, columns=ROW_SCHEMA.names)
            writer.write_table(pa.Table.from_pandas(df, schema=ROW_SCHEMA, preserve_index=False))
            n_rows += len(df); n_judged += int((df.g0 >= 0).sum())
            rows.clear()

    # ② 넣기 — 틱 t 마다 수신 시각 ≤ t 인 메시지를 push 한 뒤 tick(t). 리드 구간 틱은 이력만 쌓음(위상은 창 시작에 맞춤)
    ep_arr = raw.ep.to_numpy(); code_arr = raw.code.to_numpy(); lat_arr = raw.lat.to_numpy(); lon_arr = raw.lon.to_numpy()
    sog_arr = raw.sog.to_numpy(); cog_arr = raw.cog.to_numpy()
    ptr = 0
    all_ticks = range(ep0 - ((ep0 - lead) // a.tick) * a.tick, ep1, a.tick)
    for k, t in enumerate(all_ticks):
        while ptr < len(ep_arr) and ep_arr[ptr] <= t:
            cg = int(cog_arr[ptr])
            eng.push(code_arr[ptr], int(ep_arr[ptr]), lat_arr[ptr], lon_arr[ptr], sog_arr[ptr],
                     np.nan if cg == COG_SENTINEL else cg / 10.0)       # 원본 COG 는 0.1도 단위, 3600 = 측정불가
            ptr += 1
        record = t >= ep0
        r_, s_ = eng.tick(t, record=record, ships=ships_w is not None)
        g = int(round(t / eng.grid)) * eng.grid
        for row in r_:
            yv, sid = LABEL.get((row[1], row[2], g), (-9, None))
            rows.append((*row[:3], sid, yv, *row[3:]))
        ship_rows.extend(s_)
        if k % FLUSH_TICKS == 0:
            flush()
        if k % 1200 == 0:
            print(f"  틱 {k}/{len(all_ticks)}  {pd.Timestamp(t, unit='s')}  선박 {eng.n_act}  쌍(8nm) {eng.n_cand}  경과 {time.time()-t0:.0f}s", flush=True)
    flush(); writer.close()
    if ships_w is not None:
        ships_w.close()
    el = time.time() - t0
    print(f"완료: 틱 {len(all_ticks)} (리드 포함)  판정 틱 {eng.n_pred_ticks}  추론 {eng.n_scored:,}  거부 {eng.rej}  "
          f"{el:.0f}s (틱당 {1000*el/len(all_ticks):.0f}ms)")
    print(f"6nm 안 쌍·틱 {n_rows:,}  판정 {n_judged:,} ({100*n_judged/max(n_rows, 1):.1f}%)")
    print(f"판정 표 저장 {pf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
