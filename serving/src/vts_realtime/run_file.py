"""파일 실행기 — 파일에서 위치 메시지를 읽어 판정기에 넣고 판정 표를 parquet 로 저장.

판정은 engine.Engine, 틱은 driver.Driver(메시지 시각으로 틱 진행)가 맡고, 이 파일은 읽기·저장만 합니다.
판정 표 형식(열·이름)은 vts.stream 과 같아서 평가 콘솔이 그대로 읽습니다.

입력 (--source)
    parquet  6열 세션 parquet → (수신 시각, 선박) 순 정렬 → 판정기        (vts.stream 과 같은 조회, 공식 세션·옛 방식 세션)
    raw      원문 .data → 줄 해석(raw.parse) → 정제기(refine.Refiner) → 판정기  (도착 순서 그대로 — Kafka 와 같은 길)

제원
    raw      기본은 '그 시점까지 받은 제원' — 정제 행에 붙은 길이·폭·관제대상을 판정기가 받아 씀(판정기의 실시간 제원 방식).
             시작 제원은 --seed 의 날짜별 개수 중 창 시작 날짜(--seed-before) 이전 것. 창이 그날 0시 뒤에 시작하면
             0시부터 원문을 읽어 그 사이 정적 정보를 쌓습니다(위치는 리드 구간부터만 판정기에 넣음).
             바뀐 제원 기록은 specs_<세션>_<틱>s<태그>.parquet.
             --specs 를 주면 그 고정 제원표로 판정 — 실시간 제원과의 차이를 재는 비교용입니다.
    parquet  6열 세션에는 정적 정보가 없으므로 고정 제원표(--specs, 기본 vts 의 ship_specs.parquet)

사용 (vts-realtime 루트에서):
    python -m vts_realtime.run_file --session session_4 --start "2024-02-09 09:00" --hours 1
    python -m vts_realtime.run_file --source raw --session session_16 --start "2026-01-08 09:00" --hours 1
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from vts.stream import COG_SENTINEL, FLUSH_TICKS, MOV_HOLD, ROW_SCHEMA, SHIP_SCHEMA
from vts.stream import ROOT as VTS
from vts_realtime.ais import Decoder, Position
from vts_realtime.driver import Driver
from vts_realtime.engine import Engine
from vts_realtime.raw import DATA_DIR, files_for, read_lines
from vts_realtime.refine import Refiner

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["parquet", "raw"], default="parquet")
    ap.add_argument("--session", default="session_4", help="세션 이름 — parquet 입력 폴더, 라벨 폴더, 출력 파일 이름에 씀")
    ap.add_argument("--start", default=None, help="창 시작(예: '2024-02-09 09:00', 원본 시각 = KST). parquet 는 생략하면 세션 전체")
    ap.add_argument("--hours", type=float, default=1.0, help="창 길이(시간). --start 를 줄 때만")
    ap.add_argument("--tick", type=int, default=3)
    ap.add_argument("--lead-min", type=int, default=15, help="창 시작 전에 미리 밀어 넣을 분(이력 확보)")
    ap.add_argument("--model", default=str(VTS / "models/tcn_B_actual"), help="체크포인트 폴더 (best.pt + thresholds_op.json)")
    ap.add_argument("--dataset", default=str(VTS / "data/dataset_actual"), help="학습셋 spec.json 폴더 (피처·T·min_fill)")
    ap.add_argument("--data-dir", default=str(VTS / "data"), help="parquet 입력: 세션 루트 — <루트>/<세션>/*.parquet (6열)")
    ap.add_argument("--raw-dir", default=str(DATA_DIR), help="raw 입력: 원문 폴더 (시 단위 YYYYMMDDHH00.data)")
    ap.add_argument("--specs", default=None, help="고정 제원표. parquet 입력은 기본 vts 의 ship_specs.parquet, "
                                                  "raw 입력은 생략하면 '그 시점까지 받은 제원'(주면 비교용 고정 표)")
    ap.add_argument("--seed", default=str(REPO / "out/static/counts"), help="raw·실시간 제원: 시작 제원 날짜별 개수 폴더 (static_days 출력)")
    ap.add_argument("--seed-before", default=None, help="이 날짜(YYYYMMDD) 이전 개수만 시작 제원으로. 기본 = 창 시작 날짜")
    ap.add_argument("--no-seed", action="store_true", help="raw·실시간 제원: 빈 제원에서 시작")
    ap.add_argument("--labels-dir", default=None, help="행 주석(y·sid)용 라벨 루트 — 판정엔 안 씀. 생략하면 y=-9")
    ap.add_argument("--out-dir", default=None, help="기본: out/engine (parquet) · out/engine_raw (raw)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--land-every", type=int, default=5, help="육지 가로지름 재판정 간격(틱)")
    ap.add_argument("--mov-hold", type=float, default=MOV_HOLD, help="정지 유예(초)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--ships", action="store_true", help="틱별 선박 위치도 저장 (콘솔 지도용)")
    a = ap.parse_args()
    if a.source == "raw" and not a.start:
        raise SystemExit("[error] raw 입력은 --start 가 필요합니다")

    if a.source == "parquet" and a.specs is None:
        a.specs = str(VTS / "data/static/ship_specs.parquet")
    live = a.source == "raw" and a.specs is None                 # 그 시점까지 받은 제원
    spec = json.loads((Path(a.dataset) / "spec.json").read_text())
    eng = Engine(Path(a.model), spec, None if live else Path(a.specs), tick=a.tick, mov_hold=a.mov_hold,
                 land_every=a.land_every, amp=not a.no_amp)
    print(f"모델 {eng.model.name}  임계 {eng.model.th.tolist()}  이력 하한 {eng.min_fill:.0%}  정지 유예 {eng.hold:.0f}초  "
          f"해안선 선분 {eng.coast.n:,}  device {eng.dev}", flush=True)
    print("제원: " + ("그 시점까지 받은 제원 (정제 행에 붙은 값)" if live else f"고정 제원표 {a.specs}"), flush=True)
    t0 = time.time()

    # 창 — 시각은 vts 규약(KST 벽시계를 UTC 처럼 읽은 epoch 초)
    con = duckdb.connect(); con.execute("SET memory_limit='24GB'")
    src = f"read_parquet('{a.data_dir}/{a.session}/*.parquet')"
    if a.start:
        ep0 = int(pd.Timestamp(a.start).timestamp()); ep1 = ep0 + int(a.hours * 3600)
    else:   # 세션 전체 (parquet)
        lo, hi = con.execute(f"SELECT epoch(min(szMsgSendDT))::BIGINT, epoch(max(szMsgSendDT))::BIGINT FROM {src}").fetchone()
        ep0 = int(lo) // eng.grid * eng.grid; ep1 = int(hi) + 1
        a.start = str(pd.Timestamp(ep0, unit="s")); a.hours = round((ep1 - ep0) / 3600, 2)
    lead = ep0 - a.lead_min * 60
    LABEL = {}
    if a.labels_dir:
        lab = con.execute(f"""
            SELECT ship_a, ship_b, epoch(t)::BIGINT ep, y_tau::INT y, sid
            FROM read_parquet('{Path(a.labels_dir) / a.session}/*.parquet')
            WHERE epoch(t) >= {ep0 - 10} AND epoch(t) < {ep1 + 10}""").df()
        LABEL = {(r.ship_a, r.ship_b, int(r.ep)): (int(r.y), r.sid) for r in lab.itertuples(index=False)}

    # 저장 — 틱마다 판정 행에 라벨 주석(y·sid)을 붙여 모았다가 이어 씀
    out = Path(a.out_dir or REPO / "out" / ("engine" if a.source == "parquet" else "engine_raw")); out.mkdir(parents=True, exist_ok=True)
    pf = out / f"stream_{a.session}_{a.tick}s{a.tag}.parquet"
    writer = pq.ParquetWriter(pf, ROW_SCHEMA, compression="zstd")
    ships_w = pq.ParquetWriter(out / f"ships_{a.session}_{a.tick}s{a.tag}.parquet", SHIP_SCHEMA, compression="zstd") if a.ships else None
    rows, ship_rows = [], []
    n = {"rows": 0, "judged": 0}

    def flush():
        if ship_rows and ships_w is not None:
            ships_w.write_table(pa.Table.from_pandas(pd.DataFrame(ship_rows, columns=SHIP_SCHEMA.names), schema=SHIP_SCHEMA, preserve_index=False))
            ship_rows.clear()
        if rows:
            df = pd.DataFrame(rows, columns=ROW_SCHEMA.names)
            writer.write_table(pa.Table.from_pandas(df, schema=ROW_SCHEMA, preserve_index=False))
            n["rows"] += len(df); n["judged"] += int((df.g0 >= 0).sum())
            rows.clear()

    t_first = ep0 - ((ep0 - lead) // a.tick) * a.tick     # 리드 구간 틱의 위상을 창 시작에 맞춤
    n_ticks = len(range(t_first, ep1, a.tick))

    def on_tick(t, r_, s_):
        g = int(round(t / eng.grid)) * eng.grid
        for row in r_:
            yv, sid = LABEL.get((row[1], row[2], g), (-9, None))
            rows.append((*row[:3], sid, yv, *row[3:]))
        ship_rows.extend(s_)
        k = drv.n_ticks
        if k % FLUSH_TICKS == 0:
            flush()
        if k % 1200 == 0:
            print(f"  틱 {k}/{n_ticks}  {pd.Timestamp(t, unit='s')}  선박 {eng.n_act}  쌍(8nm) {eng.n_cand}  경과 {time.time()-t0:.0f}s", flush=True)

    drv = Driver(eng, t_first, ep1, ep0, on_tick, ships=ships_w is not None)

    # 읽기 → 판정기
    if a.source == "parquet":
        raw = con.execute(f"""
            SELECT SHIP_CODE code, epoch(szMsgSendDT)::BIGINT ep, dLat::DOUBLE lat, dLon::DOUBLE lon,
                   dSOG::DOUBLE sog, dCOG::INTEGER cog
            FROM {src}
            WHERE epoch(szMsgSendDT) >= {lead} AND epoch(szMsgSendDT) < {ep1}
              AND dLat IS NOT NULL AND dLon IS NOT NULL AND NOT isnan(dLat) AND NOT isnan(dLon)
              AND dLat BETWEEN 31 AND 40 AND dLon BETWEEN 120 AND 136
            ORDER BY ep, code""").df()
        print(f"원본 {len(raw):,}행 ({a.session} parquet, {a.start} −{a.lead_min}분 ~ +{a.hours}h)", flush=True)
        for c, ep, la, lo, sg, cg in zip(raw.code.to_numpy(), raw.ep.to_numpy(), raw.lat.to_numpy(), raw.lon.to_numpy(),
                                         raw.sog.to_numpy(), raw.cog.to_numpy()):
            cg = int(cg)
            drv.feed(c, int(ep), la, lo, sg, np.nan if cg == COG_SENTINEL else cg / 10.0)   # 원본 COG 는 0.1도 단위, 3600 = 측정불가
    else:
        start = datetime.strptime(a.start, "%Y-%m-%d %H:%M")
        read_from = start - timedelta(minutes=a.lead_min)
        if live:
            ref = Refiner()
            if not a.no_seed:
                before = a.seed_before or f"{start:%Y%m%d}"
                n_days = ref.seed(Path(a.seed), before)
                read_from = min(read_from, datetime.strptime(before, "%Y%m%d"))   # 그날 0시부터의 정적 정보도 쌓음
                print(f"시작 제원: {a.seed} 의 {before} 이전 {n_days}일 → 제원 아는 배 {len(ref.specs.loa):,}척, "
                      f"원문은 {read_from:%Y-%m-%d %H:%M} 부터 읽음", flush=True)
            dec = ref.dec
        else:
            dec = Decoder()
        files = files_for(Path(a.raw_dir), read_from, start + timedelta(hours=a.hours))
        if not files:
            raise SystemExit(f"[error] {a.raw_dir} 에 그 시간의 원문 파일이 없습니다")
        print(f"원문 파일 {len(files)}개 ({files[0].name} ~ {files[-1].name}), {a.start} −{a.lead_min}분 ~ +{a.hours}h", flush=True)
        nan = lambda v: np.nan if v is None else v
        for ts_ms, rcv, sentence, _src in read_lines(files):
            if live:
                for r in ref.feed(ts_ms, sentence, rcv):
                    if lead <= r.ep < ep1:
                        drv.feed(r.code, r.ep, r.lat, r.lon, nan(r.sog), nan(r.cog), r.loa, r.beam, r.target)
            else:
                for p in dec.feed(ts_ms, sentence, rcv):
                    if isinstance(p, Position) and lead <= p.ep < ep1:
                        drv.feed(p.code, p.ep, p.lat, p.lon, p.sog, p.cog)
        print(f"해독: 문장 {dec.stat['문장']:,} → 위치 {dec.stat['위치']:,} (창 안 {drv.n_msg:,})  거른 것 "
              + " · ".join(f"{k} {v:,}" for k, v in dec.stat.most_common() if k not in ("문장", "위치", "정적")), flush=True)
    drv.close()
    if live:
        lf = out / f"specs_{a.session}_{a.tick}s{a.tag}.parquet"
        pd.DataFrame(eng.spec_log, columns=["ep", "code", "loa", "beam", "target"]).to_parquet(lf, index=False)
        print(f"제원 바뀐 기록 {len(eng.spec_log):,}건 (판정기가 아는 배: 길이 {len(eng.LOA):,}척 · 관제대상 {len(eng.TGT):,}척) → {lf}", flush=True)

    flush(); writer.close()
    if ships_w is not None:
        ships_w.close()
    el = time.time() - t0
    print(f"완료: 틱 {drv.n_ticks} (리드 포함)  메시지 {drv.n_msg:,} (늦음 {drv.n_late:,})  판정 틱 {eng.n_pred_ticks}  추론 {eng.n_scored:,}  "
          f"거부 {eng.rej}  {el:.0f}s (틱당 {1000*el/max(drv.n_ticks, 1):.0f}ms)")
    print(f"6nm 안 쌍·틱 {n['rows']:,}  판정 {n['judged']:,} ({100*n['judged']/max(n['rows'], 1):.1f}%)")
    print(f"판정 표 저장 {pf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
