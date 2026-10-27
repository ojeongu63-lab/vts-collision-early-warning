"""판정 서비스 — 정제 토픽(ais.position)을 읽어 판정기로 3초마다 판정하고, 틱마다 '지금 걸려 있는 경보 목록' 한 건을
경보 토픽(ais.alert)에 냅니다.

    ais.position (정제 행 JSON, key = MMSI)  →  [판정 서비스: 틱 구동기 → 판정기]  →  ais.alert (틱마다 경보 목록 JSON 한 건)

판정은 run_file 과 같은 틱 구동기·판정기(실시간 제원 방식)를 씁니다. 정제 행에 붙어 온 '그 시점까지 받은 제원'을 그대로 넘기므로
같은 정제 행을 같은 순서로 넣으면 run_file --source raw 와 같은 판정이 나옵니다.

경보 토픽 메시지 — 틱마다 한 건, 경보가 없어도 냄 (빈 목록 = 지금 경보 없음)
    key        없음
    value      {"t": 틱 시각(vts 규약 초), "time": "2026-01-08 09:00:03",
                "ships": 활성 선박 수, "pairs": 6nm 안 쌍 수, "judged": 그중 모델로 판정한 쌍 수,
                "alerts": [{"a", "b", "grade", "g0", "g1", "r0", "r1", "rng_nm", "dcpa_nm", "tcpa_min", "land"}, ...]}
               alerts 는 등급(두 방향 중 높은 쪽)이 1 이상(Warning·Alarm·Emergency)인 쌍 — 등급 높은 순, 같으면 가까운 순
    timestamp  틱 시각 (진짜 epoch ms)
    header pos 이 틱을 낼 때까지 판정기에 넣은 정제 토픽 위치 '파티션:다음 오프셋' (재시작 이어 하기에 쓸 값)

전체 판정 표 (--table) — 6nm 안의 모든 쌍·틱(판정 못 한 쌍 포함)을 run_file 과 같은 형식의 parquet 로도 씁니다. 대조·사후 분석용.
재시작하면 이어 쓰지 않고 새 파일에 씁니다(이미 있는 파일이면 시작하지 않음).

틱은 메시지 시각으로 돕니다(driver.py). 틱 t 는 수신 시각이 t 를 넘는 정제 행이 와야 돌므로, 수신이 끊기면
마지막 틱이 나오지 않은 채 기다립니다(벽시계로 틱을 미는 수신 감시는 아직 없음).

재시작 이어 하기 — 상태 파일 없이 경보 토픽만 봅니다
    경보 토픽의 마지막 메시지가 '여기까지 냄'(틱 t). 다시 켜면 t 의 20분 전(REPLAY_SEC) 정제 행부터 판정기에 다시 넣어
    상태를 복원하고(그동안의 틱은 판정만 하고 내지 않음), t 다음 틱부터 냅니다. 판정기의 기억은 쌍 이력 10분(60칸)과
    배 상태뿐이라, 이력 10분 앞에서 배 상태가 끊기지 않은 실행과 같아져 있으면 됩니다. 배 상태가 같아지는 데 최대 약 8분:
    다시 넣은 첫 행이 튄 위치면 앞 위치가 없어 그대로 받고, 그 뒤 300초 동안은 정상 위치를 점프로 거른 뒤 같아짐
    (+ 정지 유예 180초). 그래서 10분 + 8분에 여유를 둔 20분입니다.
    죽기 전에 브로커까지 못 간 틱은 마지막 메시지에 들지 않으므로 다시 냅니다 — 빠지거나 두 번 나가는 틱이 없습니다.
    예외: 육지 가로지름(land)은 쌍마다 5틱에 한 번 다시 재는데, 재는 틱이 재시작 뒤 달라져 바뀌는 순간 몇 틱이 다를 수 있습니다.

사용 (저장소 루트에서):
    python judge_service.py                                                    # 계속 돎 (Ctrl+C 로 멈춤, 다시 켜면 이어 감)
    python judge_service.py --src ais.position.t0108 --dst ais.alert.t0108 \\
        --start "2026-01-08 00:00" --end "2026-01-08 01:00" --table out/judge/stream_t0108_1h.parquet
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from confluent_kafka import OFFSET_BEGINNING, OFFSET_END, Consumer, Producer, TopicPartition

from vts.stream import FLUSH_TICKS, MOV_HOLD, ROW_SCHEMA
from vts.stream import ROOT as VTS
from vts_realtime.ais import KST_SEC
from vts_realtime.driver import Driver
from vts_realtime.engine import Engine
from vts_realtime.refine import from_value

REPO = Path(__file__).resolve().parent
NEVER = 2 ** 62         # --end 가 없을 때의 틱 끝 — 계속 돎
END_MARGIN = 60         # --end: 끝 시각을 이만큼(초) 지난 행이 오면 더 읽지 않음 (그 사이 순서가 조금 뒤바뀐 행까지는 받음)
REPLAY_SEC = 1200       # 재시작: 마지막으로 낸 틱의 이만큼 전 정제 행부터 다시 넣음 — 이력 10분 + 배 상태가 같아지는 데 최대 약 8분


def last_alert(bootstrap: str, topic: str):
    """경보 토픽 마지막 메시지의 틱 시각(vts 규약 초). 토픽이 비었으면 None."""
    c = Consumer({"bootstrap.servers": bootstrap, "group.id": f"judge-tail-{int(time.time() * 1000)}",
                  "enable.auto.commit": False})
    try:
        lo, hi = c.get_watermark_offsets(TopicPartition(topic, 0), timeout=10)
        if hi <= lo:
            return None
        c.assign([TopicPartition(topic, 0, hi - 1)])
        for _ in range(30):
            m = c.poll(1.0)
            if m is not None and not m.error():
                return int(json.loads(m.value())["t"])
        raise SystemExit(f"[error] {topic} 마지막 메시지를 읽지 못했습니다")
    finally:
        c.close()


def f32(v) -> float | None:
    """판정 표의 float32 열을 JSON 에 짧은 표기로 (정제 행과 같은 규칙). NaN 은 null."""
    return None if v is None or math.isnan(v) else float(str(np.float32(v)))


def alert_value(t: int, rows: list, n_ships: int) -> tuple[bytes, int]:
    """틱 하나의 판정 행(engine.ROW_COLS) → 경보 토픽 value, 경보 쌍 수."""
    al, judged = [], 0
    for ep, a, b, r0, r1, g0, g1, dcpa, tcpa, rng, land, scope, fill, rr, rs in rows:
        judged += g0 >= 0
        g = max(g0, g1)
        if g >= 1:
            al.append({"a": a, "b": b, "grade": g, "g0": g0, "g1": g1, "r0": f32(r0), "r1": f32(r1),
                       "rng_nm": f32(rng), "dcpa_nm": f32(dcpa), "tcpa_min": f32(tcpa), "land": land})
    al.sort(key=lambda x: (-x["grade"], x["rng_nm"], x["a"], x["b"]))
    d = {"t": t, "time": str(pd.Timestamp(t, unit="s")), "ships": n_ships, "pairs": len(rows), "judged": judged, "alerts": al}
    return json.dumps(d, ensure_ascii=False, separators=(",", ":")).encode(), len(al)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="ais.position", help="정제 토픽")
    ap.add_argument("--dst", default="ais.alert", help="경보 토픽")
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--group", default="judge", help="컨슈머 그룹 (LAG 확인용 커밋)")
    ap.add_argument("--start", default=None, help="첫 틱 시각(원본 시각 = KST, 예: '2026-01-08 00:00') — 그 시각의 행부터 읽음. "
                                                  "생략하면 토픽 처음부터, 첫 틱은 첫 행 시각을 틱 간격으로 올린 시각")
    ap.add_argument("--end", default=None, help="이 시각 전까지만 틱을 돌리고 끝냄 (시험·대조용). 생략하면 계속 돎")
    ap.add_argument("--table", default=None, help="전체 판정 표 parquet 경로 (6nm 안 모든 쌍·틱). 생략하면 쓰지 않음")
    ap.add_argument("--tick", type=int, default=3)
    ap.add_argument("--model", default=str(VTS / "models/tcn_B_actual"), help="체크포인트 폴더 (best.pt + thresholds_op.json)")
    ap.add_argument("--dataset", default=str(VTS / "data/dataset_actual"), help="학습셋 spec.json 폴더 (피처·T·min_fill)")
    ap.add_argument("--land-every", type=int, default=5, help="육지 가로지름 재판정 간격(틱)")
    ap.add_argument("--mov-hold", type=float, default=MOV_HOLD, help="정지 유예(초)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--idle-exit", type=float, default=0, help="이 시간(초) 동안 새 메시지가 없으면 끝냄. 0 = 계속 돎")
    ap.add_argument("--crash-after-ticks", type=int, default=0,
                    help="시험용: 이번 실행에서 틱을 이만큼 내면 바로 죽음 (낸 경보는 브로커에, 판정 표는 닫아서 대조할 수 있게)")
    a = ap.parse_args()
    if a.table and Path(a.table).exists():
        raise SystemExit(f"[error] 판정 표 {a.table} 이 이미 있습니다 — 재시작이면 새 경로를 주세요 (덮어쓰지 않음)")

    spec = json.loads((Path(a.dataset) / "spec.json").read_text())
    eng = Engine(Path(a.model), spec, None, tick=a.tick, mov_hold=a.mov_hold, land_every=a.land_every, amp=not a.no_amp)
    print(f"모델 {eng.model.name}  임계 {eng.model.th.tolist()}  이력 하한 {eng.min_fill:.0%}  정지 유예 {eng.hold:.0f}초  "
          f"device {eng.dev}  제원: 정제 행에 붙은 '그 시점까지 받은 제원'", flush=True)

    consumer = Consumer({"bootstrap.servers": a.bootstrap, "group.id": a.group,
                         "auto.offset.reset": "earliest", "enable.auto.commit": False})
    producer = Producer({"bootstrap.servers": a.bootstrap, "acks": "all", "enable.idempotence": True, "linger.ms": 5})
    topics = consumer.list_topics(timeout=10).topics
    for t in (a.src, a.dst):
        if t not in topics:
            raise SystemExit(f"[error] 토픽 {t} 이 없습니다 — README 의 토픽 만들기 참고")
    if sorted(topics[a.src].partitions) != [0] or sorted(topics[a.dst].partitions) != [0]:
        raise SystemExit("[error] 정제·경보 토픽은 파티션 1개여야 합니다 (틱 구동기가 수신 순서를, 화면이 틱 순서를 가정)")
    ep_start = int(pd.Timestamp(a.start).timestamp()) if a.start else None     # vts 규약 초
    ep_end = int(pd.Timestamp(a.end).timestamp()) if a.end else None
    t_first = rec_from = ep_start   # 첫 틱 · 내기 시작할 틱 — 둘 다 None 이면 첫 행에서 정함
    t_last = last_alert(a.bootstrap, a.dst)                                      # 경보 토픽에 이미 낸 마지막 틱
    if t_last is not None:
        if ep_start is not None and (t_last - ep_start) % a.tick:
            raise SystemExit(f"[error] 경보 토픽의 마지막 틱 {pd.Timestamp(t_last, unit='s')} 이 --start 의 틱 간격과 맞지 않습니다 "
                             "— 처음 실행과 같은 --start·--tick 으로 켜세요")
        rec_from = t_last + a.tick
        if ep_end is not None and rec_from >= ep_end:
            print(f"경보 토픽에 이미 끝 시각 직전 틱({pd.Timestamp(t_last, unit='s')})까지 있습니다 — 할 일 없음"); return 0
        t_first = t_last - (REPLAY_SEC // a.tick) * a.tick                     # 틱 위상은 그대로
        if ep_start is not None and t_first < ep_start:
            t_first = ep_start                                                   # 시작한 지 REPLAY_SEC 가 안 됐으면 처음부터 다시
        print(f"이어 감: 경보 토픽 마지막 틱 {pd.Timestamp(t_last, unit='s')} — {pd.Timestamp(t_first, unit='s')} 부터 "
              f"정제 행을 다시 넣어 상태를 복원하고 {pd.Timestamp(rec_from, unit='s')} 틱부터 냄", flush=True)
    if t_first is not None:
        off = consumer.offsets_for_times([TopicPartition(a.src, 0, (t_first - KST_SEC) * 1000)], timeout=10)[0].offset
        start = off if off >= 0 else OFFSET_END                                  # 그 시각 이후 행이 아직 없으면 끝에서 기다림
    else:
        start = OFFSET_BEGINNING
    consumer.assign([TopicPartition(a.src, 0, start)])
    where = "처음부터" if start == OFFSET_BEGINNING else f"{pd.Timestamp(t_first, unit='s')} 부터 (오프셋 {start})"
    print(f"{a.src} → {a.dst}  (그룹 {a.group})  {where}" + (f" ~ {a.end} 전까지" if a.end else ""), flush=True)

    # 전체 판정 표 — run_file 과 같은 형식 (라벨 주석 sid·y 는 실시간에 없으므로 None·-9)
    writer, table_rows = None, []
    if a.table:
        Path(a.table).parent.mkdir(parents=True, exist_ok=True)
        writer = pq.ParquetWriter(a.table, ROW_SCHEMA, compression="zstd")
    n = {"rows": 0, "judged": 0, "ticks": 0, "alert_ticks": 0, "alerts": 0, "ok": 0, "err": 0}

    def flush_table():
        if writer is not None and table_rows:
            df = pd.DataFrame(table_rows, columns=ROW_SCHEMA.names)
            writer.write_table(pa.Table.from_pandas(df, schema=ROW_SCHEMA, preserve_index=False))
            n["rows"] += len(df); n["judged"] += int((df.g0 >= 0).sum())
            table_rows.clear()

    def on_delivery(err, msg):
        n["err" if err else "ok"] += 1

    cur = {"pos": 0, "emitted": None, "last": None}   # 지금 넣는 정제 행 오프셋 · 마지막으로 낸 틱의 pos · 그 틱의 경보 수

    def on_tick(t, rows, _ships):
        if t < drv.record_from:        # 재시작 복원 구간 — 이미 낸 틱
            return
        v, na = alert_value(t, rows, eng.n_act)
        producer.produce(a.dst, value=v, timestamp=(t - KST_SEC) * 1000,
                         headers=[("pos", f"0:{cur['pos']}".encode())], on_delivery=on_delivery)
        producer.poll(0)
        cur["emitted"] = cur["pos"]; cur["last"] = (t, na)
        n["ticks"] += 1; n["alert_ticks"] += na > 0; n["alerts"] += na
        if writer is not None:
            table_rows.extend((*r[:3], None, -9, *r[3:]) for r in rows)
            if n["ticks"] % FLUSH_TICKS == 0:
                flush_table()
        if a.crash_after_ticks and n["ticks"] >= a.crash_after_ticks:
            producer.flush(30); flush_table()
            if writer is not None:
                writer.close()
            print(f"시험용 강제 종료: 틱 {n['ticks']:,} 냄 (마지막 {pd.Timestamp(t, unit='s')})", flush=True)
            os._exit(3)

    def commit():
        producer.flush(30)
        if n["err"]:
            raise SystemExit(f"[error] 경보 토픽 전송 실패 {n['err']}건 — 멈춥니다")
        if cur["emitted"] is not None:                 # 판정해서 경보 토픽에 낸 데까지만 '처리함'
            consumer.commit(offsets=[TopicPartition(a.src, 0, cur["emitted"])], asynchronous=False)

    stop = {"flag": False}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.update(flag=True))

    nan = lambda v: np.nan if v is None else v
    drv = None
    nxt = None                     # 다음에 읽을 정제 토픽 오프셋
    n_skip = 0
    finished = False               # --end 를 넉넉히 지난 행을 봄 또는 새 메시지 없음 — 남은 틱을 끝까지 돌려도 됨
    t0 = last_ck = last_log = idle_since = time.monotonic()
    while not stop["flag"] and not finished:
        msgs = consumer.consume(num_messages=500, timeout=1.0)
        now = time.monotonic()
        if not msgs and a.idle_exit and now - idle_since >= a.idle_exit:
            print(f"{a.idle_exit:g}초 동안 새 메시지 없음 — 끝냄", flush=True)
            finished = True
        for m in msgs:
            if m.error():
                print(f"[오류] {m.error()}", flush=True); continue
            nxt = m.offset() + 1
            r = from_value(m.value())
            if ep_start is not None and r.ep < ep_start:
                n_skip += 1; continue
            if ep_end is not None and r.ep >= ep_end:
                n_skip += 1
                if r.ep >= ep_end + END_MARGIN:
                    finished = True; break
                continue
            if drv is None:            # 첫 틱 — --start·재시작으로 정해졌으면 그 시각, 아니면 첫 행 시각을 틱 간격으로 올림
                if t_first is None:
                    t_first = rec_from = -(-r.ep // a.tick) * a.tick
                drv = Driver(eng, t_first, ep_end if ep_end is not None else NEVER, rec_from, on_tick)
            cur["pos"] = m.offset()    # 이 행이 틱을 돌리면, 그 틱은 이 행 앞까지 본 것
            drv.feed(r.code, r.ep, r.lat, r.lon, nan(r.sog), nan(r.cog), r.loa, r.beam, r.target)
        if msgs:
            idle_since = now
        if now - last_ck >= 5:
            commit(); last_ck = now
        if now - last_log >= 5 and cur["last"] is not None:
            lag = consumer.get_watermark_offsets(TopicPartition(a.src, 0), timeout=5)[1] - (nxt or 0)
            t_last, na = cur["last"]
            print(f"  틱 {pd.Timestamp(t_last, unit='s')}  선박 {eng.n_act}  쌍(8nm) {eng.n_cand}  경보 {na}  "
                  f"(낸 틱 {n['ticks']:,}, 남은 정제 행 {lag:,})", flush=True)
            last_log = now

    if drv is not None and finished and ep_end is not None:
        cur["pos"] = nxt               # 끝 시각까지 남은 틱 — 읽은 행을 모두 본 것
        drv.close()
    elif drv is not None:
        print(f"마지막 틱 {pd.Timestamp(drv.t - a.tick, unit='s')} — 그 뒤에 받은 행은 다음 행이 와야 판정됩니다", flush=True)
    commit()
    consumer.close()
    flush_table()
    if writer is not None:
        writer.close()

    el = time.monotonic() - t0
    if drv is None:
        print("판정할 행이 없었습니다"); return 0
    print(f"끝: 틱 {n['ticks']:,} (경보 있는 틱 {n['alert_ticks']:,}, 경보 쌍 누계 {n['alerts']:,})  "
          f"전송 확인 {n['ok']:,}, 실패 {n['err']}  {el:.0f}초 (틱당 {1000 * el / max(n['ticks'], 1):.0f}ms)")
    print(f"  정제 행 {drv.n_msg:,} 넣음 (늦음 {drv.n_late:,}, 창 밖이라 건너뜀 {n_skip:,})  판정기 거부 {eng.rej}")
    if writer is not None:
        print(f"  전체 판정 표 {a.table}: 6nm 안 쌍·틱 {n['rows']:,}  판정 {n['judged']:,} ({100 * n['judged'] / max(n['rows'], 1):.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
