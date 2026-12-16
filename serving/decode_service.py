"""해독 서비스 — 원문 토픽(ais.raw)을 읽어 정제(refine.Refiner)하고, 정제 행을 정제 토픽(ais.position)에 넣습니다.

    ais.raw (원문 그대로, key = 수신기)  →  [해독 서비스]  →  ais.position (정제 행 JSON, key = MMSI)

정제 토픽 메시지
    key        MMSI
    value      정제 행 JSON (열은 refine.py) — 위치 보고 한 건 + 그 시점까지 받은 제원
    timestamp  원래 수신 시각 (원문 메시지의 timestamp 그대로)
    header src 원본 파일:줄 번호 (원문 메시지의 것을 그대로 옮김 — 재생 데이터 검증용, 실제 수신 원문에는 없음)
    header raw 이 행을 만든 원문 메시지의 '파티션:오프셋' — 재시작 때 어디까지 내보냈는지 찾는 데 씀

이어 읽기와 재시작 (원문·정제 토픽 모두 파티션 1개, 해독 서비스 1대를 가정)
    상태 파일(--state, JSON 하나)에 '여기까지 처리함'(원문 토픽 오프셋)과 그때의 정제기 상태(제원 개수·같은 초 거름)를
    함께 저장합니다. 저장 순서: 정제 토픽 flush → 상태 파일 교체(한 번에) → 컨슈머 그룹 커밋(LAG 확인용).
    다시 켜면 상태 파일의 오프셋부터 읽으므로 제원 상태와 읽는 위치가 늘 맞습니다.
    마지막 저장 뒤에 죽었다면 그 뒤 원문을 다시 처리하게 되는데, 정제 토픽의 마지막 행(header raw)을 보고
    그 원문 오프셋까지는 정제기 상태만 다시 쌓고 행은 내보내지 않습니다 — 정제 토픽에 같은 행이 두 번 들어가지 않습니다.
    상태 파일이 없으면 --seed 의 날짜별 제원 개수(static_days 출력) 중 --seed-before 이전 날짜로 시작 상태를 채웁니다.
    상태 파일이 없는데 정제 토픽에 행이 있으면 시작하지 않습니다(다른 실행의 결과와 섞이지 않게 — 토픽을 비우고 다시).

사용 (저장소 루트에서):
    python decode_service.py                                   # 계속 돎 (Ctrl+C 로 멈추면 저장하고 끝냄)
    python decode_service.py --idle-exit 10                    # 10초 동안 새 메시지가 없으면 저장하고 끝냄 (시험용)
    python decode_service.py --seed out/static/counts --seed-before 20260108 --idle-exit 10
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path

from confluent_kafka import OFFSET_BEGINNING, Consumer, Producer, TopicPartition

from vts_realtime.refine import Refiner, to_value

REPO = Path(__file__).resolve().parent


def save_state(path: Path, topic: str, offsets: dict, ref: Refiner) -> None:
    d = ref.state()
    d.update(topic=topic, offsets={str(p): o for p, o in offsets.items()}, saved_at=time.time())
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False))
    os.replace(tmp, path)                     # 한 번에 교체 — 쓰다가 죽어도 이전 상태 파일이 남음


def last_raw_offset(bootstrap: str, topic: str):
    """정제 토픽 마지막 행의 header raw → (원문 파티션, 오프셋). 토픽이 비었으면 None."""
    c = Consumer({"bootstrap.servers": bootstrap, "group.id": f"decode-tail-{int(time.time() * 1000)}",
                  "enable.auto.commit": False})
    try:
        lo, hi = c.get_watermark_offsets(TopicPartition(topic, 0), timeout=10)
        if hi <= lo:
            return None
        c.assign([TopicPartition(topic, 0, hi - 1)])
        for _ in range(30):
            m = c.poll(1.0)
            if m is not None and not m.error():
                p, _, o = dict(m.headers() or []).get("raw", b"").decode().partition(":")
                if not o:
                    raise SystemExit(f"[error] {topic} 마지막 행에 header raw 가 없습니다 — 이 서비스가 만든 토픽이 아닙니다")
                return int(p), int(o)
        raise SystemExit(f"[error] {topic} 마지막 행을 읽지 못했습니다")
    finally:
        c.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="ais.raw", help="원문 토픽")
    ap.add_argument("--dst", default="ais.position", help="정제 토픽")
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--group", default="decode", help="컨슈머 그룹 (LAG 확인용 커밋)")
    ap.add_argument("--state", default=str(REPO / "out" / "decode" / "state.json"), help="상태 파일")
    ap.add_argument("--seed", default=None, help="상태 파일이 없을 때 시작 제원을 채울 날짜별 개수 폴더 (static_days 의 counts)")
    ap.add_argument("--seed-before", default=None, help="이 날짜(YYYYMMDD)보다 이른 개수만 씀")
    ap.add_argument("--checkpoint-sec", type=float, default=5.0, help="이 간격(초)마다 저장")
    ap.add_argument("--checkpoint-msgs", type=int, default=5000, help="원문 이만큼마다 저장")
    ap.add_argument("--idle-exit", type=float, default=0, help="이 시간(초) 동안 새 메시지가 없으면 저장하고 끝냄. 0 = 계속 돎")
    ap.add_argument("--max-msgs", type=int, default=0, help="원문 이만큼 처리하면 저장하고 끝냄 (시험용). 0 = 제한 없음")
    ap.add_argument("--crash-after", type=int, default=0, help="시험용: 원문 이만큼 처리하면 저장 없이 바로 죽음")
    a = ap.parse_args()

    state_path = Path(a.state); state_path.parent.mkdir(parents=True, exist_ok=True)
    ref = Refiner()
    consumer = Consumer({"bootstrap.servers": a.bootstrap, "group.id": a.group,
                         "auto.offset.reset": "earliest", "enable.auto.commit": False})
    producer = Producer({"bootstrap.servers": a.bootstrap, "acks": "all", "enable.idempotence": True, "linger.ms": 5})
    parts = sorted(consumer.list_topics(a.src, timeout=10).topics[a.src].partitions)
    topics = consumer.list_topics(timeout=10).topics
    if a.dst not in topics:
        raise SystemExit(f"[error] 정제 토픽 {a.dst} 이 없습니다 — README 의 토픽 만들기 참고")
    if parts != [0] or sorted(topics[a.dst].partitions) != [0]:
        raise SystemExit("[error] 원문·정제 토픽은 파티션 1개여야 합니다 (재시작 때 어디까지 내보냈는지 찾는 방식이 이를 가정)")
    done = last_raw_offset(a.bootstrap, a.dst)          # 정제 토픽에 이미 내보낸 마지막 행의 원문 위치

    if state_path.exists():
        d = json.loads(state_path.read_text())
        if d.get("topic") != a.src:
            raise SystemExit(f"[error] 상태 파일의 토픽({d.get('topic')})이 {a.src} 가 아닙니다")
        ref.load_state(d)
        start = {int(p): o for p, o in d["offsets"].items()}
        print(f"상태 파일에서 이어 감: 오프셋 {start}, 제원 아는 배 {len(ref.specs.loa):,}척", flush=True)
    else:
        if done is not None:
            raise SystemExit(f"[error] 상태 파일이 없는데 {a.dst} 에 이미 행이 있습니다 (마지막 원문 위치 {done}) — "
                             "다른 실행의 결과와 섞이지 않도록 정제 토픽을 비우거나 상태 파일을 찾으세요")
        start = {p: OFFSET_BEGINNING for p in parts}
        if a.seed:
            if not a.seed_before:
                raise SystemExit("[error] --seed 에는 --seed-before 가 필요합니다")
            n = ref.seed(Path(a.seed), a.seed_before)
            print(f"시작 제원: {a.seed} 의 {a.seed_before} 이전 {n}일 → 제원 아는 배 {len(ref.specs.loa):,}척", flush=True)
        print("상태 파일 없음 — 원문 토픽 처음부터", flush=True)
    consumer.assign([TopicPartition(a.src, p, start.get(p, OFFSET_BEGINNING)) for p in parts])

    stat = {"ok": 0, "err": 0}

    def on_delivery(err, msg):
        stat["err" if err else "ok"] += 1

    stop = {"flag": False}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.update(flag=True))

    nxt = {p: o for p, o in start.items() if o >= 0}     # 파티션별 '다음에 읽을 오프셋' (처리 끝난 위치)
    mute = done[1] if done is not None else -1           # 이 원문 오프셋까지는 이미 내보냄 — 상태만 다시 쌓음
    if mute >= 0 and mute >= start.get(0, 0):
        print(f"정제 토픽에 원문 오프셋 {mute:,}까지의 행이 이미 있음 — 그 앞은 다시 정제만 하고 내보내지 않음", flush=True)
    n_in = n_out = n_mute = 0
    since_ck = 0
    t0 = last_ck = last_log = time.monotonic(); idle_since = t0

    def checkpoint():
        nonlocal since_ck, last_ck
        producer.flush(30)
        if stat["err"]:
            raise SystemExit(f"[error] 정제 토픽 전송 실패 {stat['err']}건 — 저장하지 않고 멈춥니다")
        if nxt:
            save_state(state_path, a.src, nxt, ref)
            consumer.commit(offsets=[TopicPartition(a.src, p, o) for p, o in nxt.items()], asynchronous=False)
        since_ck = 0; last_ck = time.monotonic()

    print(f"{a.src} → {a.dst}  (그룹 {a.group}, 상태 {state_path})", flush=True)
    while not stop["flag"]:
        msgs = consumer.consume(num_messages=500, timeout=1.0)
        now = time.monotonic()
        if not msgs:
            if a.idle_exit and now - idle_since >= a.idle_exit:
                print(f"{a.idle_exit:g}초 동안 새 메시지 없음 — 저장하고 끝냄", flush=True)
                break
        for m in msgs:
            if m.error():
                print(f"[오류] {m.error()}", flush=True); continue
            ts = m.timestamp()[1]
            headers = [(k, v) for k, v in (m.headers() or []) if k != "raw"] + [("raw", f"{m.partition()}:{m.offset()}".encode())]
            muted = m.offset() <= mute
            for r in ref.feed(ts, m.value(), m.key() or b""):
                if muted:
                    n_mute += 1; continue
                producer.produce(a.dst, key=r.code.encode(), value=to_value(r), timestamp=r.rx_ms,
                                 headers=headers, on_delivery=on_delivery)
                n_out += 1
            producer.poll(0)
            nxt[m.partition()] = m.offset() + 1
            n_in += 1; since_ck += 1
            if a.crash_after and n_in >= a.crash_after:
                producer.flush(30)                       # 이미 만든 행은 토픽에 들어간 채로 — 다시 켜면 중복이 생기는 상황
                print(f"시험용 강제 종료: 원문 {n_in:,}건 처리, 마지막 저장 이후 것은 저장 안 됨", flush=True)
                os._exit(3)
            if a.max_msgs and n_in >= a.max_msgs:
                stop["flag"] = True; break
        if msgs:
            idle_since = now
        if since_ck >= a.checkpoint_msgs or (since_ck and now - last_ck >= a.checkpoint_sec):
            checkpoint()
        if now - last_log >= 5:
            lag = sum(consumer.get_watermark_offsets(TopicPartition(a.src, p), timeout=5)[1] - o
                      for p, o in nxt.items())
            print(f"  원문 {n_in:,} → 정제 행 {n_out:,}  (제원 아는 배 {len(ref.specs.loa):,}척, 남은 원문 {lag:,})", flush=True)
            last_log = now
    checkpoint()
    consumer.close()
    st = ref.stat
    el = time.monotonic() - t0
    print(f"끝: 원문 {n_in:,} → 정제 행 {n_out:,} (전송 확인 {stat['ok']:,}, 실패 {stat['err']})  {el:.1f}초"
          + (f"  — 이미 내보낸 행이라 건너뜀 {n_mute:,}" if n_mute else ""))
    print("  해독 누계: " + " · ".join(f"{k} {v:,}" for k, v in st.most_common()))
    print(f"  읽은 위치 {nxt}  상태 저장 {state_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
