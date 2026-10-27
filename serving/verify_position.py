"""정제 토픽(ais.position) 확인 — 해독 서비스가 넣은 정제 행을, 같은 원문을 파일에서 바로 정제한 결과와 한 건씩 대조합니다.

정답 만들기: 원문 토픽(ais.raw)에 들어 있는 줄(헤더 src = 원본 파일:줄)을 그 순서대로 원본 파일에서 다시 읽어
             Kafka 없이 정제기(refine.Refiner)에 넣습니다. 시작 제원은 해독 서비스와 같은 --seed · --seed-before.
대조할 것:   정제 토픽을 처음부터 끝까지 읽어
    개수     정답 행이 모두 있는가 (빠짐) / 정답에 없는 행이 있는가 (남음)
    중복     같은 원본 줄의 행이 두 번 이상 있는가 — 해독 서비스는 재시작 때 이미 내보낸 행을 건너뛰므로 0 이어야 함
             (중복이 있으면 그 행들끼리 내용이 같은지도 따로 셈)
    내용     값(JSON 열 전부) · 키(MMSI) · 메시지 시각(수신 시각)이 정답과 같은가
    복원     받는 쪽이 값을 되돌렸을 때(refine.from_value) 정제기가 만든 행과 비트까지 같은가
    순서     처음 나온 순서가 정답 순서와 같은가 / 오프셋이 빈틈없이 이어지는가

사용 (저장소 루트에서):
    python verify_position.py
    python verify_position.py --seed out/static/counts --seed-before 20260108
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from confluent_kafka import OFFSET_BEGINNING, Consumer, TopicPartition

from vts_realtime.raw import DATA_DIR, parse
from vts_realtime.refine import Refiner, from_value, to_value


def read_topic(bootstrap: str, topic: str):
    """토픽 전체를 처음부터 끝 오프셋까지 — (오프셋, 키, 값, 메시지 시각, src) 목록."""
    c = Consumer({"bootstrap.servers": bootstrap, "group.id": f"verify-pos-{int(time.time() * 1000)}",
                  "auto.offset.reset": "earliest", "enable.auto.commit": False})
    parts = sorted(c.list_topics(topic, timeout=10).topics[topic].partitions)
    if parts != [0]:
        raise SystemExit(f"[error] {topic} 파티션이 {parts} — 이 확인기는 파티션 1개를 가정합니다")
    lo, hi = c.get_watermark_offsets(TopicPartition(topic, 0), timeout=10)
    out = []
    if hi > lo:
        c.assign([TopicPartition(topic, 0, OFFSET_BEGINNING)])
        idle = time.monotonic()
        while not out or out[-1][0] < hi - 1:
            m = c.poll(1.0)
            if m is None:
                if time.monotonic() - idle > 15:
                    print(f"[경고] {topic}: 15초 동안 메시지가 없어 멈춤 ({len(out):,}/{hi - lo:,})"); break
                continue
            if m.error():
                print(f"[오류] {m.error()}"); continue
            idle = time.monotonic()
            src = dict(m.headers() or []).get("src", b"").decode()
            out.append((m.offset(), m.key(), m.value(), m.timestamp()[1], src))
    c.close()
    return lo, hi, out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="ais.raw")
    ap.add_argument("--dst", default="ais.position")
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--data-dir", default=str(DATA_DIR), help="원본 원문 폴더")
    ap.add_argument("--seed", default=None, help="해독 서비스와 같은 시작 제원 폴더")
    ap.add_argument("--seed-before", default=None)
    a = ap.parse_args()

    t0 = time.time()
    lo_r, hi_r, raw = read_topic(a.bootstrap, a.src)
    lo_p, hi_p, pos = read_topic(a.bootstrap, a.dst)
    print(f"{a.src}: 오프셋 {lo_r:,}~{hi_r - 1:,} ({len(raw):,}건)   {a.dst}: 오프셋 {lo_p:,}~{hi_p - 1:,} ({len(pos):,}건)")
    if lo_r != 0:
        print(f"[주의] {a.src} 앞부분(0~{lo_r - 1:,})이 지워져 있어 정답의 시작 상태가 해독 서비스와 다를 수 있습니다")

    # 정답 — 원본 파일에서 같은 줄을 같은 순서로 다시 읽어 Kafka 없이 정제
    ref = Refiner()
    if a.seed:
        n = ref.seed(Path(a.seed), a.seed_before)
        print(f"시작 제원: {a.seed_before} 이전 {n}일")
    cache = {}
    expect = []                        # (src, 값 bytes, 키, 시각)
    exp_obj = {}                       # src -> 정제기가 만든 행 그대로 (값 복원 검사용)
    for _off, _k, _v, _ts, src in raw:
        name, _, ln = src.partition(":")
        if name not in cache:
            cache[name] = (Path(a.data_dir) / name).read_bytes().splitlines()
        p = parse(cache[name][int(ln) - 1])
        for r in ref.feed(p[0], p[2], p[1]):
            expect.append((src, to_value(r), r.code.encode(), r.rx_ms)); exp_obj[src] = r

    bad = Counter(); ex = {}
    seen = Counter(s for *_, s in pos)
    first = {}
    prev = None
    for off, k, v, ts, src in pos:
        if prev is not None and off != prev + 1:
            bad["오프셋 건너뜀"] += 1; ex.setdefault("오프셋 건너뜀", (prev, off))
        prev = off
        if src in first:
            if first[src][:3] != (k, v, ts):
                bad["중복인데 내용 다름"] += 1; ex.setdefault("중복인데 내용 다름", src)
            continue
        first[src] = (k, v, ts, len(first))
    want = {s: (v, k, ts, i) for i, (s, v, k, ts) in enumerate(expect)}
    for s, (v, k, ts, i) in want.items():
        got = first.get(s)
        if got is None:
            bad["빠짐"] += 1; ex.setdefault("빠짐", s); continue
        gk, gv, gts, gi = got
        if gv != v and json.loads(gv) != json.loads(v):
            bad["값 다름"] += 1; ex.setdefault("값 다름", (s, gv, v))
        if from_value(gv) != exp_obj[s]:          # 받는 쪽(판정 서비스)이 되돌린 값 = 정제기가 만든 값 (비트까지)
            bad["복원 다름"] += 1; ex.setdefault("복원 다름", (s, from_value(gv), exp_obj[s]))
        if gk != k:
            bad["키 다름"] += 1; ex.setdefault("키 다름", (s, gk, k))
        if gts != ts:
            bad["시각 다름"] += 1; ex.setdefault("시각 다름", (s, gts, ts))
        if gi != i:
            bad["순서 다름"] += 1; ex.setdefault("순서 다름", (s, gi, i))
    extra = [s for s in first if s not in want]
    if extra:
        bad["남음"] = len(extra); ex["남음"] = extra[0]
    dup = sum(n - 1 for n in seen.values() if n > 1)

    print(f"\n정답 행 {len(expect):,}  정제 토픽 행 {len(pos):,} (서로 다른 원본 줄 {len(first):,}, 중복 {dup:,})")
    if expect:
        vals = [json.loads(v) for _, v, _, _ in expect]
        n_l = sum(1 for d in vals if d["loa"] is not None); n_t = sum(1 for d in vals if d["target"])
        print(f"  길이 아는 행 {n_l:,} ({n_l / len(vals):.1%})  관제대상 행 {n_t:,} ({n_t / len(vals):.1%})  "
              f"배 {len({d['code'] for d in vals}):,}척")
    for check in ("값 다름", "복원 다름", "키 다름", "시각 다름", "순서 다름", "빠짐", "남음", "오프셋 건너뜀", "중복인데 내용 다름"):
        n = bad.get(check, 0)
        print(f"  {'통과' if n == 0 else '실패'}  {check}: {n:,}" + (f"   예: {ex[check]}" if check in ex else ""))
    print(f"  {'실패' if dup else '통과'}  중복: {dup:,}" + ("  (재시작 때 이미 내보낸 행을 다시 내보냄)" if dup else ""))
    print(f"({time.time() - t0:.1f}초)")
    return 0 if not bad and not dup else 1


if __name__ == "__main__":
    raise SystemExit(main())
