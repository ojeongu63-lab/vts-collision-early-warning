"""재생된 토픽(ais.raw)을 처음부터 끝까지 읽어 원본 파일(vts-test/test_data)과 한 건씩 대조하는 확인용 소비자.

메시지 헤더 src(원본 파일:줄 번호)로 원본 줄을 찾아 다음을 검사합니다.
    내용     키 = 수신기 주소, 값 = NMEA 문장, 메시지 시각 = 수신 시각 이 원본과 같은가
    순서     메시지 순서대로 (파일, 줄 번호)가 계속 증가하는가
    빠짐     파일마다 처음~끝 줄 사이에 빠진 줄이 있는가 / 같은 줄이 두 번 들어왔는가
    오프셋   파티션 안에서 오프셋이 빈틈없이 이어지는가

시작할 때 끝 오프셋을 물어 두고 거기까지만 읽고 멈춥니다(소비자는 원래 새 메시지를 계속 기다리는 프로그램).
기본은 매번 처음부터 읽고 '어디까지 읽었나'를 기록하지 않습니다.
--group 을 주면 그 컨슈머 그룹으로 읽고 끝에 오프셋을 커밋 — 같은 이름으로 다시 돌리면 이어서 읽습니다.

사용 (저장소 루트에서):
    python verify_consumer.py
    python verify_consumer.py --group verify-1     # 두 번 돌려 보면 두 번째는 0건
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from confluent_kafka import OFFSET_BEGINNING, Consumer, TopicPartition

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_producer import DATA_DIR, KST, parse  # noqa: E402  원문 줄 해석은 재생기와 같은 함수


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--topic', default='ais.raw')
    ap.add_argument('--bootstrap', default='localhost:9092')
    ap.add_argument('--data-dir', default=str(DATA_DIR), help='원문 폴더 (재생기와 같은 곳)')
    ap.add_argument('--group', default=None, help='컨슈머 그룹 이름. 주면 이어 읽기 + 끝에 오프셋 커밋')
    a = ap.parse_args()

    consumer = Consumer({
        'bootstrap.servers': a.bootstrap,
        'group.id': a.group or f'verify-oneshot-{int(time.time())}',
        'auto.offset.reset': 'earliest',   # 그룹에 기록된 위치가 없으면 맨 처음부터
        'enable.auto.commit': False,       # 자동 커밋 끔 — 다 읽고 검사가 끝난 뒤에만 직접 커밋
    })
    parts = sorted(consumer.list_topics(a.topic, timeout=10).topics[a.topic].partitions)
    tps = [TopicPartition(a.topic, p) for p in parts]
    if a.group:
        committed = {tp.partition: tp.offset for tp in consumer.committed(tps, timeout=10)}
        start = {p: (o if o >= 0 else OFFSET_BEGINNING) for p, o in committed.items()}
    else:
        start = {p: OFFSET_BEGINNING for p in parts}
    end = {}
    for tp in tps:
        lo, hi = consumer.get_watermark_offsets(tp, timeout=10)   # (가장 이른, 끝) 오프셋
        end[tp.partition] = hi
        s = start[tp.partition]
        print(f'파티션 {tp.partition}: 남아 있는 오프셋 {lo:,} ~ {hi - 1:,} → '
              f'{"처음부터" if s == OFFSET_BEGINNING else f"{s:,}부터 (그룹 {a.group} 이 커밋해 둔 위치)"} 읽음')
    consumer.assign([TopicPartition(a.topic, p, start[p]) for p in parts])

    cache = {}                                  # 원본 파일 이름 → 줄 목록 (필요할 때 한 번만 읽음)

    def original(name, ln):
        if name not in cache:
            cache[name] = (Path(a.data_dir) / name).read_bytes().splitlines()
        lines = cache[name]
        return parse(lines[ln - 1]) if 0 < ln <= len(lines) else None

    n = 0
    bad = Counter()
    examples = {}
    seen = Counter()
    lines_by_file = {}
    prev_src, prev_off = None, {}
    first_ts = last_ts = None
    done = {p for p in parts if (0 if start[p] == OFFSET_BEGINNING else start[p]) >= end[p]}
    idle_since = time.monotonic()
    while len(done) < len(parts):
        msg = consumer.poll(1.0)
        if msg is None:
            if time.monotonic() - idle_since > 15:
                print('15초 동안 메시지가 없어 멈춥니다')
                break
            continue
        if msg.error():
            print(f'[오류] {msg.error()}')
            continue
        idle_since = time.monotonic()
        n += 1
        p, off = msg.partition(), msg.offset()
        if p in prev_off and off != prev_off[p] + 1:
            bad['오프셋 건너뜀'] += 1; examples.setdefault('오프셋 건너뜀', (prev_off[p], off))
        prev_off[p] = off
        src = dict(msg.headers() or []).get('src', b'').decode()
        name, _, ln = src.partition(':')
        ln = int(ln) if ln.isdigit() else 0
        seen[src] += 1
        lines_by_file.setdefault(name, []).append(ln)
        if prev_src is not None and (name, ln) <= prev_src:
            bad['순서 뒤바뀜'] += 1; examples.setdefault('순서 뒤바뀜', (prev_src, (name, ln)))
        prev_src = (name, ln)
        ts = msg.timestamp()[1]
        first_ts = ts if first_ts is None else first_ts
        last_ts = ts
        o = original(name, ln)
        if o is None:
            bad['원본 줄 없음'] += 1; examples.setdefault('원본 줄 없음', src)
        else:
            for what, mine, theirs in (('시각 다름', ts, o[0]), ('키 다름', msg.key(), o[1]), ('값 다름', msg.value(), o[2])):
                if mine != theirs:
                    bad[what] += 1; examples.setdefault(what, (src, mine, theirs))
        if off >= end[p] - 1:
            done.add(p)
    if a.group and n:
        consumer.commit(asynchronous=False)    # '여기까지 읽었다' 를 Kafka 에 기록
    consumer.close()

    dup = sum(c - 1 for c in seen.values() if c > 1)
    missing = 0
    for name, lns in lines_by_file.items():
        s = set(lns)
        missing += sum(1 for x in range(min(lns), max(lns) + 1) if x not in s)
    if dup:
        bad['중복'] = dup
    if missing:
        bad['빠진 줄'] = missing

    print(f'\n읽은 메시지 {n:,}건' + (f', 그룹 {a.group} 에 오프셋 커밋함' if a.group and n else ''))
    if n:
        t0, t1 = (datetime.fromtimestamp(x / 1000, KST) for x in (first_ts, last_ts))
        print(f'수신 시각 범위 {t0:%Y-%m-%d %H:%M:%S.%f}'[:-3] + f' ~ {t1:%H:%M:%S.%f}'[:-3] + ' (KST)')
        print('원본 파일: ' + ', '.join(f'{k} {min(v):,}~{max(v):,}번째 줄' for k, v in sorted(lines_by_file.items())))
    for check in ('시각 다름', '키 다름', '값 다름', '원본 줄 없음', '순서 뒤바뀜', '오프셋 건너뜀', '중복', '빠진 줄'):
        k = bad.get(check, 0)
        print(f'  {"통과" if k == 0 else "실패"}  {check}: {k:,}' + (f'   예: {examples[check]}' if check in examples else ''))
    return 0 if not bad else 1


if __name__ == '__main__':
    raise SystemExit(main())
