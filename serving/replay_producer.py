"""AIS 원문(vts-test/test_data/*.data)을 원래 수신 시각 간격대로 Kafka 토픽에 다시 흘려 넣는 재생기.

실시간 수신기가 없을 때, 저장된 원문을 '지금 받고 있는 것처럼' 재생해 뒤쪽(해독기·판정기)을 시험합니다.

원문 한 줄  [2026-01-08 09:00:00.075] [192.0.2.10] !AIVDM,1,1,,A,15...,0*2C
  → 메시지  key = 수신기 주소 (192.0.2.10)
            value = NMEA 문장 그대로 (!AIVDM...) — 해독은 소비자 몫, 재생기는 가공하지 않음
            timestamp = 원래 수신 시각 (KST 를 정확히 epoch ms 로 바꿔서)
            header src = 원본 파일:줄 번호 (검증할 때 원문과 대조용)

속도: 줄마다 '원래 수신 시각 차이 ÷ --speed' 만큼 기다렸다 넣음. --speed 0 이면 기다리지 않음.

사용 (저장소 루트에서):
    python replay_producer.py --start "2026-01-08 09:00" --minutes 10 --speed 10
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from confluent_kafka import Producer

KST = timezone(timedelta(hours=9))   # 원문 시각은 시간대 표시 없는 KST
DATA_DIR = Path(__file__).resolve().parent.parent / 'vts-test' / 'test_data'   # 원문은 옆 저장소 vts-test 의 test_data (git 제외, 6.3GB)


def parse(line: bytes):
    """원문 한 줄 → (수신 시각 epoch ms, 수신기 주소, NMEA 문장). 형식이 다르면 None."""
    line = line.rstrip(b'\r\n')
    if not line.startswith(b'['):
        return None
    k1 = line.find(b'] [')
    k2 = line.find(b'] ', k1 + 3)
    if k1 < 0 or k2 < 0:
        return None
    rx = datetime.strptime(line[1:k1].decode(), '%Y-%m-%d %H:%M:%S.%f').replace(tzinfo=KST)
    return int(rx.timestamp() * 1000), line[k1 + 3:k2], line[k2 + 2:]


def files_for(data_dir: Path, start: datetime, end: datetime) -> list[Path]:
    """[start, end) 를 덮는 시 단위 파일(YYYYMMDDHH00.data)들 — 없는 시각(결손)은 건너뜀."""
    out, h = [], start.replace(minute=0, second=0, microsecond=0)
    while h < end:
        f = data_dir / f'{h:%Y%m%d%H}00.data'
        if f.exists():
            out.append(f)
        h += timedelta(hours=1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--start', required=True, help="재생 시작 시각 (원문 시각 = KST), 예: '2026-01-08 09:00'")
    ap.add_argument('--minutes', type=float, default=10, help='재생할 길이(분, 원문 시간 기준)')
    ap.add_argument('--speed', type=float, default=1.0, help='배속. 1 = 실제 속도, 10 = 10배속, 0 = 기다리지 않음')
    ap.add_argument('--topic', default='ais.raw')
    ap.add_argument('--bootstrap', default='localhost:9092', help='브로커 주소')
    ap.add_argument('--data-dir', default=str(DATA_DIR), help='원문 폴더 (시 단위 YYYYMMDDHH00.data)')
    a = ap.parse_args()

    start = datetime.strptime(a.start, '%Y-%m-%d %H:%M').replace(tzinfo=KST)
    end = start + timedelta(minutes=a.minutes)
    t_lo, t_hi = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    files = files_for(Path(a.data_dir), start, end)
    if not files:
        raise SystemExit(f'[error] {a.data_dir} 에 {start:%Y-%m-%d %H:%M} ~ {end:%H:%M} 파일이 없습니다')

    producer = Producer({
        'bootstrap.servers': a.bootstrap,
        'acks': 'all',                 # 브로커가 저장을 확인해야 '보냄'
        'enable.idempotence': True,    # 재전송해도 같은 메시지가 두 번 저장되지 않음
        'linger.ms': 5,                # 5ms 동안 모아 한 번에 보냄 — 실시간성은 지키면서 왕복 횟수를 줄임
    })
    stat = {'ok': 0, 'err': 0}

    def on_delivery(err, msg):         # 브로커가 저장했다는(또는 실패했다는) 답이 오면 불림
        stat['err' if err else 'ok'] += 1

    print(f'{a.topic} ← {len(files)}개 파일, {start:%Y-%m-%d %H:%M} ~ {end:%H:%M} (KST), '
          f'{"최대 속도" if a.speed <= 0 else f"{a.speed:g}배속"}', flush=True)
    sent = skipped = 0
    t0_data = t0_wall = None
    next_log = time.monotonic() + 5
    try:
        for f in files:
            for ln, raw in enumerate(open(f, 'rb'), 1):
                p = parse(raw)
                if p is None:
                    skipped += 1
                    continue
                ts, key, value = p
                if ts < t_lo or ts >= t_hi:
                    continue
                if t0_data is None:
                    t0_data, t0_wall = ts, time.monotonic()
                if a.speed > 0:        # 원래 간격 ÷ 배속 만큼 기다림
                    wait = t0_wall + (ts - t0_data) / 1000 / a.speed - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                producer.produce(a.topic, key=key, value=value, timestamp=ts,
                                 headers=[('src', f'{f.name}:{ln}'.encode())], on_delivery=on_delivery)
                producer.poll(0)       # 도착 확인 콜백 처리 (막지 않음)
                sent += 1
                if time.monotonic() >= next_log:
                    now = datetime.fromtimestamp(ts / 1000, KST)
                    print(f'  {now:%H:%M:%S} 까지 {sent:,}건 보냄 (확인 {stat["ok"]:,}, 실패 {stat["err"]})', flush=True)
                    next_log += 5
    except KeyboardInterrupt:
        print('  중단 — 보낸 것까지 마무리합니다', flush=True)
    producer.flush(30)                 # 아직 전송 중인 메시지가 다 확인될 때까지 기다림
    wall = time.monotonic() - t0_wall if t0_wall else 0
    print(f'끝: 보냄 {sent:,} · 저장 확인 {stat["ok"]:,} · 실패 {stat["err"]} · 형식 이상 건너뜀 {skipped} · 걸린 시간 {wall:.1f}초')
    return 0 if stat['err'] == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
