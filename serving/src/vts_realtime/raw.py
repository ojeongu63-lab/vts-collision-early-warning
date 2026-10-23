"""원문 파일(.data) 읽기 — 줄 해석은 재생기·확인기·파일 해독이 모두 이 함수 하나를 씁니다.

원문 한 줄  [2026-01-08 09:00:00.075] [192.0.2.10] !AIVDM,1,1,,A,15...,0*2C
    → (수신 시각 epoch ms, 수신기 주소, NMEA 문장)

수신 시각은 시간대 표시 없는 KST 이므로 KST 로 붙여 진짜 epoch ms 로 바꿉니다(Kafka 메시지 timestamp 와 같은 값).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

KST = timezone(timedelta(hours=9))
DATA_DIR = Path(__file__).resolve().parents[3] / "vts-test" / "test_data"   # 원문은 옆 저장소 vts-test 의 test_data (git 제외, 6.3GB)


def parse(line: bytes):
    """원문 한 줄 → (수신 시각 epoch ms, 수신기 주소, NMEA 문장). 형식이 다르면 None."""
    line = line.rstrip(b"\r\n")
    if not line.startswith(b"["):
        return None
    k1 = line.find(b"] [")
    k2 = line.find(b"] ", k1 + 3)
    if k1 < 0 or k2 < 0:
        return None
    rx = datetime.strptime(line[1:k1].decode(), "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=KST)
    return int(rx.timestamp() * 1000), line[k1 + 3:k2], line[k2 + 2:]


def files_for(data_dir: Path, start: datetime, end: datetime) -> list[Path]:
    """[start, end) 를 덮는 시 단위 파일(YYYYMMDDHH00.data)들 — 없는 시각(결손)은 건너뜀."""
    out, h = [], start.replace(minute=0, second=0, microsecond=0)
    while h < end:
        f = data_dir / f"{h:%Y%m%d%H}00.data"
        if f.exists():
            out.append(f)
        h += timedelta(hours=1)
    return out


def read_lines(files: list[Path]) -> Iterator[tuple[int, bytes, bytes, str]]:
    """파일들을 차례로 읽어 (수신 시각 epoch ms, 수신기, NMEA 문장, '파일:줄') — 형식이 다른 줄은 건너뜀."""
    for f in files:
        with open(f, "rb") as fh:
            for ln, line in enumerate(fh, 1):
                p = parse(line)
                if p is not None:
                    yield (*p, f"{f.name}:{ln}")
