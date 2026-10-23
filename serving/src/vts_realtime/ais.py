"""AIS 해독·정규화 — NMEA 문장 하나 → 판정기에 넣을 위치 메시지(Position) 또는 None.

파일 해독(vts-test)과 Kafka 해독 서비스가 같은 Decoder 를 씁니다. 입력은 Kafka 메시지와 같은 두 값 —
수신 시각(epoch ms)과 NMEA 문장. 해독은 pyais(3.3.1, vts-test 의 data/ais_parsed 와 같은 판)입니다.

거르는 것 (차례대로, 이유는 vts-test/scripts/README.md 의 pyais 대조 결과)
    형식 오류·체크섬 불일치          깨진 줄
    여러 조각(2~3줄) 메시지           위치 보고는 한 슬롯 메시지 — 여러 조각은 수신기에서 두 메시지가 붙은 잡음
    전부 0 페이로드                   체크섬은 맞지만 0형으로 해독되는 잡음
    위치 보고가 아님                  1·2·3형(A급)·18·19형(B급)만. 정적 정보(5·24형)는 나중에 제원용으로
    잘린 페이로드                     침로까지 닿지 않음(A급 128비트, B급 124비트 미만) — pyais 는 빈 칸을 0 으로 채워 해독하므로
    선박이 아닌 MMSI                  선박 MID(201~775) 9자리만
    같은 배·같은 초 두 번째부터       판정기는 초 단위 — 먼저 받은 것 하나만
    위치 없음·부산 해역 박스 밖        위도 31~40·경도 120~136 밖(위치 결측 91·181 포함)

정규화 — 모델이 학습한 데이터(옛 트랙 원본)와 같은 해상도로 맞춥니다
    시각   초로 내림. vts 규약대로 KST 벽시계를 UTC 처럼 읽은 epoch 초(라벨·판정 표·콘솔이 모두 이 규약)
    속력   0.1kt, AIS 결측(102.3)은 NaN
    침로   정수 도(짝수 쪽 반올림, 360 → 0), AIS 결측(360)은 NaN
    위경도 float32 (원래 정수 1/10000분으로 되돌린 뒤 나눔)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from pyais import NMEAMessage

POS_TYPES = {1, 2, 3, 18, 19}
KST_SEC = 9 * 3600       # 진짜 epoch → vts 규약(KST 벽시계를 UTC 처럼 읽은 epoch)
LAT_BOX, LON_BOX = (31.0, 40.0), (120.0, 136.0)


@dataclass(slots=True)
class Position:
    code: str        # MMSI
    ep: int          # 수신 시각, 초 (vts 규약)
    lat: float
    lon: float
    sog: float       # kt, NaN = 결측
    cog: float       # 도, NaN = 결측
    msg_type: int
    heading: int     # 선수방위 도, 511 = 결측 (판정엔 안 씀 — 화면·나중 피처용으로 남김)
    status: int      # 항행상태 (A급만, B급은 -1)


class Decoder:
    def __init__(self):
        self.last = {}           # mmsi -> 마지막으로 내보낸 초 (같은 초 중복 거름)
        self.stat = Counter()

    def feed(self, ts_ms: int, sentence: bytes) -> Position | None:
        st = self.stat
        st["문장"] += 1
        try:
            m = NMEAMessage(sentence)
        except Exception:
            st["형식 오류"] += 1; return None
        if not m.is_valid:
            st["체크섬 불일치"] += 1; return None
        if m.frag_cnt > 1:
            st["여러 조각"] += 1; return None
        p = m.payload
        if not p or set(p) == {ord("0")}:
            st["전부 0 페이로드"] += 1; return None
        if m.ais_id not in POS_TYPES:
            st["위치 보고 아님"] += 1; return None
        if 6 * len(p) - m.fill_bits < (128 if m.ais_id <= 3 else 124):
            st["잘림"] += 1; return None
        try:
            d = m.decode()
        except Exception:
            st["해독 실패"] += 1; return None
        if not 201000000 <= d.mmsi <= 775999999:
            st["선박 MMSI 아님"] += 1; return None
        ep = ts_ms // 1000 + KST_SEC
        if self.last.get(d.mmsi) == ep:
            st["같은 초 중복"] += 1; return None
        self.last[d.mmsi] = ep
        lat = float(np.float32(round(d.lat * 600000) / 600000.0)); lon = float(np.float32(round(d.lon * 600000) / 600000.0))
        if not (LAT_BOX[0] <= lat <= LAT_BOX[1] and LON_BOX[0] <= lon <= LON_BOX[1]):
            st["위치 없음·해역 밖"] += 1; return None
        sog_i = round(d.speed * 10)
        sog = np.nan if sog_i >= 1023 else float(np.float32(sog_i / 10.0))
        cog_i = round(d.course * 10)
        if cog_i >= 3600:
            cog = np.nan
        else:
            w = round(cog_i / 10.0)           # 파이썬 round 는 짝수 쪽 반올림
            cog = 0.0 if w == 360 else float(w)
        st["위치"] += 1
        hdg = d.heading if d.heading is not None else 511          # 침로까지만 오고 선수방위 전에 끝난 페이로드는 None
        stat = getattr(d, "status", None)                          # 항행상태는 A급(1·2·3형)에만
        return Position(str(d.mmsi), ep, lat, lon, sog, cog, m.ais_id, int(hdg), -1 if stat is None else int(stat))
