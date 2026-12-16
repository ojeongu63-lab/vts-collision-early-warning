"""AIS 해독·정규화 — NMEA 문장 하나 → 판정기에 넣을 위치 메시지(Position) · 제원 누적기에 넣을 정적 정보(Static).

파일 해독(vts-test)과 Kafka 해독 서비스가 같은 Decoder 를 씁니다. 입력은 Kafka 메시지와 같은 값 —
수신 시각(epoch ms)과 NMEA 문장, 그리고 수신기(두 줄짜리 메시지의 조각 맞추기용, Kafka 의 key).
해독은 pyais(3.3.1, vts-test 의 data/ais_parsed 와 같은 판)입니다.
feed() 는 메시지 하나에서 나온 것을 목록으로 돌려줍니다 — 보통 0~1개, 19형(B급 확장 보고)은 위치와 정적 정보 둘.

거르는 것 (차례대로, 이유는 vts-test/scripts/README.md 의 pyais 대조 결과)
    형식 오류·체크섬 불일치          깨진 줄
    짝 없는 조각                      여러 줄 메시지의 조각이 순서대로 다 모이지 않음
    전부 0 페이로드                   체크섬은 맞지만 0형으로 해독되는 잡음
    위치·정적 아님                    위치 보고(1·2·3형 A급 · 18·19형 B급)와 정적 정보(5형 · 24형 · 19형)만
    여러 조각 위치                    위치 보고는 한 슬롯 메시지 — 여러 조각은 수신기에서 두 메시지가 붙은 잡음
    잘림 (위치)                       침로까지 닿지 않음(A급 128비트, B급 124비트 미만) — pyais 는 빈 칸을 0 으로 채워 해독하므로
    선박이 아닌 MMSI                  선박 MID(201~775) 9자리만
    같은 배·같은 초 두 번째부터 (위치) 판정기는 초 단위 — 먼저 받은 것 하나만
    위치 없음·부산 해역 박스 밖 (위치) 위도 31~40·경도 120~136 밖(위치 결측 91·181 포함)
    24형 A부 · 치수·선종 없음 (정적)   이름만 있거나, 필드가 비었거나(0 = 미입력) 잘림

정규화 — 위치는 모델이 학습한 데이터(옛 트랙 원본)와 같은 해상도로 맞춥니다
    시각   초로 내림. vts 규약대로 KST 벽시계를 UTC 처럼 읽은 epoch 초(라벨·판정 표·콘솔이 모두 이 규약)
    속력   0.1kt, AIS 결측(102.3)은 NaN
    침로   정수 도(짝수 쪽 반올림, 360 → 0), AIS 결측(360)은 NaN
    위경도 float32 (원래 정수 1/10000분으로 되돌린 뒤 나눔)
정적 정보 — 메시지 하나에 실린 값 그대로 (배별로 쌓아 정하는 일은 specs.ShipSpecs)
    치수   길이 = 선수+선미, 폭 = 좌현+우현. 페이로드가 치수 칸 끝(5형 270 · 24형 162 · 19형 301비트)까지 닿고 둘 다 0 보다 클 때만
    선종   선종 칸 끝(5형 240 · 24형 48 · 19형 271비트)까지 닿고 0(미입력)이 아닐 때만. AIS 국제 코드 그대로
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from pyais import NMEAMessage

POS_TYPES = {1, 2, 3, 18, 19}
STATIC_BITS = {5: (270, 240), 24: (162, 48), 19: (301, 271)}   # 유형 -> (치수 칸 끝, 선종 칸 끝) 비트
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


@dataclass(slots=True)
class Static:
    code: str              # MMSI
    ep: int                # 수신 시각, 초 (vts 규약) — 여러 줄 메시지는 첫 조각
    msg_type: int          # 5 · 24 · 19
    loa: int | None        # 길이 m (선수+선미), None = 이 메시지엔 없음
    beam: int | None       # 폭 m (좌현+우현)
    ship_type: int | None  # AIS 선종 코드


class Decoder:
    def __init__(self):
        self.last = {}           # mmsi -> 마지막으로 내보낸 위치의 초 (같은 초 중복 거름)
        self.frags = {}          # (수신기, 순번, 채널) -> (첫 조각 수신 시각, [조각...])
        self.stat = Counter()

    def feed(self, ts_ms: int, sentence: bytes, rcv: bytes = b"") -> list[Position | Static]:
        st = self.stat
        st["문장"] += 1
        try:
            m = NMEAMessage(sentence)
        except Exception:
            st["형식 오류"] += 1; return []
        if not m.is_valid:
            st["체크섬 불일치"] += 1; return []
        multi = m.frag_cnt > 1
        if multi:
            got = self._assemble(m, ts_ms, rcv)
            if got is None:
                return []
            ts_ms, m = got
        p = m.payload
        if not p or set(p) == {ord("0")}:
            st["전부 0 페이로드"] += 1; return []
        t = m.ais_id
        if t not in POS_TYPES and t not in STATIC_BITS:
            st["위치·정적 아님"] += 1; return []
        if t in POS_TYPES and multi:
            st["여러 조각 위치"] += 1; return []
        n_bits = 6 * len(p) - m.fill_bits
        if t in POS_TYPES and n_bits < (128 if t <= 3 else 124):
            st["잘림"] += 1; return []
        try:
            d = m.decode()
        except Exception:
            st["해독 실패"] += 1; return []
        if d.mmsi is None:                            # 정적 메시지가 MMSI 칸(38비트)도 못 채우고 끝남
            st["잘림"] += 1; return []
        if not 201000000 <= d.mmsi <= 775999999:
            st["선박 MMSI 아님"] += 1; return []
        ep = ts_ms // 1000 + KST_SEC
        out = []
        if t in STATIC_BITS:
            s = self._static(t, d, n_bits, ep)
            if s is not None:
                out.append(s)
        if t in POS_TYPES:
            pos = self._position(t, d, ep)
            if pos is not None:
                out.append(pos)
        return out

    def _assemble(self, m, ts_ms: int, rcv: bytes):
        """여러 줄 메시지의 조각을 모음 — 다 모이면 (첫 조각 수신 시각, 조립된 메시지), 아니면 None."""
        st = self.stat
        key = (rcv, m.seq_id, m.channel)
        if m.frag_num == 1:
            if key in self.frags:                     # 앞 메시지가 끝나지 않은 채 새 메시지 시작
                st["짝 없는 조각"] += len(self.frags[key][1])
            self.frags[key] = (ts_ms, [m])
            return None
        f = self.frags.get(key)
        if f is None or len(f[1]) != m.frag_num - 1:  # 앞 조각이 없거나 순서가 어긋남
            st["짝 없는 조각"] += 1 + (len(self.frags.pop(key)[1]) if f is not None else 0)
            return None
        f[1].append(m)
        if m.frag_num < m.frag_cnt:
            return None
        del self.frags[key]
        try:
            return f[0], NMEAMessage.assemble_from_iterable(f[1])
        except Exception:
            st["짝 없는 조각"] += len(f[1])
            return None

    def _static(self, t: int, d, n_bits: int, ep: int) -> Static | None:
        st = self.stat
        if t == 24 and d.partno != 1:
            st["24형 A부(이름)"] += 1; return None
        need_dims, need_type = STATIC_BITS[t]
        loa = beam = ty = None
        if n_bits >= need_dims:
            ln = (d.to_bow or 0) + (d.to_stern or 0); bm = (d.to_port or 0) + (d.to_starboard or 0)
            if ln > 0 and bm > 0:
                loa, beam = ln, bm
        if n_bits >= need_type and d.ship_type:
            ty = int(d.ship_type)
        if loa is None and ty is None:
            st["치수·선종 없음"] += 1; return None
        st["정적"] += 1
        return Static(str(d.mmsi), ep, t, loa, beam, ty)

    def _position(self, t: int, d, ep: int) -> Position | None:
        st = self.stat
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
        return Position(str(d.mmsi), ep, lat, lon, sog, cog, t, int(hdg), -1 if stat is None else int(stat))
