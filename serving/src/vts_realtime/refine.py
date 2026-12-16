"""정제기 — 해독기(ais.Decoder)와 제원 누적기(specs.ShipSpecs)를 묶어, 원문 한 줄 → 정제 행(위치 + 그 시점의 제원).

정제 토픽(ais.position)에 들어가는 메시지 한 건이 정제 행 하나입니다. 파일 길(검증)과 Kafka 해독 서비스가 같은 Refiner 를 씁니다.

    feed(ts_ms, sentence, rcv)   원문 한 줄 → 정제 행 목록 (보통 0~1개)
                                 정적 정보(5·24·19형)는 누적기에 쌓기만 하고 행을 내지 않음
                                 위치 보고(1·2·3·18·19형)가 오면 그 순간 누적기가 아는 제원을 붙여 한 행
    state() / load_state(d)      재시작용 상태 — 제원 개수, 배별 마지막 위치 초(같은 초 중복 거름)
    seed(counts_dir, before)     빈 상태로 시작할 때 날짜별 제원 개수(static_days 출력)로 '그날 0시까지 받은 제원'을 채움

정제 행 열 (값 하나하나의 규약은 ais.py — 위치는 학습 해상도로 정규화, 시각은 vts 규약 초)
    code ep rx_ms msg_type lat lon sog cog heading status loa beam ship_type target
    결측은 None (JSON null). 선수방위 511·항행상태 없음(B급)도 None
    제원은 '이 행을 만든 순간까지 받은 정적 정보'로 정한 값 — 아직 모르면 None, target 은 관제대상 여부

행은 실제 위치 보고가 왔을 때만 만듭니다. 일정 간격으로 행을 만들어 내지 않습니다
(판정기는 행 하나를 실측 하나로 보고 보간 여부·관측 공백을 계산하므로, 만든 행이 섞이면 모델 입력이 바뀝니다).
두 줄 메시지의 조각(Decoder.frags)은 상태에 넣지 않습니다 — 재시작 순간에 걸친 5형 하나가 빠질 수 있습니다.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from vts_realtime.ais import Decoder, Position, Static
from vts_realtime.specs import ShipSpecs

STATE_VERSION = 1


@dataclass(slots=True)
class Refined:
    code: str                 # MMSI
    ep: int                   # 수신 시각, 초 (vts 규약: KST 벽시계를 UTC 처럼 읽은 epoch)
    rx_ms: int                # 수신 시각, 진짜 epoch ms (Kafka 메시지 timestamp 와 같은 값)
    msg_type: int             # 1·2·3 (A급) · 18·19 (B급)
    lat: float
    lon: float
    sog: float | None         # kt
    cog: float | None         # 도
    heading: int | None       # 도
    status: int | None        # 항행상태 (A급만)
    loa: float | None         # 길이 m
    beam: float | None        # 폭 m
    ship_type: int | None     # AIS 선종 코드
    target: bool              # 관제대상 (vts.label.is_target, AIS 에 총톤수가 없으므로 길이·선종으로)


def _num(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


F32 = ("lat", "lon", "sog")     # 해독기가 float32 해상도로 맞춘 열 — JSON 에는 float32 의 가장 짧은 표기로 씀 (35.07122, 0.4)


def to_value(r: Refined) -> bytes:
    """정제 행 → Kafka value (JSON). 열 순서 고정, 결측은 null.
    float32 열은 짧은 표기로 쓰고 from_value 가 float32 로 되돌리므로, 받는 쪽 값은 해독기 출력과 비트까지 같습니다."""
    d = asdict(r)
    for k in F32:
        if d[k] is not None:
            d[k] = float(str(np.float32(d[k])))
    return json.dumps(d, ensure_ascii=False, separators=(",", ":")).encode()


def from_value(b: bytes) -> Refined:
    d = json.loads(b)
    for k in F32:
        if d[k] is not None:
            d[k] = float(np.float32(d[k]))
    return Refined(**d)


class Refiner:
    def __init__(self):
        self.dec = Decoder()
        self.specs = ShipSpecs()
        self.type = {}            # code -> 지금 고른 AIS 선종 코드 (ShipSpecs 는 국문 낱말로 관제대상만 정하므로 코드는 따로 보관)
        self.static_from = None   # 이 시각(vts 규약 초)보다 이른 정적 정보는 쌓지 않음 — seed 로 이미 더한 날짜를 다시 읽을 때 두 번 세지 않게
        self.n_static = self.n_static_seeded = self.n_rows = 0

    @property
    def stat(self):
        return self.dec.stat

    def feed(self, ts_ms: int, sentence: bytes, rcv: bytes = b"") -> list[Refined]:
        out = []
        for m in self.dec.feed(ts_ms, sentence, rcv):          # 19형은 정적 → 위치 순서로 나오므로 그 메시지의 제원이 바로 붙음
            if isinstance(m, Static):
                if self.static_from is not None and m.ep < self.static_from:
                    self.n_static_seeded += 1; continue         # 시작 제원(seed)에 이미 들어 있는 날의 메시지
                self.specs.update(m); self.n_static += 1
                self.type[m.code] = self.specs._pick(m.code)[3]
            elif isinstance(m, Position):
                out.append(self._row(m, ts_ms))
        self.n_rows += len(out)
        return out

    def _row(self, p: Position, ts_ms: int) -> Refined:
        sp = self.specs
        return Refined(p.code, p.ep, ts_ms, p.msg_type, p.lat, p.lon, _num(p.sog), _num(p.cog),
                       None if p.heading == 511 else p.heading, None if p.status < 0 else p.status,
                       sp.loa.get(p.code), sp.beam.get(p.code), self.type.get(p.code), p.code in sp.target)

    # ── 재시작 상태 ──
    def state(self) -> dict:
        c = self.specs.counts()
        return {"version": STATE_VERSION,
                "counts": c.astype({"msg_type": int, "value": int, "n": int}).values.tolist(),
                "last": {str(k): int(v) for k, v in self.dec.last.items()},
                "static_from": self.static_from,
                "stat": dict(self.dec.stat), "n_static": self.n_static, "n_rows": self.n_rows}

    def load_state(self, d: dict) -> None:
        if d.get("version") != STATE_VERSION:
            raise ValueError(f"상태 형식이 다릅니다: {d.get('version')} (기대 {STATE_VERSION})")
        self._add_counts(pd.DataFrame(d["counts"], columns=["code", "msg_type", "kind", "value", "n"]))
        self.dec.last = {int(k): v for k, v in d["last"].items()}
        self.static_from = d.get("static_from")
        self.dec.stat.update(d.get("stat", {}))
        self.n_static, self.n_rows = d.get("n_static", 0), d.get("n_rows", 0)

    def seed(self, counts_dir: Path, before: str) -> int:
        """counts_dir/YYYYMMDD.parquet 중 before(YYYYMMDD) 보다 이른 날짜를 더함 — 더한 날짜 수.
        그 뒤로는 before 0시보다 이른 정적 정보를 다시 받아도 쌓지 않습니다(이미 더했으므로)."""
        files = sorted(f for f in Path(counts_dir).glob("*.parquet") if f.stem < before)
        for f in files:
            self._add_counts(pd.read_parquet(f))
        self.static_from = int(pd.Timestamp(before).timestamp())     # vts 규약: KST 0시를 UTC 처럼 읽은 epoch 초
        return len(files)

    def _add_counts(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        self.specs.add_counts(df)
        for code in df.code.unique():
            self.type[code] = self.specs._pick(code)[3]
