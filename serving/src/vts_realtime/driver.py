"""틱 구동기 — 판정기를 메시지 시각(이벤트 시각)으로 몰아 줍니다. 파일 실행기와 Kafka 판정 서비스가 같이 씀.

틱 t 는 수신 시각 ≤ t 인 메시지까지 보고 판정합니다. 그래서 시각이 t 를 넘는 메시지가 오면 "t 까지는 다 왔다"로 보고
그보다 앞선 틱을 먼저 돌린 뒤 그 메시지를 push 합니다. 벽시계를 보지 않으므로 배속·지연과 상관없이 같은 판정이 나옵니다.

    feed(code, ep, lat, lon, sog, cog[, loa, beam, target])   메시지 하나 — 앞선 틱을 돌리고 push
                                         (제원 세 값은 정제 행에 붙어 온 '그 시점까지 받은 제원' — 판정기의 실시간 제원 방식)
    close()                              남은 틱을 끝(t_end)까지 돌림

이미 돌린 틱보다 이른 메시지는 "늦음"으로 세고 그대로 push 합니다(판정기가 배 상태보다 오래된 것은 버림).
틱마다 on_tick(t, 판정 행, 선박 행) 을 부릅니다.
"""

from __future__ import annotations

from typing import Callable

from vts_realtime.engine import Engine


class Driver:
    def __init__(self, engine: Engine, t_first: int, t_end: int, record_from: int,
                 on_tick: Callable[[int, list, list], None], *, ships: bool = False):
        self.eng = engine; self.step = engine.tick_sec
        self.t = t_first          # 다음에 돌릴 틱
        self.t_end = t_end        # 이 시각 전까지만 틱
        self.record_from = record_from   # 이 시각부터 기록 (앞은 이력만 쌓는 리드 구간)
        self.on_tick = on_tick; self.ships = ships
        self.n_msg = self.n_late = self.n_ticks = 0

    def _fire(self) -> None:
        rows, ship_rows = self.eng.tick(self.t, record=self.t >= self.record_from, ships=self.ships)
        self.on_tick(self.t, rows, ship_rows)
        self.t += self.step; self.n_ticks += 1

    def feed(self, code: str, ep: int, lat: float, lon: float, sog: float, cog: float,
             loa: float | None = None, beam: float | None = None, target: bool | None = None) -> None:
        while self.t < ep and self.t < self.t_end:    # 이 메시지보다 앞선 틱은 이제 다 모였음
            self._fire()
        if self.n_ticks and ep <= self.t - self.step:  # 이미 돌린 마지막 틱(t - step)에 들어갔어야 할 메시지
            self.n_late += 1
        self.n_msg += 1
        self.eng.push(code, ep, lat, lon, sog, cog, loa, beam, target)

    def close(self) -> None:
        while self.t < self.t_end:
            self._fire()
