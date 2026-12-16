"""제원 누적기 — 받은 정적 정보(ais.Static)를 배별로 쌓아, 판정기가 지금 아는 길이·폭·관제대상 여부를 알려 줍니다.

판정기는 틱마다 loa · beam · target 사전을 조회합니다. 값은 그때까지 받은 메시지로만 정해지므로(실시간과 같은 조건),
5형을 아직 받지 못한 배는 받는 순간부터 판정 대상이 됩니다.

규칙 (vts-test/scripts/build_specs_ais.py 와 같음 — 기간 끝 상태를 그 결과와 대조합니다)
    치수      유형별 최빈값. 5형 → 24형 B부 → 19형 순으로 앞 유형에 값이 있으면 그것만. 길이·폭은 따로, 동률이면 작은 값
    선종      같은 순서·같은 방식. AIS 코드를 관제대상 판정이 읽는 국문 낱말로 옮김
    관제대상  vts.label.is_target 그대로 — AIS 에 총톤수가 없으므로 '길이 48m 이상 또는 선종(여객·유조·예선·도선)'

쌓은 개수(유형·항목·값별 빈도)를 저장하고 더할 수 있습니다. 개수는 더하면 되므로 날짜별 파일을 합치면 그 시점까지 받은
상태가 됩니다 — 재시작 복구, 날짜별 동시 채점의 시작 상태, 정답(라벨)용 기간 전체 표에 씁니다.

미리 만든 고정 제원표(공식 세션의 ship_specs.parquet)는 from_table() — 갱신 없이 표 값 그대로입니다.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from vts.label import is_target, load_specs
from vts_realtime.ais import Static

ORDER = (5, 24, 19)                                   # 치수·선종을 고르는 유형 순서
SRC_NAME = {5: "5형", 24: "24형", 19: "19형"}
TABLE_COLS = ["ship_code", "ship_type", "ais_type", "gt", "loa", "beam", "dims_src", "n_dims", "n_len", "usable"]


def ais_type_ko(c) -> str | None:
    """AIS 선종 코드 → 관제대상 판정(vts.label.TGT_TYPES)이 읽는 국문 낱말."""
    if c is None or pd.isna(c):
        return None
    c = int(c)
    if 60 <= c <= 69: return "여객선(AIS)"
    if 80 <= c <= 89: return "유조선(AIS)"
    if c in (31, 32, 52): return "예선(AIS)"
    if c == 50: return "도선선(AIS)"
    if 70 <= c <= 79: return "화물선(AIS)"
    if c == 30: return "어선(AIS)"
    return f"기타(AIS {c})"


def mode_min(c: Counter) -> int:
    """최빈값, 동률이면 작은 값."""
    top = max(c.values())
    return min(v for v, n in c.items() if n == top)


class ShipSpecs:
    def __init__(self):
        self.loa, self.beam, self.target = {}, {}, {}   # 판정기가 보는 값 — 모르는 배는 키가 없음
        self.cnt = {}                                    # code -> {유형: (길이 Counter, 폭 Counter, 선종 Counter)}
        self.n_update = 0

    @classmethod
    def from_table(cls, path: Path) -> ShipSpecs:
        """고정 제원표 — 판정기가 예전에 시작할 때 읽던 것과 같은 값."""
        s = cls()
        sp = pd.read_parquet(path, columns=["ship_code", "loa", "beam"])
        s.loa = {str(c): float(v) for c, v in zip(sp.ship_code, sp.loa) if pd.notna(v)}
        s.beam = {str(c): float(v) for c, v in zip(sp.ship_code, sp.beam) if pd.notna(v)}
        lab = load_specs(Path(path))
        s.target = {c: True for c in lab if is_target(c, lab)}
        return s

    def update(self, s: Static) -> None:
        L, B, T = self.cnt.setdefault(s.code, {}).setdefault(s.msg_type, (Counter(), Counter(), Counter()))
        if s.loa is not None:
            L[s.loa] += 1; B[s.beam] += 1
        if s.ship_type is not None:
            T[s.ship_type] += 1
        self.n_update += 1
        self._derive(s.code)

    def _pick(self, code: str):
        """(치수 유형, 길이, 폭, 선종 코드) — 없는 것은 None."""
        g = self.cnt[code]
        src = next((t for t in ORDER if t in g and g[t][0]), None)
        ty = next((mode_min(g[t][2]) for t in ORDER if t in g and g[t][2]), None)
        if src is None:
            return None, None, None, ty
        return src, mode_min(g[src][0]), mode_min(g[src][1]), ty

    def _derive(self, code: str) -> None:
        src, loa, beam, ty = self._pick(code)
        if src is not None:
            self.loa[code], self.beam[code] = float(loa), float(beam)
        if is_target(code, {code: (None, None if loa is None else float(loa), ais_type_ko(ty) or "")}):
            self.target[code] = True
        else:
            self.target.pop(code, None)

    # ── 저장·불러오기 (개수) ──
    def counts(self) -> pd.DataFrame:
        rows = [(code, t, k, v, n) for code, g in self.cnt.items() for t, cs in g.items()
                for k, c in zip("LBT", cs) for v, n in c.items()]
        return pd.DataFrame(rows, columns=["code", "msg_type", "kind", "value", "n"])

    def add_counts(self, df: pd.DataFrame) -> None:
        """개수를 더함 — 날짜별 파일을 차례로 더하면 그 시점까지 받은 상태."""
        for code, t, k, v, n in df.itertuples(index=False):
            self.cnt.setdefault(code, {}).setdefault(int(t), (Counter(), Counter(), Counter()))["LBT".index(k)][int(v)] += int(n)
        for code in df.code.unique():
            self._derive(code)

    def table(self) -> pd.DataFrame:
        """지금 상태의 제원표 — build_specs_ais.py 와 같은 열(n_rows 제외)."""
        rows = []
        for code in self.cnt:
            src, loa, beam, ty = self._pick(code)
            L = self.cnt[code][src][0] if src is not None else None
            rows.append((code, ais_type_ko(ty), ty, np.nan,
                         np.nan if loa is None else float(loa), np.nan if beam is None else float(beam),
                         SRC_NAME.get(src), None if L is None else sum(L.values()), None if L is None else len(L)))
        t = pd.DataFrame(rows, columns=TABLE_COLS[:-1])
        for c in ("ais_type", "n_dims", "n_len"):
            t[c] = t[c].astype("Int64")
        t["usable"] = t.loa.notna() & t.beam.notna()
        return t.sort_values("ship_code", ignore_index=True)
