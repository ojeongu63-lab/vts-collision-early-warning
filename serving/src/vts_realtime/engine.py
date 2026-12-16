"""판정기 — 위치 메시지를 하나씩 받고(push) 3초마다 판정(tick).

vts.stream.run() 에서 ② 판정 부분(ingest + 틱 루프)만 떼어 낸 것입니다. 계산은 그대로 두고
읽기(parquet)·저장(parquet)을 밖으로 뺐습니다 — 파일이든 Kafka 든 같은 메시지를 같은 순서로 넣으면 같은 판정이 나옵니다.

    push(code, ep, lat, lon, sog, cog)   메시지 하나 → 배 상태 갱신        (stream.py ingest 의 한 바퀴)
    tick(t)                              t 까지 받은 것으로 판정 → 판정 행  (stream.py 틱 루프의 한 바퀴)

부르는 쪽의 약속: tick(t) 전에 수신 시각 ≤ t 인 메시지를 모두 push 하고, 그보다 늦은 것은 push 하지 않습니다.
모델·피처 정의·쌍 찾기·해안선은 vts 의 것을 그대로 가져다 씁니다(읽기만).

제원 — 판정 후보의 조건(양쪽 길이·폭, 관제대상 포함)과 정적 피처(길이·폭)에 씁니다. 두 방식:
    고정 표   specs_path 를 줌. 시작할 때 제원표를 한 번 읽고 끝까지 그대로 (vts.stream 과 같음 — 대조용)
    실시간    specs_path=None. push(..., loa=, beam=, target=) 로 정제 행에 붙어 온 '그 시점까지 받은 제원'을 받아
              배별 값을 갱신하고, 틱마다 지금 아는 값으로 판정합니다. 위치가 걸러져도(늦음·점프) 제원은 갱신합니다.
              바뀐 내용은 spec_log 에 (수신 시각, 배, 길이, 폭, 관제대상) 으로 남습니다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from vts.dataset import GRID_SEC
from vts.geo import CENTER_LAT, CENTER_LON, MX, MY, Coast
from vts.label import is_target, load_specs
from vts.normalize import KT
from vts.pairing import SOG_MOVING, pair_slice
from vts.stream import COAST_MAX, MOV_HOLD, R_PAIR_M, R_SESSION_NM, SOG_MAX, VPOS_MAX, Model, Pair, seq_of, static_of

# 판정 행 — vts.stream 판정 표(ROW_SCHEMA)에서 라벨 주석(sid·y)을 뺀 열. 라벨은 판정에 쓰지 않으므로 판정기 밖에서 붙입니다
ROW_COLS = ["ep", "ship_a", "ship_b", "r0", "r1", "g0", "g1", "dcpa_nm", "tcpa_min", "rng_nm",
            "land", "scope", "fill", "range_rate_kt", "rel_speed_kt"]
SHIP_COLS = ["ep", "code", "lat", "lon", "cog", "sog", "age"]   # 틱별 선박 위치(외삽 포함) — 콘솔 지도용


class Engine:
    def __init__(self, model_dir: Path, spec: dict, specs_path: Path | None, *, tick: int = 3,
                 mov_hold: float = MOV_HOLD, land_every: int = 5, amp: bool = True):
        if spec.get("label_mode") != "actual":
            raise ValueError("실제 근접 사건 학습셋 spec 이 아닙니다")
        self.T = int(spec["T"]); self.ring_n = self.T + 1; self.min_fill = float(spec["min_fill"])
        self.grid = GRID_SEC; self.tick_sec = tick; self.hold = float(mov_hold); self.land_every = land_every
        self.coast = Coast()
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = Model(Path(model_dir), spec, self.dev, amp)
        # 제원 — 관제대상 판정(scope)과 길이·폭 피처. 양쪽 다 있어야 판정합니다
        self.live = specs_path is None
        if self.live:                                 # 실시간: push 로 받은 값만 — 모르는 배는 키가 없음
            self.specs = None; self.LOA, self.BEAM, self.TGT = {}, {}, set()
            self.spec_log = []                        # (ep, code, loa, beam, target) — 값이 바뀔 때마다
        else:                                         # 고정 표
            self.specs = load_specs(Path(specs_path))
            sp = pd.read_parquet(specs_path, columns=["ship_code", "loa", "beam"])
            self.LOA = dict(zip(sp.ship_code, sp.loa.astype(float))); self.BEAM = dict(zip(sp.ship_code, sp.beam.astype(float)))
        # ① 수신 상태
        self.ship = {}        # code -> dict(ep, lat, lon, sog, cog, mov)   mov = 마지막으로 이동 중(sog>1kt · COG 유효)이었던 수신 시각
        self.rej = {"jump": 0, "sog": 0, "cog": 0, "late": 0}
        # ② 판정 상태
        self.pairs = {}       # (a,b) -> Pair   쌍별 10초 슬롯 이력(링버퍼)
        self.scope_cache = {} # (a,b) -> bool   관제대상 포함 쌍인가
        self.k = 0            # 지금까지 돈 틱 수 (육지 재판정 간격용)
        self.n_act = self.n_cand = 0                  # 마지막 틱의 활성 선박 수 · 8nm 쌍 수 (진행 표시용)
        self.n_pred_ticks = self.n_scored = 0

    def push(self, code: str, ep: int, lat: float, lon: float, sog: float, cog: float,
             loa: float | None = None, beam: float | None = None, target: bool | None = None) -> None:
        """메시지 하나 — sog kt, cog 도(측정불가는 NaN), ep 정수 초.
        loa·beam·target 은 실시간 제원 방식에서만 씀(그 시점까지 받은 제원, 모르면 None). 고정 표 방식이면 무시."""
        if self.live:
            self._spec(code, ep, loa, beam, bool(target))
        s = self.ship.get(code)
        if s is not None:
            if ep < s["ep"]:
                self.rej["late"] += 1; return             # 늦게 온(순서 뒤바뀐) 메시지 — 현재 상태보다 오래되면 무시
            if ep > s["ep"]:
                dt = ep - s["ep"]
                step = np.hypot((lon - s["lon"]) * MX, (lat - s["lat"]) * MY)
                if dt < 300 and step / dt / KT > VPOS_MAX:
                    self.rej["jump"] += 1; return         # 위치 점프 — preprocess 의 frame_valid=false 에 해당
        if sog > SOG_MAX:
            self.rej["sog"] += 1; sog = np.nan
        if np.isnan(cog):
            self.rej["cog"] += 1
        mov = s["mov"] if s is not None else -np.inf
        if sog > SOG_MOVING and not np.isnan(cog):
            mov = ep                                      # 이동 중 — 정지 유예 시계 재시작
        self.ship[code] = {"ep": ep, "lat": lat, "lon": lon, "sog": sog, "cog": cog, "mov": mov}

    def _spec(self, code: str, ep: int, loa, beam, target: bool) -> None:
        """실시간 제원 갱신 — 바뀐 경우에만 기록. 누적기는 한 번 정한 길이·폭을 지우지 않으므로 None 은 '아직 모름'."""
        old = (self.LOA.get(code), self.BEAM.get(code), code in self.TGT)
        new = (float(loa) if loa is not None else old[0], float(beam) if beam is not None else old[1], target)
        if new == old:
            return
        if new[0] is not None:
            self.LOA[code], self.BEAM[code] = new[0], new[1]
        if target:
            self.TGT.add(code)
        else:
            self.TGT.discard(code)
        self.spec_log.append((ep, code, new[0], new[1], target))

    def _scope(self, key) -> bool:
        """관제대상이 한 척 이상 낀 쌍인가 — 고정 표는 쌍이 처음 생길 때 정한 값, 실시간은 지금 아는 값."""
        if self.live:
            return key[0] in self.TGT or key[1] in self.TGT
        return self.scope_cache[key]

    def tick(self, t: int, record: bool = True, ships: bool = False) -> tuple[list, list]:
        """t 까지 push 된 것으로 판정 → (판정 행 [ROW_COLS], 선박 행 [SHIP_COLS]).
        record=False 는 리드 구간 — 쌍 이력만 쌓고 육지 판정·추론·출력은 하지 않습니다."""
        k = self.k; self.k += 1
        rows, ship_rows = [], []
        self.n_cand = 0
        act = [(c, s) for c, s in self.ship.items() if t - s["ep"] <= COAST_MAX]     # 활성 선박: 최근 수신, 외삽
        self.n_act = len(act)
        if not act:
            return rows, ship_rows
        cds = np.array([c for c, _ in act]); order = np.argsort(cds); cds = cds[order]; act = [act[i] for i in order]
        age = np.array([t - s["ep"] for _, s in act], float)
        sog = np.array([s["sog"] for _, s in act], float); cog = np.array([s["cog"] for _, s in act], float)
        lat = np.array([s["lat"] for _, s in act], float); lon = np.array([s["lon"] for _, s in act], float)
        vx = np.where(np.isnan(sog) | np.isnan(cog), 0.0, sog * KT * np.sin(np.radians(cog)))
        vy = np.where(np.isnan(sog) | np.isnan(cog), 0.0, sog * KT * np.cos(np.radians(cog)))
        x = (lon - CENTER_LON) * MX + vx * age; y = (lat - CENTER_LAT) * MY + vy * age      # 등속 외삽 (normalize 와 같은 투영)
        if record and ships:
            lat_dr = CENTER_LAT + y / MY; lon_dr = CENTER_LON + x / MX
            ship_rows.extend(zip([t] * len(cds), cds.tolist(), lat_dr.astype(np.float32), lon_dr.astype(np.float32),
                                 cog.astype(np.float32), sog.astype(np.float32), age.astype(np.int16)))
        # 페어링 대상: 이동 중(sog>1kt) 이거나 최근 hold초 안에 이동 중이었던 배 & COG 유효 (정지 유예)
        mov = np.array([s["mov"] for _, s in act], float)
        m = ((sog > SOG_MOVING) | (t - mov <= self.hold)) & ~np.isnan(cog) & ~np.isnan(sog)
        if m.sum() < 2:
            return rows, ship_rows
        idx_m = np.flatnonzero(m)
        r = pair_slice(x[idx_m], y[idx_m], vx[idx_m], vy[idx_m], cog[idx_m], R_PAIR_M)
        if r is None:
            return rows, ship_rows
        i, j = idx_m[r["i"]], idx_m[r["j"]]
        n = len(i)
        interp = (age > 0).astype(float)
        gap = np.where(age <= 3, np.maximum(age, 3 - age), age)        # 앞뒤 실측 간격 근사
        grid, ring_n, T = self.grid, self.ring_n, self.T
        slot = int(round(t / grid)); dist = abs(t - slot * grid); ri = slot % ring_n
        rowv = np.column_stack([r["rng_nm"], r["dcpa_nm"], r["tcpa_raw"], r["range_rate"], r["rel_speed"],
                                r["brg_rel_ab"], r["hdg_rel_ab"], r["brg_rel_ba"], r["hdg_rel_ba"],
                                sog[i], sog[j], cog[i], cog[j], interp[i], interp[j], np.maximum(gap[i], gap[j]),
                                r["tcpa_valid"].astype(float)]).astype(np.float32)
        # 쌍 이력 갱신 — 10초 슬롯마다 격자 시각에 가장 가까운 틱의 값
        cand = []
        for q in range(n):
            key = (cds[i[q]], cds[j[q]])
            p = self.pairs.get(key)
            if p is None:
                p = self.pairs[key] = Pair(len(self.pairs), ring_n)
                if not self.live:
                    self.scope_cache[key] = is_target(key[0], self.specs) or is_target(key[1], self.specs)
            if p.slot[ri] != slot or dist < p.dist[ri]:
                p.ring[ri] = rowv[q]; p.slot[ri] = slot; p.dist[ri] = dist
            if record and r["rng_nm"][q] < R_SESSION_NM and k - p.land_k >= self.land_every:
                p.land = self.coast.cross(x[i[q]], y[i[q]], x[j[q]], y[j[q]]); p.land_k = k
            cand.append((q, p, key, self._scope(key)))
        self.n_cand = len(cand)
        if not record:
            return rows, ship_rows
        # 판정 후보: 6nm 안 + 양쪽 제원 + 관제대상 포함 + 이력 min_fill 이상 → 방향 둘(a 기준·b 기준)을 모델로
        want = np.arange(slot - T + 1, slot + 1)
        seqs, stats, meta, fills = [], [], [], {}
        for q, p, key, scope in cand:
            if r["rng_nm"][q] >= R_SESSION_NM: continue
            la_, lb_ = self.LOA.get(key[0], np.nan), self.LOA.get(key[1], np.nan)
            if np.isnan(la_) or np.isnan(lb_) or not scope: continue
            rid = want % ring_n
            present = (p.slot[rid] == want)
            fills[q] = float(present.mean())
            if fills[q] < self.min_fill: continue
            h = np.where(present[:, None], p.ring[rid], 0.0)            # (T, 열)
            for d in (0, 1):
                own_a = (d == 0)
                ecm = int(r["ecm_ab"][q] if own_a else r["ecm_ba"][q]); bs = float(r["bsec_ab"][q] if own_a else r["bsec_ba"][q]); hs = float(r["hsec_ab"][q] if own_a else r["hsec_ba"][q])
                lo_, lt_ = (la_, lb_) if own_a else (lb_, la_)
                bo_, bt_ = (self.BEAM.get(key[0], np.nan), self.BEAM.get(key[1], np.nan)) if own_a else (self.BEAM.get(key[1], np.nan), self.BEAM.get(key[0], np.nan))
                seqs.append(seq_of(h, present, own_a)); stats.append(static_of(ecm, bs, hs, lo_, lt_, bo_, bt_)); meta.append((q, d))
        pred = {}
        if seqs:
            X = np.stack(seqs); S = np.stack(stats); self.n_pred_ticks += 1; self.n_scored += len(seqs)
            sc = self.model.score(X, S)
            for n_, (q, d) in enumerate(meta):
                pred[(q, d)] = (float(sc[n_]), int(np.searchsorted(self.model.th, sc[n_])))
        # 판정 행 — 6nm 안의 모든 쌍 (판정 안 한 쌍은 r = NaN, g = -1). 출력은 해사 단위(kt)
        for q, p, key, scope in cand:
            if r["rng_nm"][q] >= R_SESSION_NM: continue
            p0 = pred.get((q, 0), (np.nan, -1)); p1 = pred.get((q, 1), (np.nan, -1))
            rows.append((t, key[0], key[1], p0[0], p1[0], p0[1], p1[1],
                         float(r["dcpa_nm"][q]), float(r["tcpa_raw"][q]), float(r["rng_nm"][q]), int(p.land), int(scope),
                         fills.get(q, np.nan), float(r["range_rate"][q]) / KT, float(r["rel_speed"][q]) / KT))
        return rows, ship_rows
