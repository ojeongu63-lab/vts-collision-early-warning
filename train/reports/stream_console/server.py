"""평가 콘솔 서버 — 스트리밍 판정(reports/stream/*_full.parquet)을 실시간 관제 화면처럼 재생하고 라벨(사후 정답)과 대조.

화면(console.html)은 20분 조각을 받아 3초 틱으로 재생합니다. 선박 위치는 스트리밍이 그 틱에 본 외삽 위치이고,
쌍의 등급은 스트리밍 판정(g0/g1: 자선=a / 자선=b 방향), 라벨 등급은 같은 시각(10초 격자)의 y_tau 입니다.
마스크(범위 밖·중복·동행·육지·접현)의 억제는 판정에 없고 화면의 표시 규칙으로 둡니다(2026-08-27 결정).

    GET /                      화면
    GET /api/sessions          세션 목록(스트리밍 결과가 있는 것) · 범위 · 준비 상태
    GET /api/static            관제구역 · 공식 해안선/통항분리/선석 · 정박지/도선구역 · 임계 · 범주 정의
    GET /api/chunk?s=&t0=      20분 조각: 3초 틱마다 선박(외삽 위치·수신 경과초) + 쌍(스트리밍 등급·r · 라벨 등급·τ′ · 플래그 · 관점별 조우유형)
    GET /api/pair?s=&a=&b=     선박 쌍 하나의 세션 전체 시계열 (타임라인)
    GET /api/density?s=        5분 구간별 스트리밍 W/A/E 쌍·틱 수 · 라벨 경보 프레임 수 (전체 rows · 관제범위 안 rows_in)
    GET /api/cases?s=          검토 사례: 사건(예고 시간·누락·늦음) · 오경보 구간(A/W) · 마스크 구간에 낸 경보 (+ in_zone) · 성적 summary(전체)/summary_in(관제범위 안)

관제범위 = 두 척 중 한 척이라도 4개 관제 섹터 안 (2026-08-27 사용자 결정: 부산 밖은 세지 않음 — 화면 기본은 범위 안만 표시·집계).

사용:  ../.venv/bin/python reports/stream_console/server.py            # http://127.0.0.1:8766
       ../.venv/bin/python reports/stream_console/server.py --prepare  # 캐시만 만들고 종료
       다른 저장소의 세션이면 --stream-dir(판정 표) · --cache-dir · --scenarios-dir · --specs(제원) · --labels-dir(라벨) 를 그쪽으로
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / "cache"
STREAM = ROOT / "reports/stream"
LABELS = ROOT / "data/labels_actual"
sys.path.insert(0, str(ROOT / "src"))
from vts.label import is_target, load_specs  # noqa: E402
from vts.pairing import ecm_lookup  # noqa: E402   조우유형(ECM-I) — 배치 pairing 과 같은 규칙
from vts.geo import load_khoa, pip  # noqa: E402   공식 층 로더·다각형 판정 (vts.geo)

_LP = LABELS / "spec.json"   # 라벨은 사후 검토용 — 없어도 서버는 뜬다(운용 화면 전용). spec 없으면 라벨 정의 기본값
LSPEC = json.load(open(_LP)) if _LP.exists() else None
MASK_REASONS = list(LSPEC["mask_reasons"]) if LSPEC else ["", "scope", "dup", "comp", "land", "start", "along"]
MASK_LABELS = {"scope": "범위 밖(관제대상 없음)", "dup": "R1 중복 트랙", "comp": "R2 동행", "land": "R3 육지 교차",
               "start": "R4 이미 붙어서 시작", "along": "R5c 접현"}
WARN_MAX = float(LSPEC["grades"]["warn_max_min"]) if LSPEC else 15.0
TICK = 3             # 초. 스트리밍 틱
GRID = 10            # 초. 라벨 격자
CHUNK = 1200         # 초. 화면에 주는 조각 길이
BIN = 300            # 초. 밀도 구간
EP_GAP = 60          # 초. 오경보 구간을 끊는 공백
FA_MIN_SEC = {1: 60, 2: 30}   # 오경보 구간 최소 길이 — W 60초, A 30초 (한 틱짜리 깜빡임은 제외)
LATE_MIN = 5.0       # 분. 이보다 짧은 예고는 '늦은 예고'
ECM = ["NA", "SF", "OT", "CR", "HO", "AM"]
SCN_DIR = HERE / "scenarios"   # 실시간 모드 '시나리오' 탭 — 세션별 JSON (처음엔 판정 표에서 자동 생성, 손으로 고쳐도 됨)
SCN_GAP = 600   # 초. 같은 쌍의 판정 틱이 이만큼 넘게 끊기면 새 판정 구간(= 새 시나리오)
SCN_PRE = 30    # 초. 첫 판정 틱 앞 여유 ('판정 없음 → 판정' 전환이 보이게)
SCN_PRE_ALERT = 120   # 초. 시나리오 화면 시작 = 첫 화면 경보(W+) 이만큼 앞 (단 첫 판정 30초 전보다 앞서지 않음) — 2026-08-28 사용자: 경보 조금 전부터
CATS = [("event", "R", "사건 전체", "라벨 사건(실제 근접 ≤0.3nm)마다 — 값은 화면 등급(육지 억제 뒤) 첫 W 이상 경보가 T* 보다 앞선 분 (라벨 예고 창 안, 직전 사건 T* 이후 틱만)"),
        ("event_miss", "A", "사건인데 경보 없음", "판정은 했는데 라벨 예고 창(≤15분) 동안 화면 등급 W 이상을 한 번도 내지 않은 사건"),
        ("event_unjudged", "M", "사건인데 판정 대상 아님", "예고 창 동안 스트리밍이 한 번도 판정하지 않은 사건 — 제원 결측(fill 없음, 배치 학습셋에서도 제외) 또는 이력 부족(fill<30%)"),
        ("event_late", "A", "늦은 예고 (<5분)", f"첫 경보가 T* 보다 {LATE_MIN:.0f}분 미만 앞선 사건"),
        ("event_noA", "B", "Alarm 없이 지나감", "예고 창 동안 화면 등급 Alarm 이상이 한 번도 없었던 사건 (W 만)"),
        ("fa_alarm", "A", "Alarm 오경보 구간", f"라벨 평시인데 화면 등급(육지 억제 뒤) Alarm 이상이 {FA_MIN_SEC[2]}초 이상 이어짐 (쌍 단위, 60초 공백까지 한 구간; 배치 [8]과 정의가 달라 직접 비교 불가)"),
        ("fa_warn", "B", "Warning 오경보 구간", f"라벨 평시인데 화면 등급 Warning 이 {FA_MIN_SEC[1]}초 이상 이어짐 (쌍 단위, 60초 공백까지 한 구간)"),
        ("land_sup", "M", "육지 교차로 억제된 경보", "스트리밍 Alarm 이상인데 두 척 연결선이 공식 해안선과 교차해 화면에서 억제 — 규칙이 맞는지 확인"),
        ("masked_alert", "M", "마스크 구간에 낸 경보", "라벨이 마스크(y=-1, 육지 제외)한 프레임에서 화면 등급 Alarm 이상 — 중복·동행·접현 등 콘솔 억제 후보"),
        ("nolabel_alert", "M", "라벨 없는 쌍에 낸 경보", "배치 조우세션에 없는 쌍·시각(6nm 경계·세션 공백)에서 스트리밍 Alarm 이상")]
CAT_IDX = {k: i for i, (k, _, _, _) in enumerate(CATS)}


def q(name: str) -> str:
    return name.replace("'", "''")


class Data:
    def __init__(self, sessions, threads, verbose=False, specs=None, labels_dir=None):
        self.verbose = verbose
        self.lab_root = Path(labels_dir) if labels_dir else LABELS   # 다른 원천 세션(예: AIS 원문)은 그 라벨 루트
        found = sorted(p.name[len("stream_"):-len("_3s_full.parquet")] for p in STREAM.glob("stream_session_*_3s_full.parquet")
                       if (STREAM / f"ships_{p.name[len('stream_'):-len('_3s_full.parquet')]}_3s_full.parquet").exists())
        self.sessions = [s for s in (sessions or found) if s in found]
        if not self.sessions:
            sys.exit(f"[error] {STREAM} 에 stream_<세션>_3s_full.parquet + ships_<세션>_3s_full.parquet 쌍이 없습니다 — vts.stream --ships 로 먼저 만드세요")
        self.con = duckdb.connect()
        self.con.execute("SET memory_limit='24GB'"); self.con.execute(f"SET threads={threads}")
        zones = json.load(open(ROOT / "data/static/busan_vts_zones.json"))["zones"]
        self.zones = [{"key": k, "label": v["label"], "points": v["points"]} for k, v in zones.items()]
        self.khoa = load_khoa()
        kc = ROOT / "data/static/busan_kcg_areas.json"
        self.kcg = json.load(open(kc)) if kc.exists() else {"anchorages": [], "pilot_areas": []}
        self.specs = load_specs(Path(specs) if specs else ROOT / "data/static/ship_specs.parquet")
        self.th = json.load(open(ROOT / "models/tcn_B_actual/thresholds_op.json"))["thresholds"]
        self.labeled = {s: (self.lab_root / s).is_dir() and any((self.lab_root / s).glob("*.parquet")) for s in self.sessions}
        self.meta = {s: self._meta(s) for s in self.sessions}
        self.state = {s: "ready" if (CACHE / s / "cases.json.gz").exists() else "pending" for s in self.sessions}

    def stream(self, s): return f"read_parquet('{STREAM}/stream_{s}_3s_full.parquet')"
    def ships(self, s):  return f"read_parquet('{STREAM}/ships_{s}_3s_full.parquet')"
    def labels(self, s):
        """라벨은 판정 표가 덮는 시각만 — 판정을 일부 창(--start/--hours)만 돌린 세션에서 창 밖 사건이 '누락'으로 잡히지 않게. 세션 전체 판정이면 그대로."""
        m = self.meta.get(s) if hasattr(self, "meta") else None
        src = f"read_parquet('{self.lab_root}/{s}/*.parquet')"
        return f"(SELECT * FROM {src} WHERE epoch(t) BETWEEN {m['t0']} AND {m['t1']})" if m else src
    def runs_path(self, s): return CACHE / s / "alert_runs.parquet"
    def cur(self): return self.con.cursor()

    def build_runs(self, s, c):
        """연속 경보 구간(쌍 단위, 화면 등급 = 육지 억제 뒤, 60초 공백까지 한 구간) — 경보 지속 시간·확인(ACK) 단위."""
        p = self.runs_path(s)
        if p.exists():
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        c.execute(f"""COPY (
            WITH a AS (SELECT ship_a, ship_b, ep FROM {self.stream(s)} WHERE scope = 1 AND land = 0 AND greatest(g0, g1) >= 1),
                 s AS (SELECT *, CASE WHEN ep - lag(ep) OVER (PARTITION BY ship_a, ship_b ORDER BY ep) > {EP_GAP} THEN 1 ELSE 0 END brk FROM a),
                 g AS (SELECT *, sum(brk) OVER (PARTITION BY ship_a, ship_b ORDER BY ep ROWS UNBOUNDED PRECEDING) grp FROM s)
            SELECT ship_a, ship_b, min(ep)::BIGINT t_start, max(ep)::BIGINT t_end FROM g GROUP BY ship_a, ship_b, grp
        ) TO '{p}' (FORMAT PARQUET)""")   # (since/until 은 DuckDB 예약어라 t_start/t_end)

    # ---- 관제범위(4개 섹터) 판정 — 두 척 중 한 척이라도 섹터 안이면 감시 대상 (화면의 JS pip 와 같은 규칙) ----
    def _any_zone(self, la, lo):
        la = np.asarray(la, np.float64); lo = np.asarray(lo, np.float64)
        ok = ~(np.isnan(la) | np.isnan(lo)); hit = np.zeros(len(la), bool)
        if ok.any():
            for z in self.zones:
                h = np.zeros(len(la), bool); h[ok] = pip(la[ok], lo[ok], z["points"]); hit |= h
        return hit

    def zone_at(self, s, c, df, tol=0):
        """행(ship_a, ship_b, ep)마다 그 시각(tol>0 이면 ep-tol..ep 의 최신 위치) 두 척 중 한 척이라도 관제구역 안인가."""
        if df.empty:
            return np.zeros(0, bool)
        c.register("_q", df[["ship_a", "ship_b", "ep"]].reset_index(drop=True).reset_index().rename(columns={"index": "i"}))
        cond = "s.ep = q.ep" if tol == 0 else f"s.ep BETWEEN q.ep - {int(tol)} AND q.ep"
        pos = c.execute(f"""
            WITH sa AS (SELECT q.i, arg_max(s.lat, s.ep) la, arg_max(s.lon, s.ep) lo FROM _q q JOIN {self.ships(s)} s ON s.code = q.ship_a AND {cond} GROUP BY q.i),
                 sb AS (SELECT q.i, arg_max(s.lat, s.ep) la, arg_max(s.lon, s.ep) lo FROM _q q JOIN {self.ships(s)} s ON s.code = q.ship_b AND {cond} GROUP BY q.i)
            SELECT q.i, sa.la la_a, sa.lo lo_a, sb.la la_b, sb.lo lo_b FROM _q q LEFT JOIN sa USING (i) LEFT JOIN sb USING (i) ORDER BY q.i""").df()
        c.unregister("_q")
        assert len(pos) == len(df)
        return self._any_zone(pos.la_a, pos.lo_a) | self._any_zone(pos.la_b, pos.lo_b)

    def zone_window(self, s, c, df):
        """항목(ship_a, ship_b, t0, t1)마다 창 안 어느 틱(30초 표본)에서든 한 척이라도 관제구역 안이면 True. 표본이 없으면 t0 시각으로 판정."""
        if df.empty:
            return np.zeros(0, bool)
        w = df[["ship_a", "ship_b", "t0", "t1"]].reset_index(drop=True).reset_index().rename(columns={"index": "i"})
        c.register("_w", w)
        sub = f"(SELECT code, ep, lat, lon FROM {self.ships(s)} WHERE (ep % 30) < {TICK})"
        pos = c.execute(f"""
            SELECT w.i, s.lat la, s.lon lo FROM _w w JOIN {sub} s ON s.code = w.ship_a AND s.ep BETWEEN w.t0 AND w.t1
            UNION ALL SELECT w.i, s.lat la, s.lon lo FROM _w w JOIN {sub} s ON s.code = w.ship_b AND s.ep BETWEEN w.t0 AND w.t1""").df()
        c.unregister("_w")
        inz = np.zeros(len(df), bool)
        if len(pos):
            hit = self._any_zone(pos.la, pos.lo)
            np.logical_or.at(inz, pos.i.to_numpy()[hit], True)
        # 창이 30초 표본 격자를 비켜 간 짧은 항목은 t0 시각으로
        sampled = np.zeros(len(df), bool)
        if len(pos): sampled[np.unique(pos.i.to_numpy())] = True
        rest = ~sampled
        if rest.any():
            q = df.loc[rest, ["ship_a", "ship_b"]].copy(); q["ep"] = df.loc[rest, "t0"].to_numpy()
            inz[rest] = self.zone_at(s, c, q, tol=30)
        return inz

    def ship_info(self, code):
        gt, loa, ty = self.specs.get(code, (None, None, ""))
        return {"code": code, "loa": (None if loa is None else round(loa, 1)), "type": ty or None, "target": bool(is_target(code, self.specs))}

    def _meta(self, s):
        p = CACHE / s / "meta.json"
        if p.exists():
            return json.load(open(p))
        c = self.cur()
        g = c.execute(f"SELECT min(ep), max(ep), count(DISTINCT code) FROM {self.ships(s)}").fetchone()
        st = c.execute(f"""SELECT count(*), sum(CASE WHEN g0>=0 THEN 1 ELSE 0 END), sum(CASE WHEN greatest(g0,g1)>=2 THEN 1 ELSE 0 END),
                                  count(DISTINCT ship_a||'|'||ship_b) FROM {self.stream(s)}""").fetchone()
        m = {"name": s, "t0": int(g[0]), "t1": int(g[1]), "n_ships": int(g[2]), "n_rows": int(st[0]), "n_judged": int(st[1]),
             "n_alarm_ticks": int(st[2]), "n_pairs": int(st[3])}
        m["hours"] = round((m["t1"] - m["t0"]) / 3600, 1)
        p.parent.mkdir(parents=True, exist_ok=True); json.dump(m, open(p, "w"))
        return m

    # ---- 조각 ---------------------------------------------------------------
    def chunk(self, s, t0):
        t0 = int(t0) // CHUNK * CHUNK; t1 = t0 + CHUNK
        c = self.cur(); tq = time.time()
        # smax = 최근 180초 안 최대 sog — 선박 기호(삼각/원)를 이걸로 정해 0.5kt 근처에서 모양이 틱마다 뒤집히지 않게 (2026-08-28, 깜빡임의 주원인;
        # 6시간 실측 뒤집힘 1,496/h → 60초 창 267/h → 180초 창 168/h. 판정의 정지 유예 180초와 같은 값)
        sh = c.execute(f"""SELECT code, ep, lat, lon, cog, sog, age, smax FROM (
                             SELECT code, ep, lat, lon, cog, sog, age,
                                    max(sog) OVER (PARTITION BY code ORDER BY ep RANGE BETWEEN 180 PRECEDING AND CURRENT ROW) smax
                             FROM {self.ships(s)} WHERE ep >= {t0 - 180} AND ep < {t1}) WHERE ep >= {t0} ORDER BY ep""").df()
        self.build_runs(s, c)
        lsrc = (f"""SELECT ship_a, ship_b, epoch(t)::BIGINT ep, y_tau, tau_min, event_id, t_star, mask_reason
                       FROM {self.labels(s)} WHERE epoch(t) >= {t0 - GRID} AND epoch(t) < {t1 + GRID}"""
                if self.labeled[s] else   # 라벨 없는 세션 — 빈 라벨 (운용 화면 전용)
                """SELECT NULL::VARCHAR ship_a, NULL::VARCHAR ship_b, NULL::BIGINT ep, NULL::INTEGER y_tau,
                       NULL::DOUBLE tau_min, NULL::INTEGER event_id, NULL::BIGINT t_star, NULL::VARCHAR mask_reason WHERE FALSE""")
        pr = c.execute(f"""
            WITH l AS ({lsrc}),
                 r AS (SELECT * FROM read_parquet('{self.runs_path(s)}') WHERE t_end >= {t0} AND t_start < {t1}),
                 sh AS (SELECT code, ep, lat, lon, cog FROM {self.ships(s)} WHERE ep >= {t0} AND ep < {t1})
            SELECT p.ep, p.ship_a, p.ship_b, p.r0, p.r1, p.g0, p.g1, p.dcpa_nm, p.tcpa_min, p.rng_nm, p.land, p.scope, p.fill,
                   l.y_tau, l.tau_min, l.event_id, l.t_star, l.mask_reason, r.t_start AS since,
                   sa.lat la_a, sa.lon lo_a, sa.cog cog_a, sb.lat la_b, sb.lon lo_b, sb.cog cog_b
            FROM {self.stream(s)} p LEFT JOIN l ON l.ship_a = p.ship_a AND l.ship_b = p.ship_b AND l.ep = (p.ep // {GRID}) * {GRID}
                 LEFT JOIN r ON r.ship_a = p.ship_a AND r.ship_b = p.ship_b AND p.ep BETWEEN r.t_start AND r.t_end
                 LEFT JOIN sh sa ON sa.code = p.ship_a AND sa.ep = p.ep
                 LEFT JOIN sh sb ON sb.code = p.ship_b AND sb.ep = p.ep
            WHERE p.ep >= {t0} AND p.ep < {t1} ORDER BY p.ep""").df()
        tq = time.time() - tq; tb = time.time()
        # 관점별 조우유형(ECM-I): 판정 표에는 없으므로 그 틱의 외삽 위치·침로로 재계산 (pairing.pair_slice 와 같은 방위·헤딩 정의)
        la_a = pr.la_a.astype("float64").to_numpy(); lo_a = pr.lo_a.astype("float64").to_numpy()
        la_b = pr.la_b.astype("float64").to_numpy(); lo_b = pr.lo_b.astype("float64").to_numpy()
        ca = pr.cog_a.astype("float64").to_numpy(); cb = pr.cog_b.astype("float64").to_numpy()
        phi = np.radians((la_a + la_b) / 2)
        abrg = np.degrees(np.arctan2(np.radians(lo_b - lo_a) * np.cos(phi), np.radians(la_b - la_a))) % 360.0
        ecm_ab = np.zeros(len(pr), np.int8); ecm_ba = np.zeros(len(pr), np.int8)
        okc = ~(np.isnan(abrg) | np.isnan(ca) | np.isnan(cb))
        if okc.any():
            ecm_ab[okc] = ecm_lookup((abrg[okc] - ca[okc]) % 360.0, (cb[okc] - ca[okc]) % 360.0)[2]
            ecm_ba[okc] = ecm_lookup((abrg[okc] + 180.0 - cb[okc]) % 360.0, (ca[okc] - cb[okc]) % 360.0)[2]
        codes = sorted(set(sh.code) | set(pr.ship_a) | set(pr.ship_b)); ci = {k: i for i, k in enumerate(codes)}
        keys = sorted(set(pr.ship_a + "|" + pr.ship_b)); ki = {k: i for i, k in enumerate(keys)}
        ticks = np.arange(t0, t1, TICK)
        sep = sh.ep.to_numpy(); sb = np.searchsorted(sep, ticks); se = np.searchsorted(sep, ticks + TICK)
        sc = sh.code.map(ci).to_numpy(); slat = sh.lat.astype("float64").round(5).to_numpy(); slon = sh.lon.astype("float64").round(5).to_numpy()
        scog = sh.cog.astype("float64").to_numpy(); ssog = sh.sog.astype("float64").to_numpy(); sage = sh.age.to_numpy(); smax = sh.smax.astype("float64").to_numpy()
        pep = pr.ep.to_numpy(); pb = np.searchsorted(pep, ticks); pe = np.searchsorted(pep, ticks + TICK)
        pa_ = pr.ship_a.map(ci).to_numpy(); pbb = pr.ship_b.map(ci).to_numpy(); pk = (pr.ship_a + "|" + pr.ship_b).map(ki).to_numpy()
        g0 = pr.g0.to_numpy().astype(int); g1 = pr.g1.to_numpy().astype(int); gmax = np.maximum(g0, g1)
        r0 = pr.r0.astype("float64").to_numpy(); r1 = pr.r1.astype("float64").to_numpy(); rmax = np.fmax(r0, r1)
        y = pr.y_tau.fillna(-9).astype(int).to_numpy(); tau = pr.tau_min.astype("float64").to_numpy()
        dc = pr.dcpa_nm.astype("float64").round(2).to_numpy(); tc = pr.tcpa_min.astype("float64").round(1).to_numpy(); rg = pr.rng_nm.astype("float64").round(2).to_numpy()
        land = pr.land.to_numpy().astype(int); scope = pr.scope.to_numpy().astype(int); fill = pr.fill.astype("float64").round(2).to_numpy()
        ri = {k: i for i, k in enumerate(MASK_REASONS)}; reason = pr.mask_reason.map(ri).fillna(0).astype(int).to_numpy()
        since = pr.since.astype("float64").to_numpy()
        since = since - np.mod(since - t0, TICK)   # 세션 틱 위상이 3초 격자와 어긋나도(session_15 +1초) 화면 틱(t0 + 3k)에 맞춤 → 지속 시간이 음수가 안 됨
        frames = []
        for k, t in enumerate(ticks):
            ships = [[int(sc[i]), float(slat[i]), float(slon[i]), (None if np.isnan(scog[i]) else round(float(scog[i]), 1)),
                      (None if np.isnan(ssog[i]) else round(float(ssog[i]), 1)), int(sage[i]), (None if np.isnan(smax[i]) else round(float(smax[i]), 1))] for i in range(sb[k], se[k])]
            pairs = [[int(pa_[i]), int(pbb[i]), int(gmax[i]), int(g0[i]), int(g1[i]), (None if np.isnan(rmax[i]) else round(float(rmax[i]), 3)),
                      int(y[i]), (None if np.isnan(tau[i]) else round(float(tau[i]), 1)), float(dc[i]), float(tc[i]), float(rg[i]),
                      int(land[i]), int(scope[i]), (None if np.isnan(fill[i]) else float(fill[i])), int(pk[i]), int(reason[i]),
                      (None if np.isnan(since[i]) else int(since[i])), int(ecm_ab[i]), int(ecm_ba[i])]
                     for i in range(pb[k], pe[k])]
            frames.append({"t": int(t), "ships": ships, "pairs": pairs})
        if self.verbose:
            print(f"[chunk {s} {t0}] 조회 {tq:.2f}s 조립 {time.time() - tb:.2f}s 선박행 {len(sh):,} 쌍행 {len(pr):,}")
        return {"session": s, "t0": t0, "t1": t1, "tick": TICK, "codes": codes, "ships": [self.ship_info(c_) for c_ in codes],
                "sids": keys, "frames": frames}

    # ---- 쌍 시계열 ---------------------------------------------------------
    def pair(self, s, a, b):
        c = self.cur()
        lsrc = (f"""SELECT epoch(t)::BIGINT ep, y_tau, tau_min, event_id, t_star, mask_reason FROM {self.labels(s)}
                       WHERE ship_a = '{q(a)}' AND ship_b = '{q(b)}'"""
                if self.labeled[s] else
                """SELECT NULL::BIGINT ep, NULL::INTEGER y_tau, NULL::DOUBLE tau_min, NULL::INTEGER event_id,
                       NULL::BIGINT t_star, NULL::VARCHAR mask_reason WHERE FALSE""")
        df = c.execute(f"""
            WITH p AS (SELECT * FROM {self.stream(s)} WHERE ship_a = '{q(a)}' AND ship_b = '{q(b)}'),
                 l AS ({lsrc})
            SELECT p.ep, greatest(p.g0, p.g1) g, p.g0, p.g1, p.r0, p.r1, p.dcpa_nm, p.tcpa_min, p.rng_nm, p.land, p.scope, p.fill,
                   l.y_tau, l.tau_min, l.event_id, l.t_star, l.mask_reason
            FROM p LEFT JOIN l ON l.ep = (p.ep // {GRID}) * {GRID} ORDER BY p.ep""").df()
        f = lambda v, r=2: None if pd.isna(v) else round(float(v), r)   # noqa: E731
        ri = {k: i for i, k in enumerate(MASK_REASONS)}
        rows = [[int(e), int(g), int(a0), int(a1), f(x0, 3), f(x1, 3), f(d), f(tc, 1), f(rg), int(ld), int(sc), f(fl),
                 (-9 if pd.isna(yv) else int(yv)), f(ta, 1), (-1 if pd.isna(ev) else int(ev)), (None if pd.isna(ts) else int(ts)), ri.get(mr, 0)]
                for e, g, a0, a1, x0, x1, d, tc, rg, ld, sc, fl, yv, ta, ev, ts, mr in zip(
                    df.ep, df.g, df.g0, df.g1, df.r0, df.r1, df.dcpa_nm, df.tcpa_min, df.rng_nm, df.land, df.scope, df.fill,
                    df.y_tau, df.tau_min, df.event_id, df.t_star, df.mask_reason)]
        return {"a": a, "b": b, "rows": rows, "ships": [self.ship_info(a), self.ship_info(b)]}

    # ---- 밀도 · 사례 (세션당 한 번, 캐시) ----------------------------------------
    # ---- 시나리오 (실시간 모드 탭) — 관제대상 포함·관제범위 안 쌍의 '판정 구간' 전부. 세션별 JSON (없으면 생성·저장, 손으로 고쳐도 됨) ----
    def zone_keys_at(self, s, c, df, tol=60):
        """행(ship_a, ship_b, ep)마다 ep-tol..ep 의 최신 위치로 두 척 중 먼저 섹터 안인 쪽의 섹터 key (없으면 None)."""
        if df.empty:
            return []
        c.register("_q", df[["ship_a", "ship_b", "ep"]].reset_index(drop=True).reset_index().rename(columns={"index": "i"}))
        cond = f"s.ep BETWEEN q.ep - {int(tol)} AND q.ep"
        pos = c.execute(f"""
            WITH sa AS (SELECT q.i, arg_max(s.lat, s.ep) la, arg_max(s.lon, s.ep) lo FROM _q q JOIN {self.ships(s)} s ON s.code = q.ship_a AND {cond} GROUP BY q.i),
                 sb AS (SELECT q.i, arg_max(s.lat, s.ep) la, arg_max(s.lon, s.ep) lo FROM _q q JOIN {self.ships(s)} s ON s.code = q.ship_b AND {cond} GROUP BY q.i)
            SELECT q.i, sa.la la_a, sa.lo lo_a, sb.la la_b, sb.lo lo_b FROM _q q LEFT JOIN sa USING (i) LEFT JOIN sb USING (i) ORDER BY q.i""").df()
        c.unregister("_q")
        keys = [None] * len(df)
        for la, lo in ((pos.la_a, pos.lo_a), (pos.la_b, pos.lo_b)):
            la = la.to_numpy(np.float64); lo = lo.to_numpy(np.float64); ok = ~(np.isnan(la) | np.isnan(lo))
            for z in self.zones:
                h = np.zeros(len(la), bool)
                if ok.any(): h[ok] = pip(la[ok], lo[ok], z["points"])
                for i in np.flatnonzero(h):
                    if keys[i] is None: keys[i] = z["key"]
        return keys

    def ecm_bulk(self, s, c, df, tol=60):
        """행(ship_a, ship_b, ep)마다 ep-tol..ep 의 최신 위치·침로로 관점별 조우유형 (chunk() 와 같은 정의). 없으면 None."""
        if df.empty:
            return [], []
        c.register("_q", df[["ship_a", "ship_b", "ep"]].reset_index(drop=True).reset_index().rename(columns={"index": "i"}))
        cond = f"s.ep BETWEEN q.ep - {int(tol)} AND q.ep"
        pos = c.execute(f"""
            WITH sa AS (SELECT q.i, arg_max(s.lat, s.ep) la, arg_max(s.lon, s.ep) lo, arg_max(s.cog, s.ep) cg FROM _q q JOIN {self.ships(s)} s ON s.code = q.ship_a AND {cond} GROUP BY q.i),
                 sb AS (SELECT q.i, arg_max(s.lat, s.ep) la, arg_max(s.lon, s.ep) lo, arg_max(s.cog, s.ep) cg FROM _q q JOIN {self.ships(s)} s ON s.code = q.ship_b AND {cond} GROUP BY q.i)
            SELECT q.i, sa.la la_a, sa.lo lo_a, sa.cg ca, sb.la la_b, sb.lo lo_b, sb.cg cb FROM _q q LEFT JOIN sa USING (i) LEFT JOIN sb USING (i) ORDER BY q.i""").df()
        c.unregister("_q")
        la_a, lo_a, ca = (pos[k].to_numpy(np.float64) for k in ("la_a", "lo_a", "ca")); la_b, lo_b, cb = (pos[k].to_numpy(np.float64) for k in ("la_b", "lo_b", "cb"))
        ok = ~(np.isnan(la_a) | np.isnan(la_b) | np.isnan(ca) | np.isnan(cb))
        ab, ba = [None] * len(df), [None] * len(df)
        if ok.any():
            phi = np.radians((la_a[ok] + la_b[ok]) / 2)
            abrg = np.degrees(np.arctan2(np.radians(lo_b[ok] - lo_a[ok]) * np.cos(phi), np.radians(la_b[ok] - la_a[ok]))) % 360.0
            e_ab = ecm_lookup((abrg - ca[ok]) % 360.0, (cb[ok] - ca[ok]) % 360.0)[2]
            e_ba = ecm_lookup((abrg + 180.0 - cb[ok]) % 360.0, (ca[ok] - cb[ok]) % 360.0)[2]
            for j_, i in enumerate(np.flatnonzero(ok)): ab[i] = ECM[int(e_ab[j_])]; ba[i] = ECM[int(e_ba[j_])]
        return ab, ba

    def scenarios(self, s):
        SCN_DIR.mkdir(parents=True, exist_ok=True)
        p = SCN_DIR / f"{s}.json"
        if p.exists():
            return json.load(open(p, encoding="utf-8"))
        c = self.cur(); t0_ = time.time(); m = self.meta[s]
        # 판정 구간 = 같은 쌍의 판정 틱(g0>=0)이 SCN_GAP 초 넘게 끊기지 않고 이어진 구간. 시작 = 모델이 처음 판정을 낸 틱.
        runs = c.execute(f"""
            WITH j AS (SELECT ship_a, ship_b, ep, greatest(g0, g1) g, land, rng_nm FROM {self.stream(s)} WHERE scope = 1 AND g0 >= 0),
                 s AS (SELECT *, CASE WHEN ep - lag(ep) OVER (PARTITION BY ship_a, ship_b ORDER BY ep) > {SCN_GAP} THEN 1 ELSE 0 END brk FROM j),
                 r AS (SELECT *, sum(brk) OVER (PARTITION BY ship_a, ship_b ORDER BY ep ROWS UNBOUNDED PRECEDING) grp FROM s)
            SELECT ship_a, ship_b, min(ep)::BIGINT t0, max(ep)::BIGINT t1, count(*) n,
                   max(CASE WHEN land = 0 THEN g ELSE 0 END) gmax, max(g) gmax_raw, min(rng_nm) rmin,
                   sum(CASE WHEN g >= 1 AND land = 0 THEN 1 ELSE 0 END) * {TICK} alert_sec, sum(CASE WHEN g >= 2 AND land = 0 THEN 1 ELSE 0 END) * {TICK} alarm_sec,
                   min(CASE WHEN g >= 1 AND land = 0 THEN ep END)::BIGINT t_alert, min(CASE WHEN g >= 2 AND land = 0 THEN ep END)::BIGINT t_alarm
            FROM r GROUP BY ship_a, ship_b, grp ORDER BY t0""").df()
        n_all = len(runs)
        runs = runs[self.zone_window(s, c, runs)].reset_index(drop=True)   # 관제범위: 구간 안 어느 틱이든 한 척이 섹터 안
        n_inzone = len(runs)
        runs = runs[runs.gmax >= 1].reset_index(drop=True)   # 화면 최고 등급(육지 억제 뒤)이 평시뿐인 구간은 제외 (2026-08-28 사용자)
        q = runs[["ship_a", "ship_b"]].copy(); q["ep"] = runs.t0.to_numpy()
        zk = self.zone_keys_at(s, c, q, tol=60)
        rest = [i for i, k in enumerate(zk) if k is None]   # 판정 시작 땐 섹터 밖(들어오며 판정) → 첫 경보 시각 또는 구간 중간으로
        if rest:
            q2 = runs.loc[rest, ["ship_a", "ship_b"]].copy()
            ta = runs.loc[rest, "t_alert"]; mid = ((runs.loc[rest, "t0"] + runs.loc[rest, "t1"]) // 2)
            q2["ep"] = np.where(ta.isna(), mid, ta).astype(np.int64)
            for i, k in zip(rest, self.zone_keys_at(s, c, q2, tol=60)): zk[i] = k
        rest = [i for i, k in enumerate(zk) if k is None]   # 그래도 없으면 구간 안 30초 표본 중 처음 섹터에 든 위치 (zone_window 와 같은 표본)
        if rest:
            w = runs.loc[rest, ["ship_a", "ship_b", "t0", "t1"]].reset_index(drop=True).reset_index().rename(columns={"index": "i"})
            c.register("_w", w)
            sub = f"(SELECT code, ep, lat, lon FROM {self.ships(s)} WHERE (ep % 30) < {TICK})"
            pos = c.execute(f"""
                SELECT w.i, s.ep, s.lat la, s.lon lo FROM _w w JOIN {sub} s ON s.code = w.ship_a AND s.ep BETWEEN w.t0 AND w.t1
                UNION ALL SELECT w.i, s.ep, s.lat la, s.lon lo FROM _w w JOIN {sub} s ON s.code = w.ship_b AND s.ep BETWEEN w.t0 AND w.t1
                ORDER BY 1, 2""").df()
            c.unregister("_w")
            if len(pos):
                la = pos.la.to_numpy(np.float64); lo = pos.lo.to_numpy(np.float64); ok = ~(np.isnan(la) | np.isnan(lo)); ii = pos.i.to_numpy()
                for z in self.zones:
                    h = np.zeros(len(la), bool)
                    if ok.any(): h[ok] = pip(la[ok], lo[ok], z["points"])
                    for j_ in np.flatnonzero(h):
                        if zk[rest[ii[j_]]] is None: zk[rest[ii[j_]]] = z["key"]
        qe = runs[["ship_a", "ship_b"]].copy(); qe["ep"] = np.where(runs.t_alert.isna(), runs.t0, runs.t_alert).astype(np.int64)
        e_ab, e_ba = self.ecm_bulk(s, c, qe, tol=60)   # 조우유형 = 첫 화면 경보 시점 기준 (a 관점 / b 관점)
        items = []
        for i, r in enumerate(runs.itertuples()):
            ta = None if pd.isna(r.t_alert) else int(r.t_alert)
            t_view = max(m["t0"], int(r.t0) - SCN_PRE, (ta - SCN_PRE_ALERT) if ta is not None else int(r.t0) - SCN_PRE)   # 화면 시작
            items.append({"id": i + 1, "pair": f"{r.ship_a}|{r.ship_b}", "a": r.ship_a, "b": r.ship_b, "t0": int(r.t0), "t1": int(r.t1), "n": int(r.n),
                          "t_view": int(t_view), "alert_sec": int(r.alert_sec), "alarm_sec": int(r.alarm_sec),
                          "gmax": int(r.gmax), "gmax_raw": int(r.gmax_raw), "rmin_nm": (None if pd.isna(r.rmin) else round(float(r.rmin), 2)),
                          "t_alert": (None if pd.isna(r.t_alert) else int(r.t_alert)), "t_alarm": (None if pd.isna(r.t_alarm) else int(r.t_alarm)),
                          "zone": zk[i], "ecm_ab": e_ab[i], "ecm_ba": e_ba[i], "note": ""})
        out = {"session": s, "generated": f"auto: 관제대상 포함·관제범위 안 쌍의 판정 구간 중 화면 최고 등급 W 이상 (판정 틱이 {SCN_GAP}초 넘게 끊기면 새 구간), t0 = 첫 판정 틱, 화면은 pre_sec 앞에서 시작",
               "gap_sec": SCN_GAP, "pre_sec": SCN_PRE, "pre_alert_sec": SCN_PRE_ALERT, "n_runs_all": int(n_all), "n_runs_inzone": int(n_inzone), "items": items}
        json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
        if self.verbose: print(f"[{s}] 시나리오 {len(items):,} 구간 (범위 필터 전 {n_all:,})  {time.time() - t0_:.0f}s")
        return out

    def prepare(self, s, log=print):
        d = CACHE / s; d.mkdir(parents=True, exist_ok=True)
        if (d / "cases.json.gz").exists() and (d / "density.json").exists():
            self.state[s] = "ready"; return
        self.state[s] = "building"; t0 = time.time(); c = self.cur(); m = self.meta[s]
        nb = (m["t1"] - m["t0"]) // BIN + 1
        dens = np.zeros((nb, 6), np.int64); dens_in = np.zeros((nb, 6), np.int64)   # 전체 · 관제범위 안(한 척이라도 섹터 안)
        def accum(df, col0, inz):
            b = ((df.ep.to_numpy() - m["t0"]) // BIN).astype(int); g = df.g.to_numpy().astype(int); ok = (b >= 0) & (b < nb)
            for arr, sel in ((dens, ok), (dens_in, ok & inz)):
                np.add.at(arr, (b[sel], col0 + g[sel] - 1), 1)
        st = c.execute(f"""SELECT ep, ship_a, ship_b, greatest(g0, g1) g FROM {self.stream(s)} WHERE greatest(g0, g1) >= 1""").df()
        accum(st, 0, self.zone_at(s, c, st))
        n_lb = 0
        if self.labeled[s]:
            lb = c.execute(f"""SELECT epoch(t)::BIGINT ep, ship_a, ship_b, y_tau g FROM {self.labels(s)} WHERE y_tau >= 1""").df()
            accum(lb, 3, self.zone_at(s, c, lb, tol=GRID)); n_lb = len(lb)
        json.dump({"bin": BIN, "t0": m["t0"], "rows": dens.tolist(), "rows_in": dens_in.tolist(),
                   "cols": ["stream_W", "stream_A", "stream_E", "label_W", "label_A", "label_E"]}, open(d / "density.json", "w"))
        log(f"[{s}] 밀도: 스트리밍 경보 틱 {len(st):,} (범위 안 {int(dens_in[:, :3].sum()):,}) · 라벨 경보 프레임 {n_lb:,} (범위 안 {int(dens_in[:, 3:].sum()):,})  {time.time() - t0:.0f}s")
        if not self.labeled[s]:   # 라벨 없는 세션 — 사례·성적(사후 검토) 생략, 운용 화면 전용. 라벨을 만들면(vts.label) 이 세션 캐시 삭제 후 재기동으로 켜짐
            out = {"labeled": False, "cats": [{"key": k, "group": g_, "label": l, "desc": ds, "n": 0, "n_in": 0} for k, g_, l, ds in CATS],
                   "sids": [], "items": [], "item_row": ["cat", "pair", "t0", "t1", "level", "value", "tstar", "in_zone"],
                   "summary": None, "summary_in": None}
            with gzip.open(d / "cases.json.gz", "wt", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
            self.state[s] = "ready"
            log(f"[{s}] 라벨 없음 — 사례·성적 생략 (운용 화면 전용)  {time.time() - t0:.0f}s")
            return
        items = []; keys = {}; item_pairs = []   # item_pairs: 항목별 (ship_a, ship_b, t0, t1) — 관제구역 판정용
        def kidx(a, b):
            k = f"{a}|{b}"
            if k not in keys: keys[k] = len(keys)
            return keys[k]
        def add(cat, a, b, t0_, t1_, level, value, tstar=None):
            items.append([CAT_IDX[cat], kidx(a, b), int(t0_), int(t1_), level, value, tstar]); item_pairs.append((a, b, int(t0_), int(t1_)))
            return len(items) - 1
        self.build_runs(s, c)
        # ---- 사건: 라벨 유효 사건마다 화면 등급(육지 억제 뒤) 첫 경보 — 창은 라벨 예고 창 시작(w0)~T*, 직전 사건 T* 이후 틱만 ----
        ev = c.execute(f"""
            WITH e0 AS (SELECT ship_a, ship_b, any_value(sid) sid, event_id, min(epoch(t))::BIGINT e0, max(epoch(t))::BIGINT e1,
                               any_value(t_star)::BIGINT ts, min(rng_nm) rmin
                        FROM {self.labels(s)} WHERE event_id >= 0 AND y_tau >= 0 GROUP BY ship_a, ship_b, event_id),
                 -- 사건의 첫 라벨 경보 프레임(예고 창 시작): τ' 이 이 T* 를 가리키는 첫 프레임
                 w0 AS (SELECT l.ship_a, l.ship_b, e0.event_id, min(epoch(l.t))::BIGINT w0
                        FROM {self.labels(s)} l JOIN e0 ON e0.ship_a = l.ship_a AND e0.ship_b = l.ship_b
                        WHERE l.y_tau > 0 AND l.tau_min > 0 AND epoch(l.t) + round(l.tau_min * 60) = e0.ts GROUP BY 1, 2, 3),
                 e AS (SELECT e0.*, coalesce(w0.w0, e0.ts - {int(WARN_MAX * 60)}) w0,
                              greatest(coalesce(w0.w0, e0.ts - {int(WARN_MAX * 60)}), coalesce(lag(e0.ts) OVER (PARTITION BY e0.ship_a, e0.ship_b ORDER BY e0.ts), 0) + 1) lo
                       FROM e0 LEFT JOIN w0 USING (ship_a, ship_b, event_id)),
                 w AS (SELECT e.ship_a, e.ship_b, e.event_id,
                              min(CASE WHEN p.land = 0 AND greatest(p.g0, p.g1) >= 1 THEN p.ep END) fw,
                              min(CASE WHEN p.land = 0 AND greatest(p.g0, p.g1) >= 2 THEN p.ep END) fa,
                              count(p.ep) n_rows, sum(CASE WHEN p.g0 >= 0 THEN 1 ELSE 0 END) n_judged,
                              sum(CASE WHEN p.fill IS NULL THEN 1 ELSE 0 END) n_nospec
                       FROM e JOIN {self.stream(s)} p ON p.ship_a = e.ship_a AND p.ship_b = e.ship_b AND p.ep >= e.lo AND p.ep < e.ts
                       GROUP BY 1, 2, 3)
            SELECT e.*, w.fw, w.fa, coalesce(w.n_rows, 0) n_rows, coalesce(w.n_judged, 0) n_judged, coalesce(w.n_nospec, 0) n_nospec
            FROM e LEFT JOIN w USING (ship_a, ship_b, event_id) ORDER BY e.ts""").df()
        ev_item = []; ev_unj = []   # 사건별 'event' 항목 색인(관제범위 판정 공유) · 미판정 사유
        for r in ev.itertuples():
            ts = int(r.ts); t0_ = int(round(int(r.w0) / TICK)) * TICK   # 예고 창의 첫 라벨 프레임(틱 격자)으로 이동
            lead = None if pd.isna(r.fw) else round((ts - int(r.fw)) / 60, 1)
            judged_any = int(r.n_judged) > 0
            ev_item.append(add("event", r.ship_a, r.ship_b, t0_, r.e1, 3, lead, ts)); unj = None
            if lead is None:
                if judged_any: add("event_miss", r.ship_a, r.ship_b, t0_, r.e1, 3, lead, ts)
                else:
                    add("event_unjudged", r.ship_a, r.ship_b, t0_, r.e1, 3, lead, ts)
                    unj = "out_of_range" if int(r.n_rows) == 0 else ("no_spec" if int(r.n_nospec) == int(r.n_rows) else "short_hist")
            elif lead < LATE_MIN: add("event_late", r.ship_a, r.ship_b, t0_, r.e1, 3, lead, ts)
            if pd.isna(r.fa) and lead is not None: add("event_noA", r.ship_a, r.ship_b, t0_, r.e1, 3, lead, ts)
            ev_unj.append(unj)
        ev["unj"] = ev_unj
        log(f"[{s}] 사건 {len(ev):,}  경보 없음 {int(ev.fw.isna().sum()):,}  {time.time() - t0:.0f}s")
        # ---- 오경보 구간 · 마스크 구간 경보 · 라벨 없는 쌍 경보 ----
        al = c.execute(f"""
            WITH p AS (SELECT ep, ship_a, ship_b, greatest(g0, g1) g, greatest(r0, r1) r, rng_nm, land FROM {self.stream(s)} WHERE greatest(g0, g1) >= 1),
                 l AS (SELECT ship_a, ship_b, epoch(t)::BIGINT ep, y_tau, mask_reason FROM {self.labels(s)})
            SELECT p.ep, p.ship_a, p.ship_b, p.g, p.r, p.rng_nm, p.land, l.y_tau, l.mask_reason
            FROM p LEFT JOIN l ON l.ship_a = p.ship_a AND l.ship_b = p.ship_b AND l.ep = (p.ep // {GRID}) * {GRID}
            ORDER BY p.ship_a, p.ship_b, p.ep""").df()
        al["key"] = al.ship_a + "|" + al.ship_b
        y = al.y_tau.fillna(-9).astype(int).to_numpy(); g = al.g.to_numpy().astype(int); ep = al.ep.to_numpy(); key = al.key.to_numpy()
        def episodes(mask, cat, min_sec, val):
            idx = np.flatnonzero(mask)
            if not len(idx): return
            # 구간 경계는 걸러낸 부분집합 안에서 쌍이 바뀌거나 공백이 EP_GAP 을 넘을 때 (전체 배열의 '쌍 첫 행' 표식을 쓰면 경계를 놓침)
            brk = np.r_[True, (key[idx[1:]] != key[idx[:-1]]) | ((ep[idx[1:]] - ep[idx[:-1]]) > EP_GAP)]
            starts = np.flatnonzero(brk); ends = np.r_[starts[1:], len(idx)]
            for a_, e_ in zip(starts, ends):
                rows = idx[a_:e_]; dur = int(ep[rows[-1]] - ep[rows[0]]) + TICK
                assert dur > 0, f"{cat}: 구간 길이 {dur} — 쌍 경계 오류"
                if dur < min_sec: continue
                ka, kb = key[rows[0]].split("|")
                add(cat, ka, kb, ep[rows[0]], ep[rows[-1]], int(g[rows].max()), val(rows))
        land = al.land.to_numpy().astype(int); shown = land == 0        # 화면 등급 = 육지 교차 억제 뒤
        dur = lambda r_: int(ep[r_[-1]] - ep[r_[0]]) + TICK   # noqa: E731
        episodes(shown & (y == 0) & (g >= 2), "fa_alarm", FA_MIN_SEC[2], dur)
        episodes(shown & (y == 0) & (g == 1), "fa_warn", FA_MIN_SEC[1], dur)
        episodes((land == 1) & (g >= 2), "land_sup", FA_MIN_SEC[2], dur)
        reason = al.mask_reason.fillna("").to_numpy()
        episodes(shown & (y == -1) & (g >= 2) & (reason != "land"), "masked_alert", TICK, lambda r_: str(reason[r_[0]]))
        episodes(shown & (y == -9) & (g >= 2), "nolabel_alert", FA_MIN_SEC[2], dur)
        # ---- 항목별 관제구역 안/밖 — 항목 창(t0~t1) 안 어느 틱에서든 한 척이라도 섹터 안이면 '안' ----
        inz = self.zone_window(s, c, pd.DataFrame(item_pairs, columns=["ship_a", "ship_b", "t0", "t1"]))
        for it, z in zip(items, inz): it.append(int(z))
        ev["inz"] = inz[np.array(ev_item, int)] if len(ev) else np.zeros(0, bool)
        n_cat = {k: int(sum(1 for it in items if it[0] == CAT_IDX[k])) for k, _, _, _ in CATS}
        n_in = {k: int(sum(1 for it in items if it[0] == CAT_IDX[k] and it[7])) for k, _, _, _ in CATS}
        order = sorted(range(len(items)), key=lambda i: (items[i][2], items[i][0])); items = [items[i] for i in order]
        sids = [None] * len(keys)
        for k_, i in keys.items(): sids[i] = k_
        # ---- 세션 성적 요약 (스트리밍 판정 기준, 화면 등급 = 육지 억제 뒤) — 전체 · 관제범위 안 ----
        hours = (m["t1"] - m["t0"]) / 3600.0
        # 프레임 단위 누락·A잡음: 라벨 경보 프레임(10초)마다 같은 창의 스트리밍 최대 화면 등급. 사건 소속(event_id)으로 관제범위 안 여부를 붙임
        fr = c.execute(f"""
            WITH l AS (SELECT ship_a, ship_b, event_id, epoch(t)::BIGINT ep, y_tau FROM {self.labels(s)} WHERE y_tau > 0),
                 p AS (SELECT ship_a, ship_b, (ep // {GRID}) * {GRID} lep, max(CASE WHEN land = 1 THEN 0 ELSE greatest(g0, g1) END) g, max(g0) g0 FROM {self.stream(s)} GROUP BY 1, 2, 3)
            SELECT l.ship_a, l.ship_b, l.event_id, l.y_tau y, coalesce(p.g, -1) g, coalesce(p.g0, -1) g0 FROM l LEFT JOIN p ON p.ship_a = l.ship_a AND p.ship_b = l.ship_b AND p.lep = l.ep""").df()
        inz_map = {(a_, b_, int(e_)): bool(z_) for a_, b_, e_, z_ in zip(ev.ship_a, ev.ship_b, ev.event_id, ev.inz)}
        fr["inz"] = [inz_map.get((a_, b_, int(e_)), False) for a_, b_, e_ in zip(fr.ship_a, fr.ship_b, fr.event_id)]
        # 이름 주의: alarmA_rate = 판정 사건 중 예고 창에 Alarm 이상이 뜬 비율 (evaluate.alarm_rate 의 '시간당 건수'와 다름).
        # 누락·A잡음은 라벨 10초 프레임마다 양 방향·창 안 최대 화면 등급 기준 — 배치 표본별(방향별·단일 시각) 정의보다 관대해 직접 비교 불가.
        def summ(e, f, nc):
            judged = e[e.n_judged > 0]; jf = f[f.g0 >= 0]
            lead = ((judged.ts - judged.fw) / 60.0).where(judged.fw.notna())
            lead_a = ((judged.ts - judged.fa) / 60.0).where(judged.fa.notna())
            ub = {k: int((e.unj == k).sum()) for k in ("no_spec", "short_hist", "out_of_range")}
            return {"hours": round(hours, 1), "events": int(len(e)), "events_judged": int(len(judged)),
                    "events_unjudged": int(len(e) - len(judged)), "unjudged_by": ub,
                    "prealert_rate": (None if not len(judged) else round(float(lead.notna().mean()), 4)),
                    "lead_med": (None if lead.notna().sum() == 0 else round(float(lead.median()), 1)),
                    "lead_ge5": (None if lead.notna().sum() == 0 else round(float((lead >= 5).mean()), 3)),
                    "lead_ge10": (None if lead.notna().sum() == 0 else round(float((lead >= 10).mean()), 3)),
                    "leadA_med": (None if lead_a.notna().sum() == 0 else round(float(lead_a.median()), 1)),
                    "alarmA_rate": (None if not len(judged) else round(float(lead_a.notna().mean()), 4)),
                    "label_alert_frames": int(len(f)), "label_alert_judged": int(len(jf)), "label_alert_unjudged": int(len(f) - len(jf)),
                    "miss_rate": (None if not len(jf) else round(float((jf.g == 0).mean()), 4)),
                    "seen_rate": (None if not int((jf.y >= 2).sum()) else round(float((jf[jf.y >= 2].g >= 1).mean()), 4)),
                    "fa_alarm_h": round(nc["fa_alarm"] / hours, 2), "fa_warn_h": round(nc["fa_warn"] / hours, 2),
                    "events_miss": nc["event_miss"], "events_late": nc["event_late"], "events_noA": nc["event_noA"],
                    "land_sup": nc["land_sup"], "masked_alert": nc["masked_alert"], "nolabel_alert": nc["nolabel_alert"]}
        summary = summ(ev, fr, n_cat); summary_in = summ(ev[ev.inz.astype(bool)], fr[fr.inz.astype(bool)], n_in)
        summary["fa_alarm_h_in"] = summary_in["fa_alarm_h"]; summary["fa_warn_h_in"] = summary_in["fa_warn_h"]   # (이전 화면 호환)
        out = {"labeled": True, "cats": [{"key": k, "group": g_, "label": l, "desc": ds, "n": n_cat[k], "n_in": n_in[k]} for k, g_, l, ds in CATS],
               "sids": sids, "items": items, "item_row": ["cat", "pair", "t0", "t1", "level", "value", "tstar", "in_zone"],
               "summary": summary, "summary_in": summary_in}
        with gzip.open(d / "cases.json.gz", "wt", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
        self.state[s] = "ready"
        log(f"[{s}] 사례 {len(items):,} 건 (" + ", ".join(f"{c_['key']} {c_['n']:,}" for c_ in out["cats"]) + f")  {time.time() - t0:.0f}s")


class Handler(BaseHTTPRequestHandler):
    data: Data = None   # type: ignore

    def log_message(self, fmt, *args):
        if self.server.verbose:   # type: ignore[attr-defined]
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def send_json(self, obj, status=200):
        self._send(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode(), "application/json; charset=utf-8", status)

    def _send(self, raw, ctype, status=200, pre_gz=False):
        gz = pre_gz or ("gzip" in self.headers.get("Accept-Encoding", "") and len(raw) > 2048)
        if gz and not pre_gz: raw = gzip.compress(raw, 5)
        self.send_response(status); self.send_header("Content-Type", ctype)
        if gz: self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(raw))); self.send_header("Cache-Control", "no-store"); self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        u = urlparse(self.path); qs = {k: v[0] for k, v in parse_qs(u.query).items()}; D = self.data
        try:
            if u.path in ("/", "/index.html"):
                self._send((HERE / "console.html").read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/sessions":
                self.send_json({"tick": TICK, "chunk": CHUNK, "sessions": [dict(D.meta[s], state=D.state[s], labeled=D.labeled[s]) for s in D.sessions]})
            elif u.path == "/api/static":
                self.send_json({"zones": D.zones, "khoa": D.khoa, "kcg": D.kcg, "th": D.th, "mask_reasons": MASK_REASONS, "mask_labels": MASK_LABELS,
                                "label": {"close_d": (LSPEC["event"]["close_d_nm"] if LSPEC else 0.3), "close_x": (LSPEC["event"]["close_x_nm"] if LSPEC else 0.5), "warn_max": WARN_MAX},
                                "cats": [{"key": k, "group": g, "label": l, "desc": ds} for k, g, l, ds in CATS],
                                "stale_sec": 60, "ecm": ECM, "model": {"name": "tcn_B_actual", "feat": "B"},
                                "pair_row": ["a", "b", "g", "g0", "g1", "r", "y", "tau", "dcpa", "tcpa", "rng", "land", "scope", "fill", "pair", "reason", "since", "ecm_ab", "ecm_ba"],
                                "ship_row": ["idx", "lat", "lon", "cog", "sog", "age", "smax180"],
                                "defs": {"lead": "화면 등급(육지 억제 뒤) 첫 W 이상 경보가 T* 보다 앞선 분 — 라벨 예고 창 안·직전 사건 T* 이후 틱만. 배치 [9b]와 표본 창이 달라 직접 비교 불가",
                                         "miss": "라벨 10초 프레임마다 양 방향·창 안 최대 화면 등급이 평시면 누락 (판정한 프레임만) — 배치 표본별 정의보다 관대",
                                         "fa": "쌍 단위 연속 구간(60초 공백까지), Alarm ≥30초·Warning ≥60초, 라벨 평시 틱만 — 배치 [8] 오경보/h 와 직접 비교 불가",
                                         "since": "연속 경보 구간 시작(쌍 단위, 육지 억제 뒤 화면 등급, 60초 공백까지 한 구간)",
                                         "zone": "관제범위 = 두 척 중 한 척이라도 4개 관제 섹터 안. 성적은 범위 안 사건·구간만 (부산 밖은 세지 않음)"}})
            elif u.path == "/api/chunk":
                s = qs["s"]
                if s not in D.meta: return self.send_json({"error": "unknown session"}, 404)
                self.send_json(D.chunk(s, int(qs["t0"])))
            elif u.path == "/api/pair":
                self.send_json(D.pair(qs["s"], qs["a"], qs["b"]))
            elif u.path == "/api/density":
                p = CACHE / qs["s"] / "density.json"
                if not p.exists(): return self.send_json({"state": D.state.get(qs["s"], "unknown")}, 202)
                self._send(p.read_bytes(), "application/json; charset=utf-8")
            elif u.path == "/api/cases":
                p = CACHE / qs["s"] / "cases.json.gz"
                if not p.exists(): return self.send_json({"state": D.state.get(qs["s"], "unknown")}, 202)
                self._send(p.read_bytes(), "application/json; charset=utf-8", pre_gz=True)
            elif u.path == "/api/scenarios":
                out = D.scenarios(qs["s"])
                if out is None: return self.send_json({"state": D.state.get(qs["s"], "unknown")}, 202)
                self.send_json(out)
            else:
                self.send_json({"error": "not found"}, 404)
        except Exception as e:   # noqa: BLE001
            import traceback; traceback.print_exc()
            self.send_json({"error": str(e)}, 500)


def main():
    global STREAM, CACHE, SCN_DIR   # 아래 옵션으로 바꿀 수 있는 경로 (기본값은 위 상수 그대로)
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--sessions", nargs="*", default=None); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--prepare", action="store_true"); ap.add_argument("--no-prepare", action="store_true"); ap.add_argument("-v", action="store_true")
    ap.add_argument("--specs", default=None, help="제원표 (기본 data/static/ship_specs.parquet). 다른 원천 세션이면 그 선박들의 제원표")
    ap.add_argument("--labels-dir", default=None, help="라벨 루트 (기본 data/labels_actual) — <루트>/<세션>/*.parquet")
    ap.add_argument("--stream-dir", default=str(STREAM), help="판정 표 폴더 (기본 reports/stream) — stream_<세션>_3s_full.parquet + ships_…")
    ap.add_argument("--cache-dir", default=str(CACHE), help="세션별 캐시 폴더 (기본 reports/stream_console/cache)")
    ap.add_argument("--scenarios-dir", default=str(SCN_DIR), help="시나리오 JSON 폴더 (기본 reports/stream_console/scenarios)")
    a = ap.parse_args()
    STREAM, CACHE, SCN_DIR = Path(a.stream_dir), Path(a.cache_dir), Path(a.scenarios_dir)
    D = Data(a.sessions, a.threads, a.v, a.specs, a.labels_dir)
    print("세션: " + ", ".join(f"{s} {D.meta[s]['hours']}h 쌍 {D.meta[s]['n_pairs']:,} {D.state[s]}{'' if D.labeled[s] else ' 라벨없음(운용만)'}" for s in D.sessions) + f"   임계 {D.th}")
    if a.prepare:
        for s in D.sessions: D.prepare(s)
        return 0
    if not a.no_prepare:
        def bg():
            for s in D.sessions:
                try: D.prepare(s)
                except Exception as e:   # noqa: BLE001
                    D.state[s] = f"error: {e}"; print(f"[{s}] 캐시 실패: {e}", file=sys.stderr)
        threading.Thread(target=bg, daemon=True).start()
    Handler.data = D
    srv = ThreadingHTTPServer((a.host, a.port), Handler); srv.verbose = a.v; srv.daemon_threads = True   # type: ignore[attr-defined]
    print(f"평가 콘솔 서버  http://{a.host}:{a.port}/   (Ctrl+C 로 종료)")
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
