"""라벨 검토 서버 — 실제 근접 사건 라벨(label.py --event actual, data/labels_actual)을 지도 위에서 통째로 훑기 위한 로컬 서버.

parquet(grid · labels_actual)을 DuckDB 로 요청 때마다 읽습니다. 화면(review.html)은 20분 조각을 받아 10초 틱으로 재생하고,
세션 전체의 라벨 밀도와 검토 사례 목록은 세션당 한 번 계산해 cache/ 에 둡니다(기동 시 백그라운드로 만들고, 없는 동안에도 재생은 됩니다).

    GET /                      화면
    GET /api/sessions          세션 목록 · 범위 · 준비 상태
    GET /api/static            관제구역 · 공식 해안선/통항분리/선석(국립해양조사원) · 정박지/도선구역(해경) · 라벨 정의 · 범주 정의
    GET /api/chunk?s=&t0=      20분 조각: 10초 틱마다 선박 위치(+투묘 추정) + 쌍(등급 · τ' · 사건 구간 · CPA 상태 · 플래그 · 마스크 사유)
    GET /api/density?s=        5분 구간별 W/A/E 프레임 수 (전체 / 관제범위 안)
    GET /api/cases?s=          검토 사례 에피소드 목록 (범주별)
    GET /api/sid?s=&sid=       조우쌍 하나의 전체 시계열 (라벨 타임라인)

검토 범주: A 자료 결함(사후로 봐도 조우가 아닌 것) · B 정의 판단(진짜 조우인데 어느 시점부터 어떤 등급인가) ·
R 사건/제외(label.py 가 사건으로 쓴 것과 규칙으로 마스크한 것). 라벨은 사후 정보를 쓰므로 B 는 오류가 아니라
"이만큼 이른 예고를 원하는가"의 문제입니다. CPA 상태는 프레임 열로 판정합니다 — 상대속도 <1m/s 무운동, 거리 증가 중 멀어짐, 그 밖 접근.

사용:  .venv/bin/python reports/label_review/server.py                 # http://127.0.0.1:8765
       .venv/bin/python reports/label_review/server.py --prepare       # 캐시만 만들고 종료
       .venv/bin/python reports/label_review/server.py --host 0.0.0.0  # 다른 PC 에서 접속 (LAN 노출 주의)
"""

from __future__ import annotations

import argparse
import glob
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
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / "cache"
LABELS = ROOT / "data/labels_actual"
sys.path.insert(0, str(ROOT / "src"))
from vts.geo import CENTER_LAT, CENTER_LON, MX, MY, Coast  # noqa: E402   공식 해안선(다리 제외) — label.py 와 같은 판정기
from vts.shp import read_shp, to_latlon  # noqa: E402


def load_label_spec() -> dict:
    p = LABELS / "spec.json"
    if not p.exists():
        sys.exit(f"[error] {p} 없음 — label.py --event actual 을 먼저 실행하세요")
    s = json.load(open(p))
    if s.get("label_mode") != "actual":
        sys.exit(f"[error] {p}: label_mode={s.get('label_mode')!r} — 실제 근접 사건 라벨만 다룹니다")
    return s


LSPEC = load_label_spec()
CLOSE_D = float(LSPEC["event"]["close_d_nm"])     # nm. 실제 근접 기준
CLOSE_X = float(LSPEC["event"]["close_x_nm"])     # nm. 근접 구간 경계
WARN_MAX = float(LSPEC["grades"]["warn_max_min"])
MASK_REASONS = list(LSPEC["mask_reasons"])         # "" scope dup comp land start along
MASK_LABELS = {"scope": "범위 밖(관제대상 없음)", "dup": "R1 중복 트랙", "comp": "R2 동행", "land": "R3 육지 교차",
               "start": "R4 이미 붙어서 시작", "along": "R5c 접현"}
RULES = ("dup", "comp", "land", "start", "along")

TICK = 10            # 초. 격자 간격
CHUNK = 1200         # 초. 화면에 주는 조각 길이
BIN = 300            # 초. 밀도 구간
EP_GAP = 60          # 초. 경보 에피소드 끊는 공백
RUN_GAP = int(LSPEC["event"]["run_gap_sec"])   # 초. 근접 구간 끊는 공백 (label.py 와 동일)
MIN_FLAG_SEC = 20    # 검토 범주 에피소드 최소 길이(전체 경보 에피소드는 제한 없음)
NEED_FUTURE = int(WARN_MAX * 60)   # 초. 평시 프레임이 표본이 되려면 남아 있어야 하는 세션 길이(dataset 과 동일)
START_SEC = 120      # 초. '세션 시작과 동시에 경보' — 경보 시작이 조우세션 시작 뒤 이 안이면
REL_MIN = 1.0        # m/s. pairing 의 상대속도 하한 — 이보다 느리면 상대운동 없음
ANCH_SOG = 0.5       # kt. 정지 판정
ANCH_COAST_M = 150   # m. 해안선에서 이보다 멀리 정지해 있으면 투묘 추정
BOX = (34.60, 35.30, 128.70, 129.45)   # 공식 층을 자를 부산 근해 박스 (lat0, lat1, lon0, lon1)
SESSIONS = ["session_2", "session_6", "session_9", "session_12"]
ECM = ["NA", "SF", "OT", "CR", "HO", "AM"]
CPA = {"A": 0, "B": 1, "C": 2}    # 접근 / 멀어짐 / 상대운동 없음
CPA_SQL = f"CASE WHEN rel_speed < {REL_MIN} THEN 'C' WHEN range_rate > 0 THEN 'B' ELSE 'A' END"
TUG_TYPES = ("예선", "도선", "통선", "급수")

# 프레임 단위 플래그 — 라벨(y>0) 행에만 매깁니다. inev = 사건 구간(≤ CLOSE_X) 안. group: A 결함 / B 정의
FLAGS = [
    (1,   "recede_pre",    "B", "멀어지는 중 예고",        "cpa_state = 'B' AND NOT inev"),
    (2,   "recede_hold",   "B", "멀어지는 중 사건 구간",   "cpa_state = 'B' AND inev"),
    (4,   "nomotion_pre",  "B", "상대운동 없음 예고",      "cpa_state = 'C' AND NOT inev"),
    (8,   "nomotion_hold", "A", "상대운동 없음 사건 구간", "cpa_state = 'C' AND inev"),
    (16,  "far",           "B", "DCPA>1nm 예고",           "NOT inev AND dcpa_nm > 1.0"),
    (32,  "cvmiss",        "B", "등속 외삽은 평시",        "cv_ytau = 0"),
    (64,  "dup",           "A", "거리≈0 (중복 트랙 의심)", "rng_nm < 0.03"),
    (128, "land",          "A", "육지 가로지름",           None),   # Coast 로 파이썬에서 (라벨 프레임에 남아 있으면 라벨 결함)
]
FLAG_SQL = " + ".join(f"CASE WHEN {cond} THEN {bit} ELSE 0 END" for bit, _, _, _, cond in FLAGS if cond)
CATS = [("all", "", "경보 에피소드 전체", "라벨 y>0 이 이어지는 구간 하나하나"),
        ("start", "B", "세션 시작 동시 경보", f"경보가 조우세션 시작 {START_SEC}초 안에 시작 — 예고할 과거가 짧음"),
        ("multi", "B", "한 조우에 사건 2회 이상", "같은 조우세션 안에서 유효 사건이 두 번 이상")] + \
       [(k, grp, lab, f"프레임 플래그 '{lab}' 가 {MIN_FLAG_SEC}초 이상 이어지는 구간") for _, k, grp, lab, _ in FLAGS] + \
       [("event", "R", "사건 (라벨에 쓰임)", f"거리 ≤{CLOSE_D}nm 실제 근접 · 관제대상 포함 · 제외 규칙 통과 — 사건 구간(≤{CLOSE_X}nm) 프레임"),
        ("event_x", "R", "제외 사건", "관제대상 포함 실제 근접인데 R1~R5c 규칙으로 마스크된 사건"),
        ("r1_dup", "R", "R1 중복 트랙", "최근접 <0.03nm 이고 같은 침로·상대속도 <2kt 가 구간의 80% 이상"),
        ("r2_comp", "R", "R2 동행", "근접 구간의 80% 이상 상대속도 <2kt (호위·편대)"),
        ("r3_land", "R", "R3 육지 교차", "두 척 연결선이 공식 해안선(방파제·부두 포함, 다리 제외)과 교차 — 사건 구간 또는 예고 프레임"),
        ("r4_start", "R", "R4 이미 붙어서 시작", f"조우세션 첫 프레임이 {CLOSE_X}nm 안이고 근접이 60초 안에 시작 — 예고할 과거 없음"),
        ("r5_tug", "R", "R5 예선·도선·통선·급수선 포함 사건", "예선류가 한 척이라도 낀 유효 사건 (라벨에 쓰임)"),
        ("r5c_along", "R", "R5c 접현", "93m 안에서 상대속도 <2kt 가 1분 이상 (붙어서 작업)"),
        ("noscope", "R", "범위 밖 근접 (관제대상 없음)", f"거리 ≤{CLOSE_D}nm 인데 두 척 다 관제대상이 아님 — 대부분 어선끼리")]
CAT_IDX = {k: i for i, (k, _, _, _) in enumerate(CATS)}
RMIN_CATS = ["event", "event_x", "r1_dup", "r2_comp", "r3_land", "r4_start", "r5_tug", "r5c_along", "noscope"]


def q(name: str) -> str:
    return name.replace("'", "''")


def pip(lat, lon, pts):
    """점들이 폴리곤 안인가 — 레이 캐스팅, 벡터화. pts = [[lat, lon], ...]"""
    inside = np.zeros(len(lat), bool)
    P = np.asarray(pts, float)
    for i in range(len(P)):
        yi, xi = P[i]; yj, xj = P[i - 1]
        cond = (yi > lat) != (yj > lat)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (xj - xi) * (lat - yi) / (yj - yi) + xi
        inside ^= cond & (lon < xint)
    return inside


def _inbox(pts):
    return any(BOX[0] <= la <= BOX[1] and BOX[2] <= lo <= BOX[3] for la, lo in pts)


def _thin(pts, min_m=3.0):
    """연속 점 사이가 min_m 미만이면 건너뜀 (화면·전송용 간략화)."""
    out = [pts[0]]
    for p in pts[1:]:
        q0 = out[-1]
        if abs(p[0] - q0[0]) * MY + abs(p[1] - q0[1]) * MX >= min_m:
            out.append(p)
    if out[-1] != pts[-1]:
        out.append(pts[-1])
    return out


def load_khoa():
    """국립해양조사원 개방 층(부산 근해 부분)을 cache/khoa_busan.json 에 만들어 둡니다 (최초 1회, 파싱 ~10초)."""
    p = CACHE / "khoa_busan.json"
    if p.exists():
        return json.load(open(p))
    def find(name):
        m = glob.glob(str(ROOT / f"data/static/해양수산부*/**/{name}"), recursive=True)
        return m[0] if m else None
    out = {"coast": [], "tss": [], "berths": [], "source": "국립해양조사원 공공데이터 (data.go.kr) — 해안선 2026, 통항분리구역/선석 2025-08"}
    f = find("2026 해안선.shp")
    if f:
        for r in to_latlon(read_shp(f)):
            if r["geom"]:
                for part in r["geom"]["parts"]:
                    if len(part) >= 2 and _inbox(part):
                        out["coast"].append([[round(a, 5), round(b, 5)] for a, b in _thin(part)])
    f = find("VI_TSEZNE_A.shp")
    if f:
        for r in to_latlon(read_shp(f)):
            if r["geom"]:
                for part in r["geom"]["parts"]:
                    if _inbox(part):
                        out["tss"].append({"cattss": r.get("cattss"), "points": [[round(a, 5), round(b, 5)] for a, b in part]})
    f = find("VI_BERTHS_P.shp")
    if f:
        for r in to_latlon(read_shp(f)):
            if r["geom"] and _inbox(r["geom"]["parts"][0]):
                la, lo = r["geom"]["parts"][0][0]
                out["berths"].append([round(la, 5), round(lo, 5), r.get("objnam") or ""])
    CACHE.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p, "w"), ensure_ascii=False)
    return out


def runs(sid_idx: np.ndarray, ep: np.ndarray, gap: int, extra_break=None) -> np.ndarray:
    """sid 가 바뀌거나 시각 공백이 gap 초를 넘으면 새 구간. 정렬된 입력 전제. 구간 번호(0..) 반환."""
    brk = np.r_[True, (sid_idx[1:] != sid_idx[:-1]) | ((ep[1:] - ep[:-1]) > gap)]
    if extra_break is not None:
        brk |= extra_break
    return np.cumsum(brk) - 1


class Data:
    """parquet 경로 · 정적 자료 · 세션 메타. DuckDB 연결은 스레드마다 cursor() 로 복제해 씁니다."""

    def __init__(self, sessions, threads, verbose=False):
        self.verbose = verbose
        self.sessions = [s for s in sessions if (LABELS / s).exists()]
        missing = [s for s in sessions if s not in self.sessions]
        if missing:
            print(f"[warn] 라벨 없음(건너뜀): {', '.join(missing)}", file=sys.stderr)
        self.con = duckdb.connect()
        self.con.execute("SET memory_limit='24GB'")
        self.con.execute(f"SET threads={threads}")
        zones = json.load(open(ROOT / "data/static/busan_vts_zones.json"))["zones"]
        self.zones = [{"key": k, "label": v["label"], "points": v["points"]} for k, v in zones.items()]
        ov = ROOT / "data/static/busan_osm_overlay.json"
        self.overlay = json.load(open(ov)) if ov.exists() else None   # 표시용 구조물 층 (판정에는 쓰지 않음)
        self.coast = Coast()     # 육지 가로지름 판정 — 공식 해안선(방파제·부두 포함, 다리 제외), label.py 와 동일
        self.khoa = load_khoa()
        kp = np.array([p for ln in self.khoa["coast"] for p in ln], float)
        self.coast_tree = cKDTree(np.c_[kp[:, 0] * MY, kp[:, 1] * MX]) if len(kp) else None   # 투묘 추정용 해안 거리
        kc = ROOT / "data/static/busan_kcg_areas.json"
        self.kcg = json.load(open(kc)) if kc.exists() else {"anchorages": [], "pilot_areas": []}
        sp = pd.read_parquet(ROOT / "data/static/ship_specs.parquet", columns=["ship_code", "loa", "ship_type"])
        self.loa = {str(c): (None if pd.isna(v) else round(float(v), 1)) for c, v in zip(sp.ship_code, sp.loa)}
        self.stype = {str(c): (None if pd.isna(v) else str(v)) for c, v in zip(sp.ship_code, sp.ship_type)}
        self.meta = {s: self._meta(s) for s in self.sessions}
        self.state = {s: "ready" if (CACHE / s / "cases.json.gz").exists() else "pending" for s in self.sessions}

    # ---- 경로 ---------------------------------------------------------------
    def grid(self, s):   return f"read_parquet('{ROOT}/data/grid/{s}/*.parquet')"
    def labels(self, s): return f"read_parquet('{LABELS}/{s}/*.parquet')"

    def cur(self):
        return self.con.cursor()

    def _meta(self, s):
        p = CACHE / s / "meta.json"
        if p.exists():
            return json.load(open(p))
        c = self.cur()
        g = c.execute(f"SELECT epoch(min(t))::BIGINT, epoch(max(t))::BIGINT, count(DISTINCT SHIP_CODE) FROM {self.grid(s)}").fetchone()
        l = c.execute(f"""SELECT count(DISTINCT sid), count(DISTINCT CASE WHEN y_tau>0 THEN sid END), sum(CASE WHEN y_tau>0 THEN 1 ELSE 0 END)::BIGINT,
                                 count(DISTINCT CASE WHEN event_id>=0 AND y_tau>=0 THEN sid || '#' || event_id END)
                          FROM {self.labels(s)}""").fetchone()
        m = {"name": s, "t0": int(g[0] // TICK * TICK), "t1": int(g[1] // TICK * TICK), "n_ships": int(g[2]),
             "n_sids": int(l[0]), "n_lab_sids": int(l[1]), "n_lab_frames": int(l[2]), "n_events": int(l[3])}
        m["hours"] = round((m["t1"] - m["t0"]) / 3600, 1)
        p.parent.mkdir(parents=True, exist_ok=True)
        json.dump(m, open(p, "w"))
        return m

    def is_tug(self, code):
        ty = self.stype.get(code) or ""
        return any(k in ty for k in TUG_TYPES)

    def anchored(self, lat, lon, sog):
        """정지(≤0.5kt) 이고 해안선에서 150m 넘게 떨어짐 → 투묘 추정 (항해상태 필드가 없어 위치·속력으로만)."""
        a = np.zeros(len(lat), np.int8)
        m = sog <= ANCH_SOG
        if m.any() and self.coast_tree is not None:
            d, _ = self.coast_tree.query(np.c_[lat[m] * MY, lon[m] * MX])
            a[np.flatnonzero(m)[d > ANCH_COAST_M]] = 1
        return a

    # ---- 조각 ---------------------------------------------------------------
    def chunk(self, s, t0):
        t0 = int(t0) // CHUNK * CHUNK
        t1 = t0 + CHUNK
        c = self.cur()
        # 격자의 t 는 시간대 없는 값 — make_timestamp(µs) 로 같은 종류의 값을 만들어 비교 (to_timestamp 는 TZ 가 붙어 9시간 어긋남)
        win = lambda a: f"{a}.t >= make_timestamp({t0 * 1000000}) AND {a}.t < make_timestamp({t1 * 1000000})"   # noqa: E731
        tq = time.time()
        g = c.execute(f"""
            SELECT SHIP_CODE AS code, epoch(t)::BIGINT AS ep, lat, lon, cog, sog, is_interp::INT AS ip
            FROM {self.grid(s)} g WHERE {win('g')} ORDER BY ep""").df()
        pr = c.execute(f"""
            WITH l AS (
                SELECT epoch(l.t)::BIGINT AS ep, l.ship_a, l.ship_b, l.sid, l.rng_nm, l.dcpa_nm, l.tcpa_min, l.ecm_ab, l.ecm_ba,
                       (l.event_id >= 0) AS inev, l.tau_min, l.y_tau, l.cv_ytau, l.future_sec, l.mask_reason, {CPA_SQL} AS cpa_state
                FROM {self.labels(s)} l WHERE {win('l')})
            SELECT ep, ship_a, ship_b, sid, rng_nm, dcpa_nm, tcpa_min, ecm_ab, ecm_ba, inev::INT AS inev,
                   tau_min, y_tau, cv_ytau, cpa_state, (y_tau = 0 AND future_sec < {NEED_FUTURE})::INT AS fx, mask_reason,
                   CASE WHEN y_tau > 0 THEN {FLAG_SQL} ELSE 0 END AS flags
            FROM l ORDER BY ep""").df()
        tq = time.time() - tq; tb = time.time()
        codes = sorted(set(g.code) | set(pr.ship_a) | set(pr.ship_b))
        ci = {k: i for i, k in enumerate(codes)}
        sids = sorted(set(pr.sid))
        si = {k: i for i, k in enumerate(sids)}
        ticks = np.arange(t0, t1, TICK)
        # 선박 — 틱별 슬라이스
        gep = g.ep.to_numpy()
        gb = np.searchsorted(gep, ticks); ge = np.searchsorted(gep, ticks + TICK)
        gc = g.code.map(ci).to_numpy(); glat = g.lat.astype("float64").round(5).to_numpy(); glon = g.lon.astype("float64").round(5).to_numpy()
        gcog = g.cog.astype("float64").round(1).to_numpy(); gsog = g.sog.astype("float64").round(1).to_numpy(); gip = g.ip.to_numpy()
        ganch = self.anchored(g.lat.to_numpy(), g.lon.to_numpy(), g.sog.to_numpy())
        # 쌍 — 위치 색인해서 육지 가로지름 계산
        pep = pr.ep.to_numpy()
        pb = np.searchsorted(pep, ticks); pe = np.searchsorted(pep, ticks + TICK)
        pa = pr.ship_a.map(ci).to_numpy(); pbb = pr.ship_b.map(ci).to_numpy()
        py = pr.y_tau.to_numpy().astype(int); ptau = pr.tau_min.astype("float64").round(1).to_numpy(); pd_ = pr.dcpa_nm.astype("float64").round(2).to_numpy()
        ptc = pr.tcpa_min.astype("float64").round(1).to_numpy(); prg = pr.rng_nm.astype("float64").round(2).to_numpy()
        pea = pr.ecm_ab.to_numpy(); peb = pr.ecm_ba.to_numpy(); psid = pr.sid.map(si).to_numpy()
        pin = pr.inev.to_numpy(); pcpa = pr.cpa_state.map(CPA).fillna(2).astype(int).to_numpy()
        pfl = pr["flags"].to_numpy().astype(int); pcv = pr.cv_ytau.to_numpy().astype(int); pfx = pr.fx.to_numpy()
        prn = pr.mask_reason.map({k: i for i, k in enumerate(MASK_REASONS)}).fillna(0).astype(int).to_numpy()
        frames = []
        for k, t in enumerate(ticks):
            sl = [[int(gc[i]), float(glat[i]), float(glon[i]), float(gcog[i]), float(gsog[i]), int(gip[i]), int(ganch[i])] for i in range(gb[k], ge[k])]
            pos = {}
            for i in range(gb[k], ge[k]):
                pos[int(gc[i])] = ((glon[i] - CENTER_LON) * MX, (glat[i] - CENTER_LAT) * MY)
            pl = []
            for i in range(pb[k], pe[k]):
                a, b = int(pa[i]), int(pbb[i])
                land = int(self.coast.cross(*pos[a], *pos[b])) if (a in pos and b in pos) else 0
                fl = int(pfl[i]) | (128 * land if py[i] > 0 else 0)
                pl.append([a, b, int(py[i]), None if np.isnan(ptau[i]) else float(ptau[i]), None if np.isnan(pd_[i]) else float(pd_[i]),
                           None if np.isnan(ptc[i]) else float(ptc[i]), None if np.isnan(prg[i]) else float(prg[i]),
                           ECM[int(pea[i])] if 0 <= int(pea[i]) < len(ECM) else "NA", ECM[int(peb[i])] if 0 <= int(peb[i]) < len(ECM) else "NA",
                           int(psid[i]), int(pin[i]), int(pcpa[i]), fl, max(int(pcv[i]), 0), land, int(pfx[i]), int(prn[i])])
            frames.append({"t": int(t), "ships": sl, "pairs": pl})
        if self.verbose:
            print(f"[chunk {s} {t0}] 조회 {tq:.2f}s  조립 {time.time() - tb:.2f}s  선박행 {len(g):,}  쌍행 {len(pr):,}")
        return {"session": s, "t0": t0, "t1": t1, "tick": TICK, "codes": codes,
                "loa": [self.loa.get(c) for c in codes], "type": [self.stype.get(c) for c in codes],
                "sids": sids, "frames": frames}

    # ---- 조우쌍 시계열 -------------------------------------------------------
    def sid_rows(self, s, sid):
        c = self.cur()
        df = c.execute(f"""
            WITH l AS (SELECT *, epoch(t)::BIGINT AS ep, (event_id >= 0) AS inev, {CPA_SQL} AS cpa_state FROM {self.labels(s)} l WHERE l.sid = '{q(sid)}'),
                 j AS (SELECT l.*, ga.sog AS sog_a, gb.sog AS sog_b
                       FROM l LEFT JOIN {self.grid(s)} ga ON ga.SHIP_CODE = l.ship_a AND ga.t = l.t
                              LEFT JOIN {self.grid(s)} gb ON gb.SHIP_CODE = l.ship_b AND gb.t = l.t)
            SELECT ep, y_tau, tau_min, dcpa_nm, tcpa_min, rng_nm, inev::INT AS inev, (inev AND ep > t_star)::INT AS post,
                   cpa_state, cv_ytau, ecm_ab, ecm_ba, ship_a, ship_b, sog_a, sog_b, (y_tau = 0 AND future_sec < {NEED_FUTURE})::INT AS fx,
                   mask_reason, t_star, event_id, CASE WHEN y_tau > 0 THEN {FLAG_SQL} ELSE 0 END AS flags
            FROM j ORDER BY ep""").df()
        if df.empty:
            return {"sid": sid, "rows": []}
        f = lambda v, r=2: None if pd.isna(v) else round(float(v), r)   # noqa: E731
        RI = {k: i for i, k in enumerate(MASK_REASONS)}
        rows = [[int(e), int(y), f(ta, 1), f(d), f(tc, 1), f(rg), int(ie), int(po), CPA.get(cp, 2), max(int(cv), 0),
                 ECM[int(ea)] if 0 <= int(ea) < len(ECM) else "NA", ECM[int(eb)] if 0 <= int(eb) < len(ECM) else "NA", int(fl), f(sa, 1), f(sb, 1), int(fx),
                 RI.get(rn, 0), None if pd.isna(tst) else int(tst), int(ev)]
                for e, y, ta, d, tc, rg, ie, po, cp, cv, ea, eb, fl, sa, sb, fx, rn, tst, ev in zip(
                    df.ep, df.y_tau, df.tau_min, df.dcpa_nm, df.tcpa_min, df.rng_nm, df.inev, df.post, df.cpa_state, df.cv_ytau,
                    df.ecm_ab, df.ecm_ba, df["flags"], df.sog_a, df.sog_b, df.fx, df.mask_reason, df.t_star, df.event_id)]
        return {"sid": sid, "a": str(df.ship_a.iloc[0]), "b": str(df.ship_b.iloc[0]), "rows": rows}

    # ---- 세션 전체 요약(밀도 · 사례) — 캐시 --------------------------------------
    def prepare(self, s, log=print):
        d = CACHE / s
        d.mkdir(parents=True, exist_ok=True)
        if (d / "cases.json.gz").exists() and (d / "density.json").exists():
            self.state[s] = "ready"
            return
        self.state[s] = "building"
        t0 = time.time()
        c = self.cur()
        # 경보 프레임 + 사건 구간 프레임 + 마스크된 근접 프레임(및 육지 프레임 마스크). 두 척 위치는 관제범위·육지 판정용
        rows = c.execute(f"""
            WITH l AS (SELECT *, (event_id >= 0) AS inev, {CPA_SQL} AS cpa_state FROM {self.labels(s)}
                       WHERE y_tau > 0 OR event_id >= 0 OR (mask_reason <> '' AND (rng_nm <= {CLOSE_X} OR mask_reason = 'land'))),
                 g AS (SELECT SHIP_CODE, t, lat, lon FROM {self.grid(s)})
            SELECT epoch(l.t)::BIGINT AS ep, l.sid, l.ship_a, l.ship_b, l.y_tau AS y, l.inev::INT AS inev, l.event_id, l.dcpa_nm, l.rng_nm, l.hist_sec,
                   l.mask_reason, ga.lat AS la_a, ga.lon AS lo_a, gb.lat AS la_b, gb.lon AS lo_b,
                   CASE WHEN l.y_tau > 0 THEN {FLAG_SQL} ELSE 0 END AS flags
            FROM l JOIN g ga ON ga.SHIP_CODE = l.ship_a AND ga.t = l.t
                   JOIN g gb ON gb.SHIP_CODE = l.ship_b AND gb.t = l.t
            ORDER BY l.sid, ep""").df()
        log(f"[{s}] 프레임 {len(rows):,} 읽음 {time.time() - t0:.0f}s")
        m = self.meta[s]
        inz_all = np.zeros(len(rows), bool)     # 관제범위 — 두 척 중 한 척이라도 섹터 안
        for z in self.zones:
            inz_all |= pip(rows.la_a.to_numpy(), rows.lo_a.to_numpy(), z["points"]) | pip(rows.la_b.to_numpy(), rows.lo_b.to_numpy(), z["points"])
        sid_codes = {k: i for i, k in enumerate(sorted(set(rows.sid)))}
        sids_all = sorted(sid_codes, key=sid_codes.get)
        sidi_all = rows.sid.map(sid_codes).to_numpy()
        ep_all = rows.ep.to_numpy(); y_all = rows.y.to_numpy().astype(int); rng_all = rows.rng_nm.to_numpy()
        items = []   # [cat, sid_idx, t0, t1, scope, ymax(-1 = 마스크), v]

        # ---- 경보 프레임(y>0): 밀도 · 전체 에피소드 · 시작 동시 · 플래그 ----
        li = np.flatnonzero(y_all > 0)
        ep = ep_all[li]; y = y_all[li]; sidi = sidi_all[li]; inz = inz_all[li]
        nb = (m["t1"] - m["t0"]) // BIN + 1
        b = np.clip((ep - m["t0"]) // BIN, 0, nb - 1)
        dens = np.zeros((nb, 6), np.int64)
        for gi in (1, 2, 3):
            dens[:, gi - 1] = np.bincount(b[y == gi], minlength=nb)
            dens[:, gi + 2] = np.bincount(b[(y == gi) & inz], minlength=nb)
        json.dump({"bin": BIN, "t0": m["t0"], "rows": dens.tolist()}, open(d / "density.json", "w"))
        newsid = np.r_[True, sidi[1:] != sidi[:-1]]
        fl = rows["flags"].to_numpy().astype(int)[li]
        hist = rows.hist_sec.to_numpy()[li]

        def episodes(mask, cat, min_sec=0, val=None):
            idx = np.flatnonzero(mask)
            if not len(idx):
                return []
            brk = np.r_[True, newsid[idx[1:]] | ((ep[idx[1:]] - ep[idx[:-1]]) > EP_GAP)]
            starts = np.flatnonzero(brk); ends = np.r_[starts[1:], len(idx)]
            out = []
            for a, e in zip(starts, ends):
                r = idx[a:e]
                if int(ep[r[-1]] - ep[r[0]]) < min_sec:
                    continue
                v = None if val is None else val(r)
                out.append([CAT_IDX[cat], int(sidi[r[0]]), int(ep[r[0]]), int(ep[r[-1]]), int(inz[r].any()), int(y[r].max()), v])
            return out

        all_ep = episodes(np.ones(len(li), bool), "all", val=lambda r: int(len(r)))
        items += all_ep
        idx_first = np.flatnonzero(np.r_[True, (sidi[1:] != sidi[:-1]) | ((ep[1:] - ep[:-1]) > EP_GAP)])
        assert len(idx_first) == len(all_ep)
        for k, it in zip(idx_first, all_ep):
            if hist[k] < START_SEC:
                items.append([CAT_IDX["start"]] + it[1:6] + [int(hist[k])])
        # 육지 가로지름: 전체 에피소드마다 시작·중간·끝 프레임에서 판정 (라벨 프레임에 남아 있으면 label.py 의 프레임 마스크가 놓친 것)
        xa = ((rows.lo_a.to_numpy() - CENTER_LON) * MX)[li]; ya = ((rows.la_a.to_numpy() - CENTER_LAT) * MY)[li]
        xb = ((rows.lo_b.to_numpy() - CENTER_LON) * MX)[li]; yb = ((rows.la_b.to_numpy() - CENTER_LAT) * MY)[li]
        land = np.zeros(len(li), bool)
        for it, k in zip(all_ep, idx_first):
            r = np.arange(k, k + it[6])
            for j in {r[0], r[len(r) // 2], r[-1]}:
                if self.coast.cross(xa[j], ya[j], xb[j], yb[j]):
                    land[r] = True
                    break
        fl = fl | (128 * land)
        dcpa = rows.dcpa_nm.to_numpy()[li]
        for bit, key, _, _, _ in FLAGS:
            items += episodes((fl & bit) > 0, key, MIN_FLAG_SEC,
                              val=(lambda r: round(float(np.nanmax(dcpa[r])), 2)) if key == "far" else (lambda r: int(len(r))))

        # ---- R 묶음: 유효 사건(라벨에 쓰임) — (sid, event_id) 별 사건 구간 ----
        evi = np.flatnonzero((rows.event_id.to_numpy() >= 0) & (y_all >= 0))
        ev_key = sidi_all[evi] * 1_000_000 + rows.event_id.to_numpy()[evi]
        n_ev_sid = {}
        for key in np.unique(ev_key):
            r = evi[ev_key == key]
            si = int(sidi_all[r[0]]); n_ev_sid[si] = n_ev_sid.get(si, 0) + 1
            base = [si, int(ep_all[r[0]]), int(ep_all[r[-1]]), int(inz_all[r].any()), int(max(y_all[r].max(), 0)), round(float(rng_all[r].min()), 2)]
            items.append([CAT_IDX["event"]] + base)
            a, bsh = rows.ship_a.iat[r[0]], rows.ship_b.iat[r[0]]
            if self.is_tug(a) or self.is_tug(bsh):
                items.append([CAT_IDX["r5_tug"]] + base)
        for si, n in n_ev_sid.items():
            if n >= 2:
                r = np.flatnonzero(sidi_all == si)
                items.append([CAT_IDX["multi"], si, int(ep_all[r[0]]), int(ep_all[r[-1]]), int(inz_all[r].any()), int(max(y_all[r].max(), 0)), int(n)])
        # ---- R 묶음: 마스크 구간 — 사유별. 근접 구간 끊기 규칙은 label.py 와 같음(공백 > RUN_GAP) ----
        mi = np.flatnonzero(y_all < 0)
        if len(mi):
            reason = rows.mask_reason.to_numpy()[mi]
            rid = runs(sidi_all[mi], ep_all[mi], RUN_GAP, extra_break=np.r_[False, reason[1:] != reason[:-1]])
            for k in range(rid.max() + 1):
                r = mi[rid == k]
                rs = str(reason[rid == k][0]); rmin = float(rng_all[r].min())
                base = [int(sidi_all[r[0]]), int(ep_all[r[0]]), int(ep_all[r[-1]]), int(inz_all[r].any()), -1, round(rmin, 2)]
                if rs == "scope":
                    if rmin <= CLOSE_D:
                        items.append([CAT_IDX["noscope"]] + base)
                    continue
                if rs in RULES:
                    items.append([CAT_IDX[f"r{RULES.index(rs) + 1}_{rs}" if rs != "along" else "r5c_along"]] + base)
                    if rmin <= CLOSE_D:
                        items.append([CAT_IDX["event_x"]] + base)
        items.sort(key=lambda it: (it[2], it[0]))
        out = {"cats": [{"key": k, "group": g, "label": l, "desc": ds, "n": int(sum(1 for it in items if it[0] == i))} for i, (k, g, l, ds) in enumerate(CATS)],
               "sids": sids_all, "items": items}
        with gzip.open(d / "cases.json.gz", "wt", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
        self.state[s] = "ready"
        log(f"[{s}] 사례 {len(items):,} 건 (" + ", ".join(f"{c['key']} {c['n']:,}" for c in out["cats"]) + f")  {time.time() - t0:.0f}s")


# ---- HTTP ------------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    data: Data = None   # type: ignore

    def log_message(self, fmt, *args):   # 조용히
        if self.server.verbose:   # type: ignore[attr-defined]
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def send_json(self, obj, status=200):
        raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()
        self._send(raw, "application/json; charset=utf-8", status)

    def _send(self, raw, ctype, status=200, pre_gz=False):
        gz = pre_gz or ("gzip" in self.headers.get("Accept-Encoding", "") and len(raw) > 2048)
        if gz and not pre_gz:
            raw = gzip.compress(raw, 5)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        if gz:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        u = urlparse(self.path); qs = {k: v[0] for k, v in parse_qs(u.query).items()}
        D = self.data
        try:
            if u.path in ("/", "/index.html"):
                self._send((HERE / "review.html").read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/sessions":
                self.send_json({"tick": TICK, "chunk": CHUNK, "sessions": [dict(D.meta[s], state=D.state[s]) for s in D.sessions]})
            elif u.path == "/api/static":
                self.send_json({"zones": D.zones, "overlay": D.overlay, "khoa": D.khoa, "kcg": D.kcg,
                                "label": {"close_d": CLOSE_D, "close_x": CLOSE_X, "warn_max": WARN_MAX, "grades": LSPEC["grades"],
                                          "scope": LSPEC.get("scope"), "dir": str(LABELS)},
                                "land_rule": f"공식 해안선(방파제·부두 포함, 다리 제외) 선분 교차, 끝점 {D.coast.tol:.0f}m 무시",
                                "anch_rule": f"정지 ≤{ANCH_SOG}kt 이고 공식 해안선에서 {ANCH_COAST_M}m 밖 → 투묘 추정",
                                "cpa_rule": f"상대속도 <{REL_MIN}m/s 무운동 · 거리 증가 중 멀어짐 · 그 밖 접근 (프레임 열로 판정)",
                                "need_future": NEED_FUTURE, "mask_reasons": MASK_REASONS, "mask_labels": MASK_LABELS,
                                "flags": [{"bit": b, "key": k, "group": g, "label": l} for b, k, g, l, _ in FLAGS],
                                "cats": [{"key": k, "group": g, "label": l, "desc": ds} for k, g, l, ds in CATS], "rmin_cats": RMIN_CATS})
            elif u.path == "/api/chunk":
                s = qs["s"]; t0 = int(qs["t0"])
                if s not in D.meta:
                    return self.send_json({"error": "unknown session"}, 404)
                self.send_json(D.chunk(s, t0))
            elif u.path == "/api/density":
                p = CACHE / qs["s"] / "density.json"
                if not p.exists():
                    return self.send_json({"state": D.state.get(qs["s"], "unknown")}, 202)
                self._send(p.read_bytes(), "application/json; charset=utf-8")
            elif u.path == "/api/cases":
                p = CACHE / qs["s"] / "cases.json.gz"
                if not p.exists():
                    return self.send_json({"state": D.state.get(qs["s"], "unknown")}, 202)
                self._send(p.read_bytes(), "application/json; charset=utf-8", pre_gz=True)
            elif u.path == "/api/sid":
                self.send_json(D.sid_rows(qs["s"], qs["sid"]))
            else:
                self.send_json({"error": "not found"}, 404)
        except Exception as e:   # noqa: BLE001
            import traceback; traceback.print_exc()
            self.send_json({"error": str(e)}, 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--sessions", nargs="*", default=SESSIONS)
    ap.add_argument("--threads", type=int, default=8, help="DuckDB 스레드")
    ap.add_argument("--prepare", action="store_true", help="캐시(밀도·사례)만 만들고 종료")
    ap.add_argument("--no-prepare", action="store_true", help="기동 시 캐시를 만들지 않음")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    D = Data(a.sessions, a.threads, a.v)
    print(f"라벨 {LABELS}  (실제 근접 사건: 거리 ≤{CLOSE_D}nm, 구간 ≤{CLOSE_X}nm, W ≤{WARN_MAX:.0f}분)")
    print("세션: " + ", ".join(f"{s} {D.meta[s]['hours']}h 사건 {D.meta[s]['n_events']:,} {D.state[s]}" for s in D.sessions))
    if a.prepare:
        for s in D.sessions:
            D.prepare(s)
        return 0
    if not a.no_prepare:
        def bg():
            for s in D.sessions:
                try:
                    D.prepare(s)
                except Exception as e:   # noqa: BLE001
                    D.state[s] = f"error: {e}"; print(f"[{s}] 캐시 실패: {e}", file=sys.stderr)
        threading.Thread(target=bg, daemon=True).start()
    Handler.data = D
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.verbose = a.v   # type: ignore[attr-defined]
    srv.daemon_threads = True
    print(f"라벨 검토 서버  http://{a.host}:{a.port}/   (Ctrl+C 로 종료)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
