"""지형 판정 — 로컬 ENU 미터 좌표, 폴리곤 안 판정, 해안선 교차.

`normalize` 의 원점(CENTER_LAT/LON)과 같은 평면 근사를 씁니다.

해안선은 **국립해양조사원 공식 해안선**(data/static/해양수산부 국립해양조사원_해안선_*/…/2026 해안선.shp,
부산 근해 박스)을 씁니다. 방파제(CAT_COA 11)·부두(14)·방벽(15)이 해안선에 포함돼 있고, 다리(GRP_CON 03)는
배가 밑으로 지나므로 장애물에서 뺍니다. 파싱이 10초쯤 걸려 선분을 data/static/coast_segments.npz 에 캐시합니다.
공식 층이 없으면 중단합니다(다른 자료로 대체하지 않음). OSM 층(busan_osm_overlay.json)은 화면 표시용으로만 남아 있고
판정에는 쓰지 않습니다 — OSM 구조물에는 하천 구조물과 부산항대교가 섞여 있습니다.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

from vts.normalize import CENTER_LAT, CENTER_LON
from vts.units import M_PER_DEG_LAT, M_PER_DEG_LON_EQ

ROOT = Path(__file__).resolve().parents[2]
MX = M_PER_DEG_LON_EQ * np.cos(np.radians(CENTER_LAT))   # 경도 1도 = MX 미터 (부산 위도)
MY = M_PER_DEG_LAT
BOX = (34.60, 35.30, 128.70, 129.45)                      # lat0, lat1, lon0, lon1 — 부산 근해
OFFICIAL_GLOB = str(ROOT / "data/static/해양수산부*/**/2026 해안선.shp")
OFFICIAL_CACHE = ROOT / "data/static/coast_segments.npz"
BRIDGE_GRP_CON = 3                                        # 해안선 속성 명세서: GRP_CON 03 = 다리(통계미반영)


def enu(lat, lon):
    """(lat, lon) 도 → (x, y) 미터. 배열 가능."""
    return (np.asarray(lon, float) - CENTER_LON) * MX, (np.asarray(lat, float) - CENTER_LAT) * MY


def pip(lat, lon, pts):
    """점들이 폴리곤 안인가 — 레이 캐스팅, 벡터화. pts = [[lat, lon], ...]"""
    lat = np.asarray(lat, float); lon = np.asarray(lon, float)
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


KHOA_CACHE = ROOT / "data/static/khoa_busan.json"


def load_khoa(cache: Path = KHOA_CACHE) -> dict:
    """국립해양조사원 개방 층(부산 근해 부분: 해안선 2026 · 통항분리구역 · 선석)을 화면용 JSON 으로.
    최초 1회 SHP 파싱(~10초) 뒤 cache 에 저장. 평가 콘솔·라벨 검토 서버가 같이 씁니다 (2026-08-28 label_review/server.py 에서 이동)."""
    if cache.exists():
        return json.load(open(cache, encoding="utf-8"))
    from vts.shp import read_shp, to_latlon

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
    cache.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    return out


def _segs_from_lines(lines):
    segs = []
    for ln in lines:
        a = np.asarray(ln, float)
        if len(a) < 2:
            continue
        x, y = enu(a[:, 0], a[:, 1])
        segs.append(np.c_[x[:-1], y[:-1], x[1:], y[1:]])
    return np.vstack(segs) if segs else np.zeros((0, 4))


def official_segments():
    """공식 해안선 선분 (ENU m, 부산 박스, 다리 제외). 캐시가 있으면 캐시."""
    if OFFICIAL_CACHE.exists():
        return np.load(OFFICIAL_CACHE)["segs"]
    files = glob.glob(OFFICIAL_GLOB, recursive=True)
    if not files:
        return None
    from vts.shp import read_shp, to_latlon
    lines = []
    for r in to_latlon(read_shp(files[0])):
        g = r["geom"]
        if not g or r.get("GRP_CON") == BRIDGE_GRP_CON:
            continue
        for part in g["parts"]:
            if len(part) >= 2 and any(BOX[0] <= la <= BOX[1] and BOX[2] <= lo <= BOX[3] for la, lo in part):
                lines.append(part)
    segs = _segs_from_lines(lines)
    OFFICIAL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OFFICIAL_CACHE, segs=segs)
    return segs


class Coast:
    """공식 해안선 선분과의 선분 교차 검사.

    두 척을 잇는 직선이 선분 하나라도 가로지르면 True. 양 끝 tol_m 안의 교차는 무시합니다 —
    부두에 붙은 배는 GPS·해안선 오차로 안벽선 위에 걸쳐 출발 직후 '교차'하는 오판이 나기 때문.
    """

    def __init__(self, tol_m: float = 30.0):
        S = official_segments()
        if S is None or len(S) == 0:
            raise FileNotFoundError(f"공식 해안선 없음: {OFFICIAL_GLOB} — 국립해양조사원 해안선 SHP 를 data/static 에 두세요")
        self.source = "official"
        self.x1, self.y1, self.x2, self.y2 = S.T
        self.bx0, self.bx1 = np.minimum(self.x1, self.x2), np.maximum(self.x1, self.x2)
        self.by0, self.by1 = np.minimum(self.y1, self.y2), np.maximum(self.y1, self.y2)
        self.tol = tol_m
        self.n = len(S)
        # 균일 격자 색인 (셀 CELL m): 질의 선분의 상자가 덮는 셀의 선분만 검사 — 공식 층은 선분 17만 개라 전체 훑기는 느림
        self.CELL = 500.0
        self._gx0 = float(self.bx0.min()) if self.n else 0.0; self._gy0 = float(self.by0.min()) if self.n else 0.0
        cx0 = ((self.bx0 - self._gx0) // self.CELL).astype(np.int64); cx1 = ((self.bx1 - self._gx0) // self.CELL).astype(np.int64)
        cy0 = ((self.by0 - self._gy0) // self.CELL).astype(np.int64); cy1 = ((self.by1 - self._gy0) // self.CELL).astype(np.int64)
        self.ncx = int(cx1.max()) + 1 if self.n else 1
        cells, idx = [], []
        for i in range(self.n):
            for cx in range(cx0[i], cx1[i] + 1):
                for cy in range(cy0[i], cy1[i] + 1):
                    cells.append(cx * 1_000_003 + cy); idx.append(i)
        cells = np.asarray(cells, np.int64); idx = np.asarray(idx, np.int64)
        order = np.argsort(cells, kind="stable"); self._cells = cells[order]; self._idx = idx[order]

    def _candidates(self, ax, ay, bx, by):
        cx0 = int((min(ax, bx) - self._gx0) // self.CELL); cx1 = int((max(ax, bx) - self._gx0) // self.CELL)
        cy0 = int((min(ay, by) - self._gy0) // self.CELL); cy1 = int((max(ay, by) - self._gy0) // self.CELL)
        keys = [cx * 1_000_003 + cy for cx in range(cx0, cx1 + 1) for cy in range(cy0, cy1 + 1)]
        if len(keys) > 400:      # 아주 긴 선분(수 km)이면 전체 검사
            return np.arange(self.n)
        lo = np.searchsorted(self._cells, keys, side="left"); hi = np.searchsorted(self._cells, keys, side="right")
        parts = [self._idx[a:b] for a, b in zip(lo, hi) if b > a]
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.int64)

    def cross(self, ax, ay, bx, by):
        c0 = self._candidates(ax, ay, bx, by)
        if len(c0) == 0:
            return False
        c = c0[(self.bx1[c0] >= min(ax, bx)) & (self.bx0[c0] <= max(ax, bx)) & (self.by1[c0] >= min(ay, by)) & (self.by0[c0] <= max(ay, by))]
        if len(c) == 0:
            return False
        cx1, cy1, cx2, cy2 = self.x1[c], self.y1[c], self.x2[c], self.y2[c]
        d1 = (bx - ax) * (cy1 - ay) - (by - ay) * (cx1 - ax); d2 = (bx - ax) * (cy2 - ay) - (by - ay) * (cx2 - ax)
        d3 = (cx2 - cx1) * (ay - cy1) - (cy2 - cy1) * (ax - cx1); d4 = (cx2 - cx1) * (by - cy1) - (cy2 - cy1) * (bx - cx1)
        hit = (d1 * d2 < 0) & (d3 * d4 < 0)
        if not hit.any():
            return False
        L = float(np.hypot(bx - ax, by - ay))
        with np.errstate(divide="ignore", invalid="ignore"):
            t = d3[hit] / (d3[hit] - d4[hit])            # 교차점의 A→B 상 위치 (0~1)
        dist_a, dist_b = t * L, (1.0 - t) * L
        return bool(np.any((dist_a > self.tol) & (dist_b > self.tol)))

    def cross_latlon(self, lat_a, lon_a, lat_b, lon_b):
        ax, ay = enu(lat_a, lon_a); bx, by = enu(lat_b, lon_b)
        return self.cross(float(ax), float(ay), float(bx), float(by))
