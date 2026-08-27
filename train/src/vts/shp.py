"""순수 파이썬 Shapefile(.shp/.dbf/.prj/.cpg) 읽기 — 외부 GIS 라이브러리 없이.

국립해양조사원 개방 층(정박지·항로·통항분리구역·선석·해안선)을 읽기 위한 최소 구현입니다.
지원: Point / PolyLine / Polygon (+Z/M 변형은 XY 만 취함), Null.

    from shp import read_shp
    layer = read_shp("path/to/VI_FAIRWY_A.shp")
    layer["crs"], layer["fields"], layer["records"]  # records: [{"geom": {...}, **attrs}]
    geom = {"type": "polygon"|"polyline"|"point", "parts": [[(x, y), ...], ...]}  (point 는 parts=[[(x,y)]])
"""

from __future__ import annotations

import struct
from pathlib import Path

SHAPE_TYPES = {0: "null", 1: "point", 3: "polyline", 5: "polygon", 8: "multipoint",
               11: "point", 13: "polyline", 15: "polygon", 18: "multipoint",
               21: "point", 23: "polyline", 25: "polygon", 28: "multipoint"}


def _read_dbf(path: Path, encoding: str):
    b = path.read_bytes()
    n_rec = struct.unpack_from("<I", b, 4)[0]
    hdr_len, rec_len = struct.unpack_from("<HH", b, 8)
    fields = []
    pos = 32
    while b[pos] != 0x0D:
        name = b[pos:pos + 11].split(b"\x00", 1)[0].decode("ascii", "replace")
        ftype = chr(b[pos + 11]); flen = b[pos + 16]; fdec = b[pos + 17]
        fields.append((name, ftype, flen, fdec))
        pos += 32
    recs = []
    pos = hdr_len
    for _ in range(n_rec):
        if b[pos:pos + 1] == b"*":       # 삭제 표시
            pos += rec_len; recs.append(None); continue
        off = pos + 1
        row = {}
        for name, ftype, flen, fdec in fields:
            raw = b[off:off + flen]; off += flen
            if ftype in ("C", "M"):
                row[name] = raw.decode(encoding, "replace").strip("\x00 ")
            elif ftype in ("N", "F"):
                s = raw.decode("ascii", "replace").strip()
                try:
                    row[name] = (float(s) if (fdec or "." in s) else int(s)) if s else None
                except ValueError:
                    row[name] = s or None
            elif ftype == "D":
                s = raw.decode("ascii", "replace").strip(); row[name] = s or None
            elif ftype == "L":
                row[name] = raw[:1] in (b"T", b"t", b"Y", b"y")
            else:
                row[name] = raw
        recs.append(row)
        pos += rec_len
    return fields, recs


def _read_shp(path: Path):
    b = path.read_bytes()
    shape_type = struct.unpack_from("<i", b, 32)[0]
    bbox = struct.unpack_from("<4d", b, 36)
    pos = 100
    geoms = []
    n = len(b)
    while pos + 8 <= n:
        _, clen = struct.unpack_from(">ii", b, pos)
        pos += 8
        end = pos + clen * 2
        st = struct.unpack_from("<i", b, pos)[0]
        kind = SHAPE_TYPES.get(st, "unknown")
        if kind == "null":
            geoms.append(None)
        elif kind == "point":
            x, y = struct.unpack_from("<2d", b, pos + 4)
            geoms.append({"type": "point", "parts": [[(x, y)]]})
        elif kind == "multipoint":
            npts = struct.unpack_from("<i", b, pos + 36)[0]
            pts = struct.unpack_from(f"<{2 * npts}d", b, pos + 40)
            geoms.append({"type": "multipoint", "parts": [[(pts[i], pts[i + 1]) for i in range(0, 2 * npts, 2)]]})
        elif kind in ("polyline", "polygon"):
            nparts, npts = struct.unpack_from("<2i", b, pos + 36)
            parts = struct.unpack_from(f"<{nparts}i", b, pos + 44)
            p0 = pos + 44 + 4 * nparts
            pts = struct.unpack_from(f"<{2 * npts}d", b, p0)
            xy = [(pts[i], pts[i + 1]) for i in range(0, 2 * npts, 2)]
            bounds = list(parts) + [npts]
            geoms.append({"type": kind, "parts": [xy[bounds[i]:bounds[i + 1]] for i in range(nparts)]})
        else:
            geoms.append({"type": kind, "parts": []})
        pos = end
    return shape_type, bbox, geoms


def read_shp(path):
    path = Path(path)
    cpg = path.with_suffix(".cpg")
    enc = cpg.read_text().strip() if cpg.exists() else "cp949"
    enc = {"EUC-KR": "cp949", "UTF-8": "utf-8", "UTF8": "utf-8"}.get(enc.upper(), enc)
    prj = path.with_suffix(".prj")
    crs = prj.read_text(errors="replace").strip() if prj.exists() else None
    shape_type, bbox, geoms = _read_shp(path)
    fields, recs = _read_dbf(path.with_suffix(".dbf"), enc)
    if len(recs) != len(geoms):
        raise ValueError(f"{path.name}: dbf {len(recs)} vs shp {len(geoms)} 레코드 수 불일치")
    records = [dict(r or {}, geom=g) for r, g in zip(recs, geoms)]
    return {"path": str(path), "crs": crs, "encoding": enc, "shape_type": SHAPE_TYPES.get(shape_type, shape_type),
            "bbox": bbox, "fields": [f[0] for f in fields], "records": records}


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        L = read_shp(p)
        print(f"{p}\n  crs: {L['crs'][:160] if L['crs'] else None}\n  type {L['shape_type']}  n {len(L['records'])}  bbox {L['bbox']}\n  fields {L['fields']}")


# ---- 좌표 변환: 횡메르카토르(TM) 역변환 — .prj 의 PARAMETER 를 그대로 읽어 씁니다 -------------------
import math
import re


def tm_params(prj_wkt: str):
    """WKT 에서 TM 파라미터와 타원체를 뽑습니다. (Korea 2000 / KGD2002 는 GRS80)"""
    if not prj_wkt or "Transverse_Mercator" not in prj_wkt:
        return None
    P = {m.group(1): float(m.group(2)) for m in re.finditer(r'PARAMETER\["([^"]+)",([-\d.]+)\]', prj_wkt)}
    sph = re.search(r'SPHEROID\["[^"]+",([\d.]+),([\d.]+)\]', prj_wkt)
    return {"a": float(sph.group(1)), "inv_f": float(sph.group(2)), "fe": P["False_Easting"], "fn": P["False_Northing"],
            "lon0": P["Central_Meridian"], "lat0": P["Latitude_Of_Origin"], "k0": P["Scale_Factor"]}


def tm_inverse(x, y, p):
    """TM 투영 좌표(m) → (lat, lon) 도. Snyder(USGS PP 1395) 급수식 — 중앙자오선 ±3° 안에서 mm 급."""
    a = p["a"]; f = 1.0 / p["inv_f"]; e2 = f * (2 - f); ep2 = e2 / (1 - e2)
    k0 = p["k0"]; lat0 = math.radians(p["lat0"]); lon0 = math.radians(p["lon0"])
    def M(phi):
        return a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
                    - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * math.sin(2 * phi)
                    + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * math.sin(4 * phi)
                    - (35 * e2 ** 3 / 3072) * math.sin(6 * phi))
    m = M(lat0) + (y - p["fn"]) / k0
    mu = m / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * math.sin(2 * mu) + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * math.sin(4 * mu)
            + (151 * e1 ** 3 / 96) * math.sin(6 * mu) + (1097 * e1 ** 4 / 512) * math.sin(8 * mu))
    s, c, t = math.sin(phi1), math.cos(phi1), math.tan(phi1)
    C1 = ep2 * c * c; T1 = t * t
    N1 = a / math.sqrt(1 - e2 * s * s); R1 = a * (1 - e2) / (1 - e2 * s * s) ** 1.5
    D = (x - p["fe"]) / (N1 * k0)
    lat = phi1 - (N1 * t / R1) * (D ** 2 / 2 - (5 + 3 * T1 + 10 * C1 - 4 * C1 ** 2 - 9 * ep2) * D ** 4 / 24
                                  + (61 + 90 * T1 + 298 * C1 + 45 * T1 ** 2 - 252 * ep2 - 3 * C1 ** 2) * D ** 6 / 720)
    lon = lon0 + (D - (1 + 2 * T1 + C1) * D ** 3 / 6 + (5 - 2 * C1 + 28 * T1 - 3 * C1 ** 2 + 8 * ep2 + 24 * T1 ** 2) * D ** 5 / 120) / c
    return math.degrees(lat), math.degrees(lon)


def to_latlon(layer):
    """layer 의 모든 좌표를 (lon, lat) → 기록은 (lat, lon) 튜플로 바꾼 새 레코드 목록을 돌려줍니다. 이미 도 단위면 그대로."""
    p = tm_params(layer["crs"])
    out = []
    for r in layer["records"]:
        g = r["geom"]
        if g is None:
            out.append(dict(r, geom=None)); continue
        parts = [[(tm_inverse(x, y, p) if p else (y, x)) for x, y in part] for part in g["parts"]]
        out.append(dict(r, geom={"type": g["type"], "parts": parts}))
    return out
