"""부산항 범위의 OSM 지형·해사 객체를 받아 콘솔 오버레이 JSON 으로 저장.

    해안선 natural=coastline / 항만 구조물 man_made=pier|breakwater|quay|groyne
    해사 객체(OpenSeaMap) seamark:type = fairway | anchorage | separation_* | restricted_area
데이터: © OpenStreetMap contributors (ODbL). 출력 data/static/busan_osm_overlay.json
"""

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/static/busan_osm_overlay.json"
BBOX = (34.88, 128.82, 35.30, 129.42)   # S, W, N, E — 관제구역 + 여백
TOL = 0.00004                            # 단순화 허용 오차(도) ≈ 4m

Q = f"""
[out:json][timeout:180];
(
  way["natural"="coastline"]({BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]});
  way["man_made"~"^(pier|breakwater|quay|groyne)$"]({BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]});
  way["seamark:type"~"^(fairway|anchorage|separation_zone|separation_lane|separation_boundary|separation_line|restricted_area|anchor_berth|precautionary_area)$"]({BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]});
  relation["seamark:type"~"^(fairway|anchorage|separation_zone|restricted_area|precautionary_area)$"]({BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]});
);
out geom;
"""


def rdp(pts, tol):
    """Douglas-Peucker (위경도 평면 근사)."""
    if len(pts) < 3:
        return pts
    (x0, y0), (x1, y1) = pts[0], pts[-1]
    dx, dy = x1 - x0, y1 - y0
    L2 = dx * dx + dy * dy
    best, bi = 0.0, 0
    for i in range(1, len(pts) - 1):
        px, py = pts[i]
        if L2 == 0:
            d = ((px - x0) ** 2 + (py - y0) ** 2) ** 0.5
        else:
            t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / L2))
            d = ((px - (x0 + t * dx)) ** 2 + (py - (y0 + t * dy)) ** 2) ** 0.5
        if d > best:
            best, bi = d, i
    if best > tol:
        return rdp(pts[:bi + 1], tol)[:-1] + rdp(pts[bi:], tol)
    return [pts[0], pts[-1]]


def cat_of(tags):
    if tags.get("natural") == "coastline":
        return "coast"
    if tags.get("man_made") in ("pier", "breakwater", "quay", "groyne"):
        return "structure"
    st = tags.get("seamark:type", "")
    if st == "fairway":
        return "fairway"
    if st in ("anchorage", "anchor_berth"):
        return "anchorage"
    if st.startswith("separation") or st == "precautionary_area":
        return "tss"
    if st == "restricted_area":
        return "restricted"
    return None


def main():
    req = urllib.request.Request("https://overpass-api.de/api/interpreter", data=Q.encode(),
                                 headers={"User-Agent": "vts-console-overlay/1.0"})
    with urllib.request.urlopen(req, timeout=240) as r:
        data = json.load(r)
    feats = {"coast": [], "structure": [], "fairway": [], "anchorage": [], "tss": [], "restricted": []}
    names = {}
    raw_pts = 0
    for el in data["elements"]:
        tags = el.get("tags", {})
        cat = cat_of(tags)
        if cat is None:
            continue
        geoms = []
        if el["type"] == "way" and "geometry" in el:
            geoms.append(el["geometry"])
        elif el["type"] == "relation":
            for m in el.get("members", []):
                if m.get("type") == "way" and "geometry" in m:
                    geoms.append(m["geometry"])
        for g in geoms:
            pts = [(p["lat"], p["lon"]) for p in g]
            raw_pts += len(pts)
            s = rdp(pts, TOL)
            feats[cat].append([[round(a, 5), round(b, 5)] for a, b in s])
        nm = tags.get("seamark:name") or tags.get("name")
        if nm and cat in ("fairway", "anchorage", "tss", "restricted") and geoms:
            g0 = geoms[0]
            names.setdefault(cat, []).append([nm, round(sum(p["lat"] for p in g0) / len(g0), 5), round(sum(p["lon"] for p in g0) / len(g0), 5)])
    out = {"source": "© OpenStreetMap contributors (ODbL), OpenSeaMap", "bbox": BBOX, "features": feats, "names": names}
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    kept = sum(len(p) for v in feats.values() for p in v)
    print(f"받음: 요소 {len(data['elements']):,}  점 {raw_pts:,} → 단순화 {kept:,}  파일 {OUT.stat().st_size/1e3:.0f}KB")
    for k, v in feats.items():
        print(f"  {k:<10} {len(v):>5} 선   점 {sum(len(p) for p in v):>7,}   이름 {len(names.get(k, []))}")


if __name__ == "__main__":
    sys.exit(main())
