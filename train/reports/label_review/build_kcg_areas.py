"""해양경찰청 VTS 안내 페이지의 정박지·도선구역 좌표 → data/static/busan_kcg_areas.json, 그리고 항적으로 검증.

출처 (2026-08-26 열람)
    부산항 VTS   https://www.kcg.go.kr/kcg/si/sub/info.do?page=2836&num=09&mi=2836
    부산신항 VTS https://www.kcg.go.kr/kcg/si/sub/info.do?page=2836&num=08&mi=2836

검증: session_2 격자에서 0.5kt 이하로 30분 이상 머문 '정지 구간'의 위치를 모아 정박지 다각형 안 / 점 정박지
500m 안 / 선석(국립해양조사원 층) 200m 안 / 그 밖으로 분류합니다. 좌표를 잘못 옮겼으면 정박지가 비어 나옵니다.

사용:  ../.venv/bin/python reports/label_review/build_kcg_areas.py
"""

import glob
import json
import sys
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))   # vts.shp
from vts.shp import read_shp, to_latlon  # noqa: E402   (src/vts/shp.py — 여기 있던 복사본은 2026-08-28 정리로 제거)

SRC = {"busan": "https://www.kcg.go.kr/kcg/si/sub/info.do?page=2836&num=09&mi=2836",
       "newport": "https://www.kcg.go.kr/kcg/si/sub/info.do?page=2836&num=08&mi=2836"}


def dms(s):
    """'35-04-35.1' → 도. 초는 생략 가능."""
    p = [float(v) for v in s.split("-")]
    return p[0] + p[1] / 60 + (p[2] if len(p) > 2 else 0) / 3600


def pt(lat, lon):
    return [round(dms(lat), 6), round(dms(lon), 6)]


def ring(pts):
    """자기교차하면 무게중심 기준 각도 순으로 다시 정렬 (볼록 다각형 전제)."""
    def segs_cross(a, b, c, d):
        def o(p, q, r): return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return (o(a, b, c) * o(a, b, d) < 0) and (o(c, d, a) * o(c, d, b) < 0)
    n = len(pts)
    edges = [(pts[i], pts[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 2, n):
            if (i == 0 and j == n - 1):
                continue
            if segs_cross(*edges[i], *edges[j]):
                c = np.mean(pts, axis=0)
                return sorted(pts, key=lambda p: np.arctan2(p[0] - c[0], p[1] - c[1]))
    return pts


AREAS = {
    "source": SRC, "retrieved": "2026-08-26", "crs": "WGS-84 (페이지 명시)",
    "anchorages": [
        # 부산항 — 작업 및 대기(집단) 정박지
        {"name": "E-1", "port": "busan", "kind": "point", "center": pt("35-06-11.1", "129-02-58.9"), "gt": "≤5,000", "ships": 1},
        {"name": "E-2", "port": "busan", "kind": "point", "center": pt("35-06-22.1", "129-03-10.9"), "gt": "≥10,000", "ships": 1},
        {"name": "O-2", "port": "busan", "kind": "polygon", "points": ring([pt("35-05-46", "129-04-06"), pt("35-06-00", "129-04-17"), pt("35-05-22", "129-04-30"), pt("35-05-40", "129-04-50")]), "gt": "<3,000", "ships": 4},
        {"name": "M-7", "port": "busan", "kind": "point", "center": pt("35-05-21.1", "129-04-55.9"), "gt": "<10,000", "ships": 1},
        {"name": "M-8", "port": "busan", "kind": "point", "center": pt("35-05-14.1", "129-05-11.9"), "gt": "≥10,000", "ships": 1},
        {"name": "M-9", "port": "busan", "kind": "point", "center": pt("35-05-02.1", "129-05-27.9"), "gt": "≥10,000", "ships": 1},
        {"name": "S-1", "port": "busan", "kind": "point", "center": pt("35-08-51.1", "129-08-26.8"), "gt": "≤10,000", "ships": 1, "radius_m": 200},
        # 부산항 — 대기 정박지 (남외항)
        {"name": "N-1", "port": "busan", "kind": "polygon", "points": ring([pt("35-04-35.1", "129-02-00.0"), pt("35-04-35.1", "129-02-21.5"), pt("35-04-01.7", "129-03-11.1"), pt("35-04-01.7", "129-02-03.9")]), "gt": "≤1,000", "ships": 8},
        {"name": "N-2", "port": "busan", "kind": "polygon", "points": [pt("35-04-35.2", "129-01-35.5"), pt("35-04-35.2", "129-01-53.4"), pt("35-03-10.8", "129-01-52.4"), pt("35-03-10.6", "129-01-02.2"), pt("35-03-41.3", "129-01-29.7"), pt("35-04-26.9", "129-01-29.7")], "gt": "1,000~3,000", "ships": 7},
        {"name": "N-3", "port": "busan", "kind": "polygon", "points": ring([pt("35-04-01.7", "129-02-03.9"), pt("35-04-01.7", "129-03-11.1"), pt("35-02-55.9", "129-04-48.2"), pt("35-02-39.5", "129-02-13.5")]), "gt": "3,000~10,000", "ships": 18},
        {"name": "N-4", "port": "busan", "kind": "polygon", "points": ring([pt("35-02-39.5", "129-02-13.5"), pt("35-02-55.9", "129-04-48.2"), pt("35-02-09.6", "129-05-23.7"), pt("35-01-36.7", "129-02-38.1")]), "gt": "10,000~30,000", "ships": 8},
        {"name": "N-5", "port": "busan", "kind": "polygon", "points": ring([pt("35-01-36.7", "129-02-38.1"), pt("35-02-09.6", "129-05-23.7"), pt("35-00-11.3", "129-04-48.1"), pt("35-00-11.5", "129-02-38.1")]), "gt": ">30,000", "ships": 7},
        # 부산신항
        {"name": "W-1", "port": "newport", "kind": "point", "center": pt("35-00-21.0", "128-53-45.0"), "gt": "≤80,000", "ships": 1},
        {"name": "W-2", "port": "newport", "kind": "point", "center": pt("35-00-25.0", "128-54-40.0"), "gt": "≤250,000", "ships": 1, "note": "흘수 18m 이하"},
        {"name": "U-1", "port": "newport", "kind": "point", "center": pt("35-00-00.0", "128-51-44.2"), "gt": "≤30,000", "ships": 1},
        {"name": "U-2", "port": "newport", "kind": "point", "center": pt("35-00-06.5", "128-52-22.0"), "gt": "≤30,000", "ships": 1},
        {"name": "U-3", "port": "newport", "kind": "point", "center": pt("35-00-14.0", "128-53-01.5"), "gt": "≤30,000", "ships": 1},
        {"name": "U-4", "port": "newport", "kind": "point", "center": pt("35-00-42.0", "128-52-50.5"), "gt": "≤30,000", "ships": 1},
        {"name": "U-5", "port": "newport", "kind": "point", "center": pt("35-00-49.0", "128-53-30.5"), "gt": "≤30,000", "ships": 1},
        {"name": "U-6", "port": "newport", "kind": "point", "center": pt("35-00-54.0", "128-54-10.0"), "gt": "≤30,000", "ships": 1},
    ],
    "pilot_areas": [
        {"name": "북항 승선구역", "port": "busan", "points": ring([pt("35-05-00", "129-08-27"), pt("35-05-00", "129-10-00"), pt("35-03-20", "129-10-00"), pt("35-04-15", "129-07-58")])},
        {"name": "감천항 승선구역", "port": "busan", "points": [pt("35-02-34", "129-01-50"), pt("35-02-30", "129-02-19"), pt("35-01-42", "129-02-38"), pt("35-01-34", "129-01-57"), pt("35-01-56", "129-01-33")]},
        {"name": "신항 승선구역", "port": "newport", "points": ring([pt("34-57-36", "128-49-50"), pt("34-57-21", "128-49-06"), pt("34-58-48", "128-48-27"), pt("34-58-59", "128-49-10")])},
        {"name": "신항 하선구역", "port": "newport", "points": ring([pt("34-59-33", "128-48-07"), pt("34-59-23", "128-47-28"), pt("35-00-23", "128-47-10"), pt("35-00-44", "128-47-37")])},
        {"name": "신항 승선구역(기상악화)", "port": "newport", "points": ring([pt("34-59-12", "128-49-04"), pt("34-59-00", "128-48-22"), pt("35-00-45", "128-47-37"), pt("35-01-07", "128-48-05")])},
        {"name": "신항 하선구역(기상악화)", "port": "newport", "points": ring([pt("35-02-14", "128-46-58"), pt("35-02-27", "128-46-14"), pt("35-03-31", "128-46-47"), pt("35-03-31", "128-46-58")])},
    ],
    "notes": ["점 정박지의 반경은 페이지에 없음(S-1 만 200m). 검증·표시는 500m 를 가정값으로 씀.",
              "북항 하선구역은 '조도 방파제 0.3마일 밖 출항항로', 감천항 하선구역은 '남방파제 0.3마일 밖' — 도형 없음.",
              "신항 12kt 제한구역(가덕수도, 3부두 서측 끝단~호남도 북서측 끝단 동측)은 기점 좌표가 없어 미수록."],
}

POINT_R = 500.0    # m. 점 정박지 검증 반경(가정)
BERTH_R = 200.0    # m. 선석 판정 반경
MX, MY = 111320 * np.cos(np.radians(35.05)), 110540


def pip(lat, lon, pts):
    inside = np.zeros(len(lat), bool)
    P = np.asarray(pts, float)
    for i in range(len(P)):
        yi, xi = P[i]; yj, xj = P[i - 1]
        cond = (yi > lat) != (yj > lat)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (xj - xi) * (lat - yi) / (yj - yi) + xi
        inside ^= cond & (lon < xint)
    return inside


def main():
    out = ROOT / "data/static/busan_kcg_areas.json"
    json.dump(AREAS, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"→ {out}  정박지 {len(AREAS['anchorages'])}  도선구역 {len(AREAS['pilot_areas'])}")

    # 선석(국립해양조사원) 점
    berths = to_latlon(read_shp(glob.glob(str(ROOT / "data/static/해양수산부*/**/VI_BERTHS_P.shp"), recursive=True)[0]))
    bl = np.array([r["geom"]["parts"][0][0] for r in berths if r["geom"]])
    # 정지 구간 — session_2, 0.5kt 이하 30분 이상 연속 (10초 격자 180행)
    con = duckdb.connect(); con.execute("SET threads=16"); con.execute("SET memory_limit='24GB'")
    runs = con.execute(f"""
        WITH g AS (SELECT SHIP_CODE s, epoch(t)::BIGINT ep, lat, lon, sog <= 0.5 AS slow FROM read_parquet('{ROOT}/data/grid/session_2/*.parquet')
                   WHERE lat BETWEEN 34.75 AND 35.25 AND lon BETWEEN 128.7 AND 129.4),
             m AS (SELECT *, CASE WHEN slow AND NOT COALESCE(LAG(slow) OVER (PARTITION BY s ORDER BY ep), FALSE) THEN 1 ELSE 0 END AS st FROM g),
             r AS (SELECT *, SUM(st) OVER (PARTITION BY s ORDER BY ep) AS rid FROM m WHERE slow)
        SELECT s, rid, count(*) n, median(lat) lat, median(lon) lon, (max(ep)-min(ep))/60.0 dur_min,
               (quantile_cont(lat,0.95)-quantile_cont(lat,0.05))*{MY} AS swing_lat_m, (quantile_cont(lon,0.95)-quantile_cont(lon,0.05))*{MX} AS swing_lon_m
        FROM r GROUP BY s, rid HAVING count(*) >= 180""").df()
    print(f"정지 구간(≥30분) {len(runs):,} 건, 선박 {runs.s.nunique()}")
    lat, lon = runs.lat.to_numpy(), runs.lon.to_numpy()
    cat = np.full(len(runs), "기타", object)
    # 선석 200m
    d = np.sqrt(((lat[:, None] - bl[None, :, 0]) * MY) ** 2 + ((lon[:, None] - bl[None, :, 1]) * MX) ** 2)
    cat[d.min(1) <= BERTH_R] = "선석"
    # 정박지
    hits = {}
    for a in AREAS["anchorages"]:
        if a["kind"] == "polygon":
            m = pip(lat, lon, a["points"])
        else:
            c = a["center"]; m = np.sqrt(((lat - c[0]) * MY) ** 2 + ((lon - c[1]) * MX) ** 2) <= a.get("radius_m", POINT_R)
        hits[a["name"]] = (int(m.sum()), int(runs.s[m].nunique()), float(np.median(runs.dur_min[m])) if m.any() else 0, float(np.median(np.maximum(runs.swing_lat_m, runs.swing_lon_m)[m])) if m.any() else 0)
        cat[m & (cat != "선석")] = "정박지"
    for a in AREAS["pilot_areas"]:
        m = pip(lat, lon, a["points"]); cat[m & (cat == "기타")] = "도선구역"
    print("\n정박지별 정지 구간 (건수, 선박 수, 지속 중앙값 분, 위치 흔들림 중앙값 m):")
    for k, v in hits.items():
        print(f"  {k:5s} {v[0]:5d}건  {v[1]:3d}척  {v[2]:6.0f}분  흔들림 {v[3]:4.0f}m")
    import collections
    print("\n분류:", dict(collections.Counter(cat)))
    sw = np.maximum(runs.swing_lat_m, runs.swing_lon_m)
    for c in ("선석", "정박지", "기타"):
        m = cat == c
        if m.any():
            print(f"  {c}: 지속 중앙값 {np.median(runs.dur_min[m]):.0f}분, 위치 흔들림 중앙값 {np.median(sw[m]):.0f}m (p90 {np.percentile(sw[m], 90):.0f}m)")
    # 그림
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in font_manager.findSystemFonts():
        if "NanumGothic" in f or "Nanum" in f:
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name(); break
    plt.rcParams["axes.unicode_minus"] = False
    coast = to_latlon(read_shp(glob.glob(str(ROOT / "data/static/해양수산부*/**/2026 해안선.shp"), recursive=True)[0]))
    fig, ax = plt.subplots(figsize=(14, 11), dpi=110)
    for r in coast:
        g = r["geom"]
        if not g:
            continue
        for part in g["parts"]:
            P = np.array(part)
            if P[:, 0].max() < 34.85 or P[:, 0].min() > 35.2 or P[:, 1].max() < 128.75 or P[:, 1].min() > 129.3:
                continue
            ax.plot(P[:, 1], P[:, 0], color="#8C7B5E", lw=0.6)
    zones = json.load(open(ROOT / "data/static/busan_vts_zones.json"))["zones"]
    for k, z in zones.items():
        P = np.array(z["points"]); ax.plot(np.r_[P[:, 1], P[0, 1]], np.r_[P[:, 0], P[0, 0]], color="#2E8B9A", lw=1, ls="--", alpha=.7)
    col = {"선석": "#5F7381", "정박지": "#E8B133", "도선구역": "#C46BD8", "기타": "#E63C5B"}
    for c in ("기타", "선석", "정박지", "도선구역"):
        m = cat == c; ax.scatter(lon[m], lat[m], s=6, c=col[c], alpha=.6, label=f"정지 구간 — {c} ({m.sum()})", zorder=3)
    for a in AREAS["anchorages"]:
        if a["kind"] == "polygon":
            P = np.array(a["points"]); ax.fill(P[:, 1], P[:, 0], color="#E8B133", alpha=.12); ax.plot(np.r_[P[:, 1], P[0, 1]], np.r_[P[:, 0], P[0, 0]], color="#E8B133", lw=1.2)
            ax.text(P[:, 1].mean(), P[:, 0].mean(), a["name"], color="#8a6a10", fontsize=9, ha="center")
        else:
            c = a["center"]; r = a.get("radius_m", POINT_R)
            ax.add_patch(plt.Circle((c[1], c[0]), r / MX, fill=False, color="#E8B133", lw=1.2)); ax.text(c[1], c[0] + r / MY, a["name"], color="#8a6a10", fontsize=8, ha="center")
    for a in AREAS["pilot_areas"]:
        P = np.array(a["points"]); ax.plot(np.r_[P[:, 1], P[0, 1]], np.r_[P[:, 0], P[0, 0]], color="#C46BD8", lw=1, ls=":")
    ax.scatter(bl[:, 1], bl[:, 0], marker="s", s=10, c="#3F5262", label=f"선석 (국립해양조사원, {len(bl)})", zorder=2)
    ax.set_xlim(128.75, 129.3); ax.set_ylim(34.9, 35.2); ax.set_aspect(1 / np.cos(np.radians(35.05)))
    ax.set_title("정박지(해경 안내 좌표) · 도선구역 · 선석 vs session_2 정지 구간(≤0.5kt, ≥30분) 위치", fontsize=11)
    ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=.2)
    png = HERE / "kcg_areas_check.png"; fig.savefig(png, bbox_inches="tight"); print(f"→ {png}")


if __name__ == "__main__":
    main()
