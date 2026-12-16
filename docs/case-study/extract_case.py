"""케이스 스터디의 '사례 하나 따라가기' 그림용 데이터 추출 → case.json (익명화해서 씀)

평가 세션의 실제 근접 사건 하나를 스트리밍 판정 표 · 선박 표 · 라벨에서 읽어 궤적 · 해안선 · 등급 구간 · 거리를 담고,
anon.anonymize_case 로 배를 알아볼 수 있는 값(선박코드·톤수·정확한 길이)과 사건 시각을 지운 뒤 씁니다.
어느 사건인지(세션·두 배·시각)는 기관 데이터의 값이라 명령행으로만 받습니다.

    python docs/case-study/extract_case.py --session <세션> --a <배 A 코드> --b <배 B 코드> --tstar <사건 epoch> \
        --label-a "예선 A" --label-b "화물선 B" --out docs/case-study/case.json [--train-dir train]
입력(train/ 기준): reports/stream/{stream,ships}_<세션>_3s_full.parquet, data/labels_actual/<세션>,
                  data/static/ship_specs.parquet, data/static/coast_segments.npz  — 모두 기관 데이터라 공개본에는 없음

고른 기준(평가 4세션 사건 1,677건 중): 마스크 없음 · 라벨 예고 ≥ 14분 · 모델 첫 경보 ≥ 10분 전 ·
등속 외삽(CV) 첫 경보 ≤ 6분 전인 25건 → 그중 관제구역 안 5건 가운데 궤적이 가장 읽기 쉬운 것.
"""
import argparse
import json
import pathlib
import sys

import duckdb
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from anon import anonymize_case  # noqa: E402
from vts import geo  # noqa: E402

ROOT = HERE.parents[1] / "train"
S = A = B = None
TS = T0 = T1 = 0


def runs(ep, g, step):
    """연속 같은 등급을 [시작분, 끝분, 등급] 구간으로 (15초 넘게 끊기면 새 구간)."""
    out, cur = [], None
    for e, v in zip(ep, g):
        if cur and v == cur[2] and e - cur[1] <= 15:
            cur[1] = e
        else:
            if cur:
                out.append(cur)
            cur = [int(e), int(e), int(v)]
    out.append(cur)
    return [[round((r0 - TS) / 60, 2), round((r1 + step - TS) / 60, 2), v] for r0, r1, v in out]


def dp(pts, eps):
    """Douglas–Peucker 선 단순화."""
    pts = np.asarray(pts, float)
    if len(pts) < 3:
        return pts.tolist()
    a, b = pts[0], pts[-1]
    ab = b - a
    n = np.hypot(*ab)
    d = np.hypot(*(pts - a).T) if n == 0 else np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / n
    i = int(np.argmax(d))
    if d[i] > eps:
        return dp(pts[: i + 1], eps)[:-1] + dp(pts[i:], eps)
    return [a.tolist(), b.tolist()]


def main():
    global ROOT, S, A, B, TS, T0, T1
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("--session", "--a", "--b", "--label-a", "--label-b", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--tstar", type=int, required=True, help="사건(최근접) 시각, epoch 초")
    ap.add_argument("--train-dir", default=str(ROOT), help="train/ 폴더 (데이터·판정 표가 있는 곳)")
    a = ap.parse_args()
    ROOT, S, A, B, TS = pathlib.Path(a.train_dir), a.session, a.a, a.b, a.tstar
    T0, T1 = TS - 1080, TS + 180
    out_path = pathlib.Path(a.out)
    con = duckdb.connect()
    stream = ROOT / f"reports/stream/stream_{S}_3s_full.parquet"
    ships = ROOT / f"reports/stream/ships_{S}_3s_full.parquet"
    labels = ROOT / f"data/labels_actual/{S}/*.parquet"
    sh = con.sql(f"""select code, ep, lat, lon, sog, cog from '{ships}'
                     where code in ('{A}','{B}') and ep between {T0} and {T1} order by ep""").df()
    st = con.sql(f"""select ep, greatest(g0,g1) g, greatest(r0,r1) r, rng_nm, dcpa_nm, tcpa_min, land, scope from '{stream}'
                     where ship_a='{A}' and ship_b='{B}' and ep between {T0} and {T1} order by ep""").df()
    lb = con.sql(f"""select epoch(t)::bigint ep, y_tau, cv_ytau, mask_reason from '{labels}'
                     where ship_a='{A}' and ship_b='{B}' and epoch(t) between {T0} and {T1} order by ep""").df()
    spec = con.sql(f"""select ship_code, ship_type, gt, loa from '{ROOT / 'data/static/ship_specs.parquet'}'
                       where ship_code in ('{A}','{B}')""").df().set_index("ship_code")
    assert (st.land == 0).all() and (st.scope == 1).all() and (lb.mask_reason == "").all()

    x, y = geo.enu(sh.lat.values, sh.lon.values)
    sh["x"], sh["y"] = x, y
    ox, oy = float(sh.x.mean()), float(sh.y.mean())
    out = {"session": S, "tstar": TS}
    for code, key in [(A, "A"), (B, "B")]:
        z = sh[sh.code == code]
        z = z[(z.ep - T0) % 12 < 3]                      # 12초 간격으로 솎음
        out[key] = [[round((e - TS) / 60, 2), round(X - ox), round(Y - oy), round(float(s), 1), round(float(c))]
                    for e, X, Y, s, c in zip(z.ep, z.x, z.y, z.sog, z.cog)]
        out[key + "_info"] = {"code": code, "type": spec.loc[code, "ship_type"], "loa": float(spec.loc[code, "loa"]),
                              "gt": float(spec.loc[code, "gt"])}

    pad = 1500
    xmn, xmx, ymn, ymx = sh.x.min() - pad, sh.x.max() + pad, sh.y.min() - pad, sh.y.max() + pad
    segs = np.load(ROOT / "data/static/coast_segments.npz")["segs"]
    m = ((np.maximum(segs[:, 0], segs[:, 2]) > xmn) & (np.minimum(segs[:, 0], segs[:, 2]) < xmx)
         & (np.maximum(segs[:, 1], segs[:, 3]) > ymn) & (np.minimum(segs[:, 1], segs[:, 3]) < ymx))
    lines, cur = [], None
    for sg in segs[m]:
        p0, p1 = (sg[0] - ox, sg[1] - oy), (sg[2] - ox, sg[3] - oy)
        if cur and np.allclose(cur[-1], p0):
            cur.append(p1)
        else:
            if cur:
                lines.append(cur)
            cur = [p0, p1]
    lines.append(cur)
    out["coast"] = [[[int(round(a)), int(round(b))] for a, b in dp(l, 6)] for l in lines]

    s15 = st[(st.ep - T0) % 15 < 3]
    out["dist"] = [[round((e - TS) / 60, 2), round(float(v), 3)] for e, v in zip(s15.ep, s15.rng_nm)]
    out["dcpa"] = [[round((e - TS) / 60, 2), round(float(v), 3)] for e, v in zip(s15.ep, s15.dcpa_nm)]
    out["tcpa"] = [[round((e - TS) / 60, 2), round(float(v), 2)] for e, v in zip(s15.ep, s15.tcpa_min)]
    out["r"] = [[round((e - TS) / 60, 2), round(float(v), 3)] for e, v in zip(s15.ep, s15.r)]
    out["model"] = runs(st.ep.values, st.g.values, 3)
    out["label"] = runs(lb.ep.values, lb.y_tau.values, 10)
    out["cv"] = runs(lb.ep.values, lb.cv_ytau.values, 10)
    out = anonymize_case(out, a.label_a, a.label_b)
    out_path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{out_path} ({out_path.stat().st_size / 1024:.1f}KB)  궤적 {len(out['A'])}+{len(out['B'])}점 · "
          f"해안선 {sum(map(len, out['coast']))}점")


if __name__ == "__main__":
    main()
