"""VTS 페어링 — 격자 parquet -> 조우 후보 순서쌍 지표.

각 격자 시각마다 반경 R 이내의 모든 선박 쌍을 찾아
CPA/TCPA와 조우유형(ECM-I)을 계산합니다.

조우 '판정'은 하지 않습니다. 접근 여부/정박 제외/세션화는 다음 단계에서
필터로 처리할 수 있도록 후보와 지표만 저장합니다.

저장은 무방향 1행 (ship_a < ship_b, 사전순). 방위/헤딩/조우유형만
양방향 컬럼으로 둡니다. 학습 시 2행으로 펼치면 됩니다.

사용법
    python -m vts.pairing                          # 전 세션
    python -m vts.pairing session_9 --radius 8
    python -m vts.pairing session_9 --dry-run
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]

from vts.units import NM_M as NM   # 단위 상수는 units.py 한 곳에서 (계산은 SI, 저장·표시는 해사 단위)

RADIUS_NM = 8.0        # H<=15분 대응. 접근속도 25kt x 15분 = 6.25nm + 여유
TCPA_CLIP_MIN = 30.0   # 분. 평행침로에서 발산하는 값 차단 (실측 124분 사례)
REL_SPEED_MIN = 1.0    # m/s. 약 2kt 이하면 상대운동 무의미 -> 현재를 최근접으로 간주
SOG_MOVING = 1.0       # kt

# --- ECM-I (Tam & Bucknall 2010) : 명세서 p.125 그림 4-2, 4-3 --------------
# 상대방위 8구간
BSEC = np.array([0.0, 22.5, 90.0, 112.5, 180.0, 247.5, 270.0, 337.5])
# 상대헤딩 7구간
HSEC = np.array([0.0, 22.5, 90.0, 157.5, 202.5, 270.0, 337.5])

ECM_NAMES = np.array(["NA", "SF", "OT", "CR", "HO", "AM"])
_NA, _SF, _OT, _CR, _HO, _AM = 0, 1, 2, 3, 4, 5

# 행 H1..H7, 열 B1..B8
ECM_TABLE = np.array([
    [_OT, _OT, _OT, _OT, _OT, _OT, _OT, _OT],   # H1
    [_SF, _SF, _NA, _NA, _CR, _CR, _CR, _CR],   # H2
    [_CR, _CR, _NA, _NA, _NA, _CR, _CR, _CR],   # H3
    [_AM, _CR, _NA, _NA, _NA, _NA, _CR, _HO],   # H4
    [_CR, _CR, _CR, _NA, _NA, _NA, _CR, _CR],   # H5
    [_CR, _CR, _CR, _CR, _NA, _NA, _SF, _SF],   # H6
    [_OT, _OT, _OT, _OT, _OT, _OT, _OT, _OT],   # H7
], dtype=np.int8)


def ecm_lookup(brg_rel: np.ndarray, hdg_rel: np.ndarray):
    """상대방위/상대헤딩 -> (B섹터 1-8, H섹터 1-7, 조우유형 코드)."""
    bi = np.clip(np.searchsorted(BSEC, brg_rel % 360.0, side="right") - 1, 0, 7)
    hi = np.clip(np.searchsorted(HSEC, hdg_rel % 360.0, side="right") - 1, 0, 6)
    return (bi + 1).astype(np.int8), (hi + 1).astype(np.int8), ECM_TABLE[hi, bi]


def pair_slice(x, y, vx, vy, cog, radius_m):
    """한 격자 시각의 선박들 -> 반경 내 쌍의 인덱스와 지표.

    입력은 SHIP_CODE 사전순으로 정렬되어 있다고 가정 (i<j => code_i<code_j).
    """
    tree = cKDTree(np.column_stack([x, y]))
    pairs = tree.query_pairs(radius_m, output_type="ndarray")
    if len(pairs) == 0:
        return None
    i, j = pairs[:, 0], pairs[:, 1]

    dx, dy = x[j] - x[i], y[j] - y[i]
    dvx, dvy = vx[j] - vx[i], vy[j] - vy[i]

    rng = np.hypot(dx, dy)
    v2 = dvx * dvx + dvy * dvy
    rel_speed = np.sqrt(v2)

    # 내적 > 0 이면 이격, < 0 이면 접근
    dot = dx * dvx + dy * dvy
    with np.errstate(divide="ignore", invalid="ignore"):
        range_rate = np.where(rng > 0, dot / rng, 0.0)
        tcpa_s = np.where(v2 > 0, -dot / v2, 0.0)

    # 상대속도가 사실상 0이면 최근접점 = 현재
    slow = rel_speed < REL_SPEED_MIN
    tcpa_s = np.where(slow, 0.0, tcpa_s)

    # 이미 최근접점을 지났으면 현재 거리가 CPA
    approaching = tcpa_s > 0
    cx = dx + dvx * tcpa_s
    cy = dy + dvy * tcpa_s
    dcpa = np.where(approaching, np.hypot(cx, cy), rng)

    tcpa_raw = np.maximum(tcpa_s, 0.0) / 60.0
    tcpa = np.minimum(tcpa_raw, TCPA_CLIP_MIN)

    # 절대방위 (북 기준 시계방향)
    abrg = np.degrees(np.arctan2(dx, dy)) % 360.0
    ca, cb = cog[i], cog[j]
    brg_ab = (abrg - ca) % 360.0
    hdg_ab = (cb - ca) % 360.0
    brg_ba = (abrg + 180.0 - cb) % 360.0
    hdg_ba = (ca - cb) % 360.0

    bs_ab, hs_ab, e_ab = ecm_lookup(brg_ab, hdg_ab)
    bs_ba, hs_ba, e_ba = ecm_lookup(brg_ba, hdg_ba)

    return dict(
        i=i, j=j,
        rng_nm=rng / NM, dcpa_nm=dcpa / NM,
        tcpa_min=tcpa, tcpa_raw=tcpa_raw,
        range_rate=range_rate, rel_speed=rel_speed,
        tcpa_valid=~slow,
        brg_rel_ab=brg_ab, hdg_rel_ab=hdg_ab,
        brg_rel_ba=brg_ba, hdg_rel_ba=hdg_ba,
        bsec_ab=bs_ab, hsec_ab=hs_ab, ecm_ab=e_ab,
        bsec_ba=bs_ba, hsec_ba=hs_ba, ecm_ba=e_ba,
    )


SCHEMA = pa.schema([
    ("t", pa.timestamp("s")),
    ("ship_a", pa.string()), ("ship_b", pa.string()),
    ("rng_nm", pa.float32()), ("dcpa_nm", pa.float32()),
    ("tcpa_min", pa.float32()), ("tcpa_raw", pa.float32()),
    ("range_rate", pa.float32()), ("rel_speed", pa.float32()),
    ("tcpa_valid", pa.bool_()),
    ("brg_rel_ab", pa.float32()), ("hdg_rel_ab", pa.float32()),
    ("brg_rel_ba", pa.float32()), ("hdg_rel_ba", pa.float32()),
    ("bsec_ab", pa.int8()), ("hsec_ab", pa.int8()), ("ecm_ab", pa.int8()),
    ("bsec_ba", pa.int8()), ("hsec_ba", pa.int8()), ("ecm_ba", pa.int8()),
    ("interp_a", pa.bool_()), ("interp_b", pa.bool_()),
    ("gap_max", pa.int16()),
])


def process_day(df, radius_m: int):
    """하루치 격자행 -> 페어 테이블. df는 (ep, SHIP_CODE) 정렬 가정."""
    ep = df["ep"].to_numpy()
    code = df["SHIP_CODE"].to_numpy()
    x, y = df["x"].to_numpy(), df["y"].to_numpy()
    vx, vy = df["vx"].to_numpy(), df["vy"].to_numpy()
    cog = df["cog"].to_numpy()
    itp = df["is_interp"].to_numpy()
    gapb = df["gap_before"].to_numpy()
    gapa = df["gap_after"].to_numpy()
    gmax = np.maximum(gapb, gapa)

    bounds = np.flatnonzero(np.diff(ep)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(ep)]])

    cols: dict[str, list] = {}
    t_all, a_all, b_all, ia_all, ib_all, g_all = [], [], [], [], [], []

    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        r = pair_slice(x[s:e], y[s:e], vx[s:e], vy[s:e], cog[s:e], radius_m)
        if r is None:
            continue
        i, j = r.pop("i"), r.pop("j")
        n = len(i)
        t_all.append(np.full(n, ep[s], dtype=np.int64))
        a_all.append(code[s:e][i])
        b_all.append(code[s:e][j])
        ia_all.append(itp[s:e][i])
        ib_all.append(itp[s:e][j])
        g_all.append(np.maximum(gmax[s:e][i], gmax[s:e][j]))
        for k, v in r.items():
            cols.setdefault(k, []).append(v)

    if not t_all:
        return None

    out = {
        "t": pa.array(np.concatenate(t_all), type=pa.timestamp("s")),
        "ship_a": pa.array(np.concatenate(a_all)),
        "ship_b": pa.array(np.concatenate(b_all)),
    }
    for k in SCHEMA.names:
        if k in ("t", "ship_a", "ship_b", "interp_a", "interp_b", "gap_max"):
            continue
        out[k] = pa.array(np.concatenate(cols[k]), type=SCHEMA.field(k).type)
    out["interp_a"] = pa.array(np.concatenate(ia_all), type=pa.bool_())
    out["interp_b"] = pa.array(np.concatenate(ib_all), type=pa.bool_())
    out["gap_max"] = pa.array(np.concatenate(g_all), type=pa.int16())
    return pa.table([out[n] for n in SCHEMA.names], schema=SCHEMA)


def run_session(con, src: Path, out_dir: Path, a) -> dict | None:
    if not sorted(src.glob("*.parquet")):
        return None
    name = src.name
    path = str(src / "*.parquet")
    radius_m = int(a.radius * NM)
    t0 = time.time()

    days = con.sql(f"""
        SELECT DISTINCT CAST(t AS DATE) d FROM read_parquet('{path}')
        WHERE sog > {SOG_MOVING} AND cog IS NOT NULL ORDER BY d
    """).fetchall()

    dst = out_dir / name
    if not a.dry_run:
        dst.mkdir(parents=True, exist_ok=True)

    n_rows = n_slices = 0
    for (d,) in days:
        df = con.sql(f"""
            SELECT epoch(t)::BIGINT ep, SHIP_CODE, x, y, vx, vy, cog,
                   is_interp, gap_before, gap_after
            FROM read_parquet('{path}')
            WHERE CAST(t AS DATE) = DATE '{d}'
              AND sog > {SOG_MOVING} AND cog IS NOT NULL
            ORDER BY ep, SHIP_CODE
        """).df()
        if len(df) < 2:
            continue
        n_slices += df["ep"].nunique()
        tbl = process_day(df, radius_m)
        if tbl is None:
            continue
        n_rows += tbl.num_rows
        if not a.dry_run:
            pq.write_table(tbl, dst / f"{name}_{d:%Y%m%d}.parquet",
                           compression="zstd")

    sec = round(time.time() - t0, 1)
    print(f"\n{'=' * 72}\n  {name}   ({sec}s)\n{'=' * 72}")
    print(f"  일수 {len(days):>5}   격자시각 {n_slices:>10,}")
    print(f"  페어행 {n_rows:>12,}   (R={a.radius}nm, 무방향)")
    if n_slices:
        print(f"  시각당 평균 {n_rows / n_slices:.1f}쌍")
    return {"session": name, "rows": n_rows, "slices": n_slices, "sec": sec}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("sessions", nargs="*")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--in-dir", default=None, help="기본: <data-dir>/grid")
    p.add_argument("--out-dir", default=None, help="기본: <data-dir>/pairs")
    p.add_argument("--radius", type=float, default=RADIUS_NM, help="nm")
    p.add_argument("--memory", default="8GB")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    data_dir = Path(a.data_dir)
    in_dir = Path(a.in_dir) if a.in_dir else data_dir / "grid"
    out_dir = Path(a.out_dir) if a.out_dir else data_dir / "pairs"
    if not in_dir.exists():
        print(f"[error] {in_dir} 없음. normalize 먼저 실행하세요.", file=sys.stderr)
        return 1

    targets = ([in_dir / s for s in a.sessions] if a.sessions
               else sorted(d for d in in_dir.iterdir() if d.is_dir()))

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{a.memory}'")
    con.execute("SET preserve_insertion_order=false")

    tot = 0
    for t in targets:
        if not t.exists():
            print(f"[skip] {t} 없음", file=sys.stderr)
            continue
        try:
            r = run_session(con, t, out_dir, a)
            if r:
                tot += r["rows"]
        except Exception as e:  # noqa: BLE001
            print(f"[error] {t.name}: {e}", file=sys.stderr)

    if tot:
        print(f"\n{'=' * 72}\n  합계 {tot:,}행\n{'=' * 72}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
