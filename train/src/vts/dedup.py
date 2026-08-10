"""VTS 중복 트랙 제거 — 동일 항적에 부여된 복수 SHIP_CODE 정리.

같은 물표에 두 개 이상의 ID가 붙으면 두 가지 오염이 생깁니다.
    1. 그 ID들끼리 거리 0의 가짜 조우가 생성됨
    2. 더 심각하게, 다른 모든 선박과의 조우가 중복 계산됨

판정은 좌표 완전 일치로 합니다. 서로 다른 물표가 독립 관측되어
보간까지 거친 결과가 소수점 15자리까지 일치할 확률은 사실상 0이므로,
오탐 위험이 거의 없습니다.

실측(session_12)에서 overlap_ratio 는 1.0 아니면 0.007 이하로 갈렸습니다.
중간값이 없어 임계값 선택이 결과를 바꾸지 않습니다.

사용법
    python -m vts.dedup --report-only          # 판정만, 쓰기 없음
    python -m vts.dedup                        # grid 를 정제본으로 교체
    python -m vts.dedup session_12 --min-ratio 0.9
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]

MIN_RATIO = 0.90    # 겹침 비율. 실측상 1.0 / 0.007 로 갈려 임계 민감도 없음
MIN_FRAMES = 360    # 최소 일치 프레임(10초 격자 기준 1시간)


def find_duplicates(con, path: str, a) -> list[dict]:
    """좌표 완전 일치 기준으로 중복 후보 쌍 산출."""
    return con.sql(f"""
        WITH grp AS (
            SELECT list_sort(list(SHIP_CODE)) AS codes
            FROM read_parquet('{path}')
            GROUP BY t, lat, lon
            HAVING COUNT(*) > 1
        ),
        prs AS (
            SELECT codes[i] AS ca, codes[j] AS cb
            FROM grp,
                 generate_series(1, len(codes)) AS s1(i),
                 generate_series(1, len(codes)) AS s2(j)
            WHERE i < j
        ),
        agg AS (
            SELECT ca, cb, COUNT(*) AS n_same FROM prs GROUP BY 1, 2
        ),
        cnt AS (
            SELECT SHIP_CODE, COUNT(*) AS n FROM read_parquet('{path}') GROUP BY 1
        )
        SELECT g.ca, g.cb, g.n_same,
               ROUND(1.0 * g.n_same / LEAST(x.n, y.n), 4) AS ratio,
               x.n AS n_a, y.n AS n_b
        FROM agg g
        JOIN cnt x ON x.SHIP_CODE = g.ca
        JOIN cnt y ON y.SHIP_CODE = g.cb
        WHERE g.n_same >= {a.min_frames}
          AND 1.0 * g.n_same / LEAST(x.n, y.n) >= {a.min_ratio}
        ORDER BY g.n_same DESC
    """).df().to_dict("records")


def resolve_keepers(pairs: list[dict]) -> tuple[dict, set]:
    """중복 그룹을 묶어 대표 1개만 남김 (A=B, B=C 이면 A만 유지).

    대표는 사전순 최소값으로 고정 — 재실행해도 같은 결과가 나오도록.
    """
    parent: dict[str, str] = {}

    def find(v: str) -> str:
        parent.setdefault(v, v)
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for p in pairs:
        ra, rb = find(p["ca"]), find(p["cb"])
        if ra != rb:
            lo, hi = sorted([ra, rb])
            parent[hi] = lo

    members: dict[str, list[str]] = {}
    for v in list(parent):
        members.setdefault(find(v), []).append(v)

    drop = {v for root, ms in members.items() for v in ms if v != root}
    groups = {r: sorted(ms) for r, ms in members.items() if len(ms) > 1}
    return groups, drop


def run_session(con, src: Path, out_dir: Path, a) -> dict | None:
    if not sorted(src.glob("*.parquet")):
        return None
    name = src.name
    path = str(src / "*.parquet")
    t0 = time.time()

    pairs = find_duplicates(con, path, a)
    groups, drop = resolve_keepers(pairs)

    n_all, n_ships = con.sql(
        f"SELECT COUNT(*), COUNT(DISTINCT SHIP_CODE) FROM read_parquet('{path}')"
    ).fetchone()

    print(f"\n{'=' * 72}\n  {name}\n{'=' * 72}")
    print(f"  선박 {n_ships}척 / 격자행 {n_all:,}")
    if not pairs:
        print("  중복 없음")
        return {"session": name, "dropped": [], "pairs": []}
        
    for p in pairs:
        print(f"  {p['ca']} = {p['cb']}   일치 {p['n_same']:,} "
              f"({p['ratio']:.4f})   {p['n_same'] * 10 / 3600:.1f}h")
    print(f"  -> 제거 {len(drop)}척: {', '.join(sorted(drop))}")

    if not a.report_only:
        dst = out_dir / name
        dst.mkdir(parents=True, exist_ok=True)
        lst = ", ".join(f"'{c}'" for c in sorted(drop))
        tmp = dst / f"{name}_grid.tmp.parquet"
        con.execute(f"""
            COPY (SELECT * FROM read_parquet('{path}')
                  WHERE SHIP_CODE NOT IN ({lst}))
            TO '{tmp}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        final = dst / f"{name}_grid.parquet"
        for old in dst.glob("*.parquet"):
            if old != tmp:
                old.unlink()
        tmp.rename(final)
        left = con.sql(f"SELECT COUNT(*) FROM read_parquet('{final}')").fetchone()[0]
        print(f"  격자행 {n_all:,} -> {left:,}  ({(n_all - left) / n_all * 100:.2f}% 제거)")

    return {"session": name, "dropped": sorted(drop),
            "groups": {k: v for k, v in groups.items()},
            "pairs": [{k: (float(v) if hasattr(v, "item") else v)
                       for k, v in p.items()} for p in pairs],
            "sec": round(time.time() - t0, 1)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("sessions", nargs="*")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--in-dir", default=None, help="기본: <data-dir>/grid")
    p.add_argument("--out-dir", default=None, help="기본: 입력과 동일(제자리 교체)")
    p.add_argument("--min-ratio", type=float, default=MIN_RATIO)
    p.add_argument("--min-frames", type=int, default=MIN_FRAMES)
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--report", default=None, help="판정 결과 JSON 경로")
    p.add_argument("--memory", default="8GB")
    a = p.parse_args()

    data_dir = Path(a.data_dir)
    in_dir = Path(a.in_dir) if a.in_dir else data_dir / "grid"
    out_dir = Path(a.out_dir) if a.out_dir else in_dir
    if not in_dir.exists():
        print(f"[error] {in_dir} 없음. normalize 먼저 실행하세요.", file=sys.stderr)
        return 1

    targets = ([in_dir / s for s in a.sessions] if a.sessions
               else sorted(d for d in in_dir.iterdir() if d.is_dir()))

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{a.memory}'")
    con.execute("SET preserve_insertion_order=false")

    out = []
    for t in targets:
        if not t.exists():
            print(f"[skip] {t} 없음", file=sys.stderr)
            continue
        try:
            r = run_session(con, t, out_dir, a)
            if r:
                out.append(r)
        except Exception as e:  # noqa: BLE001
            print(f"[error] {t.name}: {e}", file=sys.stderr)

    total = sum(len(r.get("dropped", [])) for r in out)
    print(f"\n{'=' * 72}\n  합계 제거 {total}척"
          f"{'  (report-only)' if a.report_only else ''}\n{'=' * 72}")

    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(out, ensure_ascii=False, indent=2))
        print(f"저장: {a.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
