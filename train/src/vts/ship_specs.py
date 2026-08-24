"""세션 항적에 등장하는 선박의 통합 제원 테이블.

항적의 SHIP_CODE 는 두 체계가 섞여 있습니다. session_1~10 은 8자리로
매핑 테이블 v1.7 에, session_11~15 는 9자리로 v2.1 에 대응하며 코드 자체는
양쪽 모두 100% 매칭됩니다(미매칭 0건). 문제는 값 결측입니다.

v2.1 은 총톤수의 60% 가량이 비어 있는데, MMSI 해시가 두 버전에서 동일하게
유지되므로(v1.7 의 3,826개 중 3,818개가 v2.1 에도 존재) 이를 키로 반대편
버전의 값을 끌어와 메웁니다. 세션 11~15 선박 503척 중 225척이 세션 1~10 에도
등장하는 같은 배라, 총톤수 결측이 약 60% -> 32% 로 줄어듭니다.

수치 컬럼의 결측은 원본에서 NaN 이 아니라 0 으로 저장되어 있습니다. 그대로
두면 "총톤수 0톤" 이 실측값처럼 계산에 섞이므로 NULL 로 바꿉니다. 깊이는
보완 후에도 절반 이상이 비어 실사용이 어려워 아예 싣지 않습니다.

선종은 결측이 1% 미만이라 보완할 실익이 없고, 두 버전의 분류 체계가 같다는
보장도 없어 자기 버전 값만 씁니다.

출력
    data/static/ship_specs.parquet

사용법
    python -m vts.ship_specs
    python -m vts.ship_specs --csv
    python -m vts.ship_specs --dry-run       # 저장 없이 리포트만
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "ship_mmsi"     # 원천 xlsx. --src-dir 로 바꿀 수 있습니다

# 세션 -> 매핑 테이블 버전. 코드 자릿수와 1:1 로 대응합니다.
V17_SESSIONS = range(1, 11)   # 8자리 코드
V21_SESSIONS = range(11, 16)  # 9자리 코드

XLSX = {"1.7": "매핑 테이블_ver_1.7.xlsx", "2.1": "매핑 테이블_ver_2.1.xlsx"}
SHEET = "매핑 테이블"

NUM = ["gt", "loa", "beam"]
COLS = ["선박코드", "MRN", "MMSI", "총톤수", "길이", "너비", "깊이", "선종"]


def read_mapping(path: Path) -> pd.DataFrame:
    """매핑 테이블 xlsx -> DataFrame. 헤더는 2행, 데이터는 B 열부터입니다."""
    df = pd.read_excel(path, sheet_name=SHEET, header=1, usecols="B:I", names=COLS)
    out = pd.DataFrame({
        "code": df["선박코드"].astype("string"),
        "mmsi": df["MMSI"].astype("string"),
        "mrn": df["MRN"].astype("string"),
        "ship_type": df["선종"].astype("string"),
    })
    # 0 = 결측. 음수는 없지만 같이 걸러 둡니다.
    for dst, src in zip(NUM, ["총톤수", "길이", "너비"]):
        v = pd.to_numeric(df[src], errors="coerce")
        out[dst] = v.where(v > 0)
    return out


def scan_sessions(data_dir: Path) -> pd.DataFrame:
    """세션 항적 -> 코드별 (등장 세션, 행 수)."""
    import duckdb

    con = duckdb.connect()
    parts = []
    for i in [*V17_SESSIONS, *V21_SESSIONS]:
        files = sorted(glob.glob(str(data_dir / f"session_{i}" / "*.parquet")))
        if not files:
            print(f"[warn] session_{i} 항적 없음 — 건너뜁니다", file=sys.stderr)
            continue
        d = con.execute(
            f"SELECT SHIP_CODE code, COUNT(*) n FROM read_parquet({files}) GROUP BY 1"
        ).df()
        d["session"] = i
        parts.append(d)
    if not parts:
        raise SystemExit("[error] 세션 항적을 하나도 찾지 못했습니다")

    act = pd.concat(parts, ignore_index=True)
    g = act.sort_values("session").groupby("code")
    return pd.DataFrame({
        "sessions": g["session"].apply(lambda s: ",".join(map(str, s.unique()))),
        "n_rows": g["n"].sum(),
    }).reset_index()


def fill_by_mmsi(df: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """결측 수치를 동일 MMSI 의 반대편 버전 값으로 메우고 출처를 남깁니다.

    MMSI 는 각 버전 안에서 고유하므로(중복 그룹 0) 1:1 조회가 보장됩니다.
    MMSI 자체가 없는 선박은 조회할 방법이 없어 결측으로 남습니다.
    """
    src_tbl = other.dropna(subset=["mmsi"]).set_index("mmsi")[NUM]
    alt = df[["mmsi"]].join(src_tbl, on="mmsi")

    for c in NUM:
        have = df[c].notna()
        filled = have | alt[c].notna()
        df[f"{c}_src"] = pd.Series(pd.NA, index=df.index, dtype="string").mask(
            filled, "mmsi").mask(have, "own")
        df[c] = df[c].fillna(alt[c])
    return df


def build(data_dir: Path, src_dir: Path) -> pd.DataFrame:
    """매핑 테이블 + 세션 항적 -> 통합 제원 테이블."""
    maps = {v: read_mapping(src_dir / f) for v, f in XLSX.items()}
    act = scan_sessions(data_dir)

    # 코드 자릿수로 버전을 가릅니다. 두 체계는 서로 겹치지 않습니다.
    lens = {"1.7": 8, "2.1": 9}
    parts = []
    for ver, other in (("1.7", "2.1"), ("2.1", "1.7")):
        a = act[act["code"].str.len() == lens[ver]]
        d = a.merge(maps[ver], on="code", how="left")
        miss = d["mmsi"].isna().sum()
        if miss:
            print(f"[warn] v{ver}: 매핑에 없는 코드 {miss}개", file=sys.stderr)
        d.insert(1, "code_ver", ver)
        parts.append(fill_by_mmsi(d, maps[other]))

    out = pd.concat(parts, ignore_index=True)
    out = out.rename(columns={"code": "ship_code"})
    # 길이가 곧 사용 가능 여부입니다. SV10 충돌위험도(Ds=3L, Ts=7.85L/SOG)가
    # 쓰는 제원은 길이뿐이고, 길이 결측은 예외 없이 N* 코드 선박입니다.
    out["usable"] = out["loa"].notna()
    return out[["ship_code", "code_ver", "sessions", "n_rows", "mmsi", "mrn",
                "ship_type", "gt", "gt_src", "loa", "loa_src", "beam", "beam_src",
                "usable"]]


def report(t: pd.DataFrame) -> None:
    w = 76
    print(f"\n{'=' * w}\n  통합 제원 테이블\n{'=' * w}")
    print(f"  {len(t):,}행   고유 MMSI {t.mmsi.nunique():,}   "
          f"AIS 행 {t.n_rows.sum():,}")
    for ver, d in t.groupby("code_ver"):
        print(f"    v{ver}  {len(d):>4}척  {d.n_rows.sum():>13,}행")

    print("\n  결측률 % — 선박 단위 / AIS 행 가중")
    print(f"    {'컬럼':<10} {'v1.7 척':>8} {'v1.7 행':>8} {'v2.1 척':>8} {'v2.1 행':>8}")
    for c in [*NUM, "ship_type", "mmsi"]:
        cells = []
        for ver in ("1.7", "2.1"):
            d = t[t.code_ver == ver]
            m = d[c].isna()
            cells += [100 * m.mean(), 100 * (m * d.n_rows).sum() / d.n_rows.sum()]
        print(f"    {c:<10} " + " ".join(f"{v:>8.1f}" for v in cells))

    print("\n  출처 분포 (선박수 / AIS 행 비중)")
    for c in NUM:
        print(f"    {c}")
        for ver in ("1.7", "2.1"):
            d = t[t.code_ver == ver]
            tot = d.n_rows.sum()
            bits = []
            for tag in ("own", "mmsi"):
                s = d[d[f"{c}_src"] == tag]
                if len(s):
                    bits.append(f"{tag} {len(s)}척 {100 * s.n_rows.sum() / tot:.1f}%")
            n_na = d[f"{c}_src"].isna().sum()
            if n_na:
                na = d[d[f"{c}_src"].isna()]
                bits.append(f"결측 {n_na}척 {100 * na.n_rows.sum() / tot:.1f}%")
            print(f"      v{ver}: " + "  |  ".join(bits))

    core = t[NUM].notna().all(axis=1) & t.ship_type.notna()
    print("\n  총톤수+길이+너비+선종 모두 유효")
    for ver in ("1.7", "2.1"):
        m = t.code_ver == ver
        d, ok = t[m], core[m]
        print(f"    v{ver}  선박 {100 * ok.mean():>5.1f}%   "
              f"행 {100 * (ok * d.n_rows).sum() / d.n_rows.sum():>5.1f}%")

    print("\n  usable (길이 보유 = SV10 위험도 산출 가능)")
    for ver in ("1.7", "2.1"):
        d = t[t.code_ver == ver]
        u = d.usable
        print(f"    v{ver}  {int(u.sum()):>4}/{len(d)}척 ({100 * u.mean():>5.1f}%)   "
              f"행 {100 * (u * d.n_rows).sum() / d.n_rows.sum():>5.1f}%")
    bad = t[~t.usable]
    print(f"    제외 {len(bad)}척 — 전부 N* 코드: "
          f"{bad.ship_code.str[0].eq('N').all()}  "
          f"({', '.join(f'{k} {v}' for k, v in bad.ship_code.str[:2].value_counts().items())})")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--src-dir", default=str(SRC_DIR), help="매핑 테이블 xlsx 위치")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--out", default=None,
                   help="기본: <data-dir>/static/ship_specs.parquet")
    p.add_argument("--csv", action="store_true", help="csv 도 함께 저장")
    p.add_argument("--dry-run", action="store_true", help="저장 없이 리포트만")
    a = p.parse_args()

    src_dir = Path(a.src_dir).expanduser()
    for f in XLSX.values():
        if not (src_dir / f).exists():
            print(f"[error] {src_dir / f} 없음", file=sys.stderr)
            return 1

    data_dir = Path(a.data_dir)
    t = build(data_dir, src_dir)

    if not a.dry_run:
        out = Path(a.out) if a.out else data_dir / "static" / "ship_specs.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        t.to_parquet(out, index=False, compression="zstd")
        print(f"저장: {out}  ({len(t):,}행)")
        if a.csv:
            # utf-8-sig — 엑셀에서 한글 선종이 깨지지 않도록
            csv = out.with_suffix(".csv")
            t.to_csv(csv, index=False, encoding="utf-8-sig")
            print(f"저장: {csv}")

    report(t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
