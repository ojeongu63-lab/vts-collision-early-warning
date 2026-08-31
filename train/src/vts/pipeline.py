"""원본 세션 parquet 를 라벨(사후 정답)까지 한 번에 — 전처리 체인 오케스트레이터.

새 세션을 평가 콘솔의 사후 검토에 올리는 데 필요한 여섯 단계를 순서대로 실행합니다:

    preprocess → normalize → dedup → pairing(8nm) → sessionize(6nm·180s·120s) → label

각 단계는 독립 CLI(``python -m vts.<단계>``)를 그 단계의 기본값(= 운용값)으로 부르고,
실패하면 그 자리에서 멈춥니다(뒤 단계는 실행하지 않음). 끝나면 평가 콘솔의 그 세션
캐시(``reports/stream_console/cache/<세션>``, ``scenarios/<세션>.json``)를 지워,
서버 재기동만으로 사후 검토가 켜지게 합니다.

사용법
    python -m vts.pipeline session_16                 # data/session_16/*.parquet → 라벨까지
    python -m vts.pipeline session_16 --from label    # 전처리 산출물이 이미 있으면 라벨만
    python -m vts.pipeline session_16 --memory 24GB --threads 24

운용 화면(실시간 모드)만 필요하면 이 체인은 필요 없습니다 — ``vts.stream`` 은 원본을
직접 읽습니다(docs/8-streaming.md).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGES = ["preprocess", "normalize", "dedup", "pairing", "sessionize", "label"]
THREADED = {"preprocess", "normalize"}   # --threads 를 받는 단계


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sessions", nargs="+", help="세션 폴더 이름 (원본 data/<세션>/*.parquet)")
    p.add_argument("--from", dest="start", default="preprocess", choices=STAGES,
                   help="이 단계부터 실행 (앞 단계 산출물이 이미 있을 때 — 기존 세션은 --from label)")
    p.add_argument("--memory", default=None, help="각 단계 DuckDB 메모리 (기본: 단계별 8GB)")
    p.add_argument("--threads", type=int, default=None, help="preprocess·normalize 스레드 (기본: 자동)")
    a = p.parse_args()

    if a.start == "preprocess":
        for s in a.sessions:
            if not list((ROOT / "data" / s).glob("*.parquet")):
                sys.exit(f"[error] 원본이 없습니다: data/{s}/*.parquet")

    todo = STAGES[STAGES.index(a.start):]
    print(f"세션 {', '.join(a.sessions)} — 단계 {' → '.join(todo)}")
    t0 = time.time()
    for st in todo:
        cmd = [sys.executable, "-m", f"vts.{st}", *a.sessions]
        if a.memory:
            cmd += ["--memory", a.memory]
        if a.threads is not None and st in THREADED:
            cmd += ["--threads", str(a.threads)]
        print(f"\n───── {st} ─────", flush=True)
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"[error] {st} 실패 (exit {r.returncode}) — 여기서 멈춤, 뒤 단계는 실행 안 함")

    # 라벨이 새로 생겼으니 콘솔의 그 세션 캐시를 지움 — 재기동 때 사후 검토(라벨 겹침·사례·성적)가 켜짐
    for s in a.sessions:
        for pth in (ROOT / "reports/stream_console/cache" / s,
                    ROOT / "reports/stream_console/scenarios" / f"{s}.json"):
            if pth.exists():
                shutil.rmtree(pth) if pth.is_dir() else pth.unlink()
                print(f"콘솔 캐시 삭제: {pth.relative_to(ROOT)}")
    print(f"\n완료 ({time.time() - t0:.0f}s) — 라벨: data/labels_actual/<세션>")
    print("콘솔에서 사후 검토를 보려면 서버 재시작:  python reports/stream_console/server.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
