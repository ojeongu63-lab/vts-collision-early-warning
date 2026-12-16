"""케이스 스터디 빌드 — portfolio.html(본문)에 공통 CSS/JS · 사례 데이터 · 곡선 데이터 · 화면 캡처를 넣어
파일 하나짜리 index.html 로 만듭니다. 외부 폰트·라이브러리 없이 오프라인에서 열립니다(GitHub Pages 가 이 파일을 띄움).

    uv run --no-project --with pillow python docs/case-study/build.py     # 저장소 루트에서

수정은 portfolio.html(본문) · common.css / common.js(공통)에서 하고 이 스크립트로 다시 조립합니다.
  - 사례 데이터 case.json 은 extract_case.py 가 만듭니다(기관 데이터인 판정 표·라벨이 있어야 함, 익명화해서 씀).
  - 곡선 데이터는 train/reports/lgbm_vs_tcn_actual/sweep_w_eval_*.txt 에서 읽습니다.
  - 캡처를 새로 뜨려면 평가 콘솔(train/reports/stream_console/server.py, :8766)을 띄우고 시연 모드로:
      google-chrome --headless=new --disable-gpu --no-sandbox --hide-scrollbars --user-data-dir=<빈 폴더> \\
        --window-size=1600,1000 --virtual-time-budget=25000 \\
        --screenshot=docs/case-study/shot_live.png "http://127.0.0.1:8766/#s=<세션>&ep=<epoch 초>&live=1&demo=1"
    시연 모드(demo=1)는 선박 코드를 S001 같은 별칭으로, 날짜를 숨겨서 그립니다. 찍은 뒤 눈으로 확인합니다.
    캡처 위 번호 위치는 portfolio.html 의 data-pins(가로·세로 %)입니다.
"""
import base64
import io
import json
import pathlib
import re

from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC, OUT = HERE / "portfolio.html", HERE / "index.html"
IMGS = {"__IMG_LIVE__": "shot_live.png"}

# 운용점(무릎 임계)과 CV — train/reports/actual/evaluate_tcn_B_actual_op_knee.txt · train/reports/lgbm_vs_tcn_actual/threshold_*_knee.txt
OP = {"tcn": (8.62, 14.8, 0.33), "lgbm": (5.49, 25.0, 0.35)}
CV = (9.17, 29.04)


def sweep(name):
    """W 임계 스윕 표 → [[Warning 오경보/h, 누락 %, w, 운용점 여부]] (Warning 오경보 오름차순)."""
    txt = (ROOT / f"train/reports/lgbm_vs_tcn_actual/sweep_w_eval_{name}_B_actual.txt").read_text(encoding="utf-8")
    pts = []
    for line in txt.splitlines():
        m = re.match(r"\s*([\d.]+)\s+[\d.]+\s*\|[^|]+\|\s*(.+?)\|\s*(.+)$", line)
        if not m:
            continue
        mid, right = m.group(2).split(), m.group(3).split()
        pts.append([float(right[2]), float(mid[3].rstrip("%")), float(m.group(1)), False])
    op = OP[name]
    pts.append([op[0], op[1], op[2], True])
    return sorted(pts, key=lambda p: p[0])


def img_uri(path):
    im = Image.open(path).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=82, method=6)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode(), buf.tell()


def main():
    html = SRC.read_text(encoding="utf-8")
    html = html.replace("/*__COMMON_CSS__*/", (HERE / "common.css").read_text(encoding="utf-8"))
    html = html.replace("/*__COMMON_JS__*/", (HERE / "common.js").read_text(encoding="utf-8"))
    html = html.replace("__CASE_JSON__", (HERE / "case.json").read_text(encoding="utf-8").strip())
    sw = json.dumps({"tcn": sweep("tcn"), "lgbm": sweep("lgbm"), "cv": list(CV), "op": list(OP["tcn"][:2]),
                     "op_lgbm": list(OP["lgbm"][:2])}, separators=(",", ":"))
    html = html.replace("__SWEEP_JSON__", sw)
    for key, name in IMGS.items():
        uri, n = img_uri(HERE / name)
        html = html.replace(key, uri)
        print(f"  {name} → webp {n / 1024:.0f}KB")
    left = re.findall(r"__[A-Z_]+__", html)
    assert not left, f"채워지지 않은 자리 {set(left)}"
    OUT.write_text(html, encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f}KB)")


if __name__ == "__main__":
    main()
