"""최종 보고서 빌드 — report_template.html 의 이미지 자리에 캡처(base64)를 넣어 단일 HTML 로.

수정은 report_template.html 에서 하고, 이 스크립트로 재조립합니다.
    python reports/final_report/build.py
캡처를 새로 뜨려면 (콘솔 서버 :8766 / :8765 가 떠 있어야 함):
    google-chrome --headless=new --disable-gpu --no-sandbox --hide-scrollbars \
      --window-size=1600,1000 --virtual-time-budget=25000 \
      --screenshot=reports/final_report/shot_live.png "http://127.0.0.1:8766/#s=<세션>&ep=<epoch 초>&live=1"
    (shot_case.png: "...#s=session_4&case=event" · shot_label.png: "http://127.0.0.1:8765/")
"""
import base64
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
IMGS = {
    "__IMG_LIVE__": HERE / "shot_live.png",
    "__IMG_CASE__": HERE / "shot_case.png",
    "__IMG_LABEL__": HERE / "shot_label.png",
}

html = (HERE / "report_template.html").read_text(encoding="utf-8")
for key, path in IMGS.items():
    assert key in html, f"플레이스홀더 없음: {key}"
    uri = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    html = html.replace(key, uri)
    print(f"  {key} <- {path.name} ({path.stat().st_size / 1024:.0f}KB)")

out = HERE / "vts_final_report.html"
out.write_text(html, encoding="utf-8")
print(f"\n{out} ({out.stat().st_size / 1024 / 1024:.2f}MB)")
