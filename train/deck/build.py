"""6파트 통합 발표자료 조립 — docs/1~6.md 를 기반으로 PPTX 생성.

사용법
    .venv/bin/python deck/build.py
    출력: deck/vts-report.pptx
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "deck" / "fig"
OUT = ROOT / "deck" / "vts-report.pptx"

# ---- 팔레트 -------------------------------------------------------------
NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x25, 0x63, 0xEB)
GRAY = RGBColor(0x64, 0x74, 0x8B)
LGRAY = RGBColor(0xE2, 0xE8, 0xF0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xDC, 0x26, 0x26)
GREEN = RGBColor(0x16, 0xA3, 0x4A)
BG = RGBColor(0xF8, 0xFA, 0xFC)

FONT = "맑은 고딕"

EMU_PER_IN = 914400
SLIDE_W, SLIDE_H = 13.333, 7.5

prs = Presentation()
prs.slide_width = Emu(int(SLIDE_W * EMU_PER_IN))
prs.slide_height = Emu(int(SLIDE_H * EMU_PER_IN))
BLANK = prs.slide_layouts[6]


def _set_font(run, size, color=NAVY, bold=False, name=FONT):
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.name = name


def add_bg(slide, color=BG):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def add_textbox(slide, x, y, w, h, text, size=16, color=NAVY, bold=False,
                align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.15):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        _set_font(r, size, color, bold)
    return box


def add_bullets(slide, x, y, w, h, items, size=16, color=NAVY, bullet_color=BLUE,
                gap=6, bold_first=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.2
        if not item.strip():
            p.space_after = Pt(gap // 2)
            r = p.add_run(); r.text = " "
            _set_font(r, size * 0.5, color)
            continue
        p.space_after = Pt(gap)
        indent = item.startswith("  ")
        txt = item.strip()
        r = p.add_run()
        r.text = ("   •  " if indent else "▸  ") + txt
        _set_font(r, size - (2 if indent else 0), color if not indent else GRAY,
                  bold=(bold_first and i == 0 and not indent))
    return box


def fit_image(path: Path, max_w: float, max_h: float) -> tuple[float, float]:
    with Image.open(path) as im:
        iw, ih = im.size
    ar = iw / ih
    w, h = max_w, max_w / ar
    if h > max_h:
        h = max_h
        w = max_h * ar
    return w, h


def add_kicker(slide, text, y=0.35):
    add_textbox(slide, 0.6, y, 8, 0.4, text, size=13, color=BLUE, bold=True)


# ---- 슬라이드 템플릿 ------------------------------------------------------

def title_slide(main, sub, footer=""):
    s = prs.slides.add_slide(BLANK)
    add_bg(s, NAVY)
    add_textbox(s, 1.0, 2.7, 11.3, 1.6, main, size=40, color=WHITE, bold=True)
    add_textbox(s, 1.0, 4.05, 11.3, 0.9, sub, size=18, color=RGBColor(0x93, 0xC5, 0xFD))
    if footer:
        add_textbox(s, 1.0, 6.6, 11.3, 0.5, footer, size=12, color=GRAY)
    return s


def section_slide(num, title, bullets, accent=BLUE):
    s = prs.slides.add_slide(BLANK)
    add_bg(s, WHITE)
    bar = s.shapes.add_shape(1, Inches(0), Inches(0), Inches(0.18), Inches(SLIDE_H))
    bar.fill.solid(); bar.fill.fore_color.rgb = accent; bar.line.fill.background()
    add_textbox(s, 0.75, 0.65, 2, 1.0, f"PART {num}", size=16, color=accent, bold=True)
    add_textbox(s, 0.75, 1.15, 11.5, 1.3, title, size=32, color=NAVY, bold=True)
    add_bullets(s, 0.85, 2.7, 11.3, 4.3, bullets, size=17)
    return s


def image_slide(kicker, title, img_name, note=None, title_size=22):
    s = prs.slides.add_slide(BLANK)
    add_bg(s, WHITE)
    add_kicker(s, kicker)
    add_textbox(s, 0.6, 0.72, 12.1, 0.7, title, size=title_size, color=NAVY, bold=True)
    top = 1.55
    avail_h = 5.55 if not note else 5.0
    path = FIG / img_name
    w, h = fit_image(path, 12.1, avail_h)
    left = (SLIDE_W - w) / 2
    s.shapes.add_picture(str(path), Inches(left), Inches(top), Inches(w), Inches(h))
    if note:
        add_textbox(s, 0.8, top + avail_h + 0.15, 11.7, 0.7, note, size=12,
                   color=GRAY, align=PP_ALIGN.CENTER)
    return s


def table_slide(kicker, title, headers, rows, col_w=None, note=None, size=13):
    s = prs.slides.add_slide(BLANK)
    add_bg(s, WHITE)
    add_kicker(s, kicker)
    add_textbox(s, 0.6, 0.72, 12.1, 0.7, title, size=22, color=NAVY, bold=True)
    n_r, n_c = len(rows) + 1, len(headers)
    x, y, w = 0.7, 1.7, 12.0
    row_h_in = 0.85 if size >= 13 else 0.68
    h = row_h_in * n_r
    gt = s.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(w), Inches(h)).table
    for r in gt.rows:
        r.height = Inches(row_h_in)
    if col_w:
        total = sum(col_w)
        for i, cw in enumerate(col_w):
            gt.columns[i].width = Inches(w * cw / total)
    for j, htext in enumerate(headers):
        cell = gt.cell(0, j)
        cell.text = htext
        cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
        cell.margin_top = cell.margin_bottom = Pt(2)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        _set_font(p.runs[0], size, WHITE, bold=True)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = gt.cell(i, j)
            cell.text = str(val)
            cell.fill.solid()
            cell.fill.fore_color.rgb = BG if i % 2 == 0 else WHITE
            cell.margin_top = cell.margin_bottom = Pt(2)
            cell.margin_left = Pt(10)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            _set_font(p.runs[0], size, NAVY, bold=(j == 0))
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    if note:
        add_textbox(s, 0.7, y + h + 0.25, 11.9, 0.9, note, size=12, color=GRAY)
    return s


# =====================================================================
# 0. 표지
# =====================================================================
title_slide(
    "부산항 VTS 충돌위험 예측",
    "AIS 항적 2억 7천만 행 → 근접상황 예측 모델   —   문제와 데이터부터 결과·한계까지",
    "내부 검토용 초안 — docs/1-data.md ~ 6-results.md 기반",
)

# =====================================================================
# PART 1 — 문제와 데이터
# =====================================================================
section_slide(1, "문제와 데이터", [
    "두 선박의 최근 10분 항적으로 근접상황 진입까지 남은 시간(τ)을 예측한다",
    "IALA G1110 4등급(평시/Warning/Alarm/Emergency)으로 관제 화면에 표시",
    "  ",
    "판단 기준은 등속직진(CV) — ARPA·ECDIS 가 지금 하는 계산",
    "  등속에서 TCPA 는 산수, DCPA 는 기동해야만 변한다",
    "  → 모델의 가치 = \"기동을 얼마나 미리 읽어냈는가\"",
])

s = prs.slides.add_slide(BLANK)
add_bg(s, WHITE)
add_kicker(s, "PART 1 · 데이터")
add_textbox(s, 0.6, 0.72, 12.1, 0.7, "원본 데이터와 파이프라인", size=22, color=NAVY, bold=True)
add_textbox(s, 0.7, 1.6, 5.6, 3.5,
           "272,821,126행\n838척\n2024-01-04 ~ 10-25\n세션 15개",
           size=20, color=NAVY, bold=True, line_spacing=1.6)
add_bullets(s, 0.7, 4.2, 5.7, 2.6, [
    "선박마다 관측 시각이 제각각 → 공통 격자 필요",
    "10초 격자 → 반경 8해리 페어링 → 6해리 조우 세션화",
    "→ 라벨 부여 → 학습 시퀀스 (N, 60, 20)",
], size=14)
N_ROWS = 6
tbl = s.shapes.add_table(N_ROWS + 1, 3, Inches(6.7), Inches(1.6), Inches(6.0), Inches(4.2)).table
tbl.columns[0].width = Inches(2.7); tbl.columns[1].width = Inches(1.9); tbl.columns[2].width = Inches(1.4)
row_h = Inches(4.2 / (N_ROWS + 1))
for r in tbl.rows:
    r.height = row_h
hdr = ["단계", "남는 행", "비율"]
for j, htext in enumerate(hdr):
    c = tbl.cell(0, j); c.text = htext
    c.fill.solid(); c.fill.fore_color.rgb = NAVY
    c.vertical_anchor = MSO_ANCHOR.MIDDLE
    c.margin_top = c.margin_bottom = Pt(2)
    _set_font(c.text_frame.paragraphs[0].runs[0], 12, WHITE, True)
rows = [("원본", "272,821,126", "100%"), ("정제", "272,821,126", "100%"),
        ("10초 격자", "141,586,570", "51.9%"), ("조우 후보 쌍", "70,480,072", "25.8%"),
        ("조우 세션 프레임", "48,228,670", "17.7%"), ("학습 샘플", "4,512,960", "1.65%")]
for i, (a, b, c_) in enumerate(rows, start=1):
    for j, val in enumerate([a, b, c_]):
        c = tbl.cell(i, j); c.text = val
        c.fill.solid(); c.fill.fore_color.rgb = BLUE if i == len(rows) else (BG if i % 2 == 0 else WHITE)
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.margin_top = c.margin_bottom = Pt(2)
        p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
        fcol = WHITE if i == len(rows) else NAVY
        _set_font(p.runs[0], 12.5, fcol, j == 0 or i == len(rows))

image_slide("PART 1 · 원본 → 정제", "계단식 갱신도 살려낸다",
           "1-staircase.png")
image_slide("PART 1 · 정제 → 정규화", "선박마다 다른 관측 시각을 공통 격자로",
           "2-grid.png")
image_slide("PART 1 · 정규화 → 페어링", "두 배가 만난다 — DCPA·TCPA 계산",
           "3-pairs.png")
image_slide("PART 1 · 페어링 → 세션화", "6해리 밖 접근 구간이 잘려 나간다",
           "4-session.png")
image_slide("PART 1 · 세션화 → 라벨", "등속직진은 11.7분 늦게 반응한다",
           "5-label.png", title_size=20)
image_slide("PART 1 · 전체", "2억 7천만 행이 450만 샘플이 되기까지",
           "6-funnel.png")

# =====================================================================
# PART 2 — 라벨 설계
# =====================================================================
section_slide(2, "라벨 설계", [
    "정답은 3층 — 진입(DCPA≤0.3&TCPA≤15) → τ(남은 시간) → 4등급",
    "IALA G1110 §2.3: 세 등급은 위험 크기가 아니라 \"회피 여유\"의 차이",
    "  → 등급의 축은 남은 시간이어야 한다, 그게 τ",
    "  ",
    "DCPA 조건이 없으면 예측 문제가 성립하지 않는다",
    "  TCPA만으로 정의 시 CV 정답률 82% (산수) → DCPA 추가 시 32%",
])
image_slide("PART 2 · 첫 시도의 실패", "구간최대 라벨은 긴급성을 지운다",
           "7-horizon-vs-tau.png", title_size=20)
image_slide("PART 2 · 문제 발견", "DCPA는 프레임마다 튄다 — 그래서 뒤집힌다",
           "8-hysteresis.png", title_size=20)
image_slide("PART 2 · 왜 무시하면 안 되는가", "깜빡임은 가장 위험한 조우에 몰려 있다",
           "9-toggle-danger.png", title_size=20)
image_slide("PART 2 · 해결", "등급 경계를 DCPA 대신 TCPA로",
           "10-variant-compare.png", title_size=20)

# =====================================================================
# PART 3 — 지표 설계
# =====================================================================
section_slide(3, "지표 설계", [
    "평시가 86.88% — 아무 것도 안 해도 정확도 87%",
    "정확도 · macro F1 · MAE 는 전부 못 쓴다",
    "  실제로 이 함정 때문에 \"선박 제원이 기여 안 한다\"는 틀린 결론을 낸 적 있음",
    "  ",
    "주지표는 항상 쌍으로: 누락 & 오경보/h",
    "누락 = 실제 경보인데 평시로 낸 비율 (화면에 아예 안 뜸)",
    "A잡음 = 실제 Alarm+ 를 최소 Warning 으로라도 띄운 비율",
])
image_slide("PART 3 · 지표의 함정", "기동 구간: 정확도로 지고 실제 성능으로 이긴다",
           "11-accuracy-trap.png", title_size=20)
table_slide("PART 3 · 못 쓰는 지표", "왜 일반적인 지표를 쓰면 안 되는가",
           ["지표", "문제"],
           [["전체 정확도", "등속직진만으로 89.16% — 모델이 오히려 낮게 나옴"],
            ["macro F1 (4급)", "Emergency 는 현재 DCPA/TCPA 로 결정되는 산수라 0.94~1.00 상수처럼 깔림"],
            ["valid MAE", "실제 평시가 MAE 의 53.8% 차지 — 조기종료 기준으로 쓰면 무의미"],
            ["macro F1 (E 제외)", "그나마 낫지만 Warning 과예측을 깎아 누락 개선을 상쇄"]],
           col_w=[3, 9])

# =====================================================================
# PART 4 — 모델과 학습
# =====================================================================
section_slide(4, "모델과 학습", [
    "TCN(Temporal Convolutional Network) 회귀 모델",
    "  분류 대신 회귀 — 경보량 조절 시 재학습 없이 임계값만 이동",
    "  수용영역 20.8분 > 입력 10분 — 입력 창 전체를 여유 있게 봄",
    "  ",
    "물리 지식을 어디까지 넣을 것인가: A(항적만) → B(+제원) → C(+SV10위험도)",
    "LightGBM 진단: 상위 피처 4개가 전부 마지막 시점 값 → \"CV가 하는 일과 같음\"",
    "  → TCN 이 시퀀스를 직접 받아 이 한계를 넘는다",
])
image_slide("PART 4 · 절제실험", "물리 지식을 어디까지 넣을 것인가 — C가 최선",
           "12-ablation.png", title_size=20)

# =====================================================================
# PART 5 — 임계와 운용 조정
# =====================================================================
section_slide(5, "임계와 운용 조정", [
    "모델은 실수 하나를 낸다 — 임계값 3개로 4등급을 자른다",
    "macro F1 로 고른 임계는 오경보 8.25건/h (CV의 4.8배) — 쓸 수 없음",
    "  ",
    "운용 임계는 제약으로 잡는다 (검증셋에서 고르고 평가셋에서 확인)",
    "Alarm 임계는 이미 최적 — 남은 자유도는 Warning 표시 방식뿐",
    "  재학습 없이 임계만 옮겨서 오경보 1/3로 줄이며 재현율은 오히려 상승한 사례 있음",
])
image_slide("PART 5 · Warning 임계 스윕", "재학습 없이 0분 만에 얻는 선택지",
           "13-threshold-sweep.png", title_size=20)

# =====================================================================
# PART 6 — 결과 · 기각 · 한계
# =====================================================================
section_slide(6, "결과 · 기각 · 한계", [
    "허용 오경보율(Alarm 이상 2.5건/h) 기준 충족",
    "위험한 상황(Emergency)은 누락률 0.6% — 이미 대부분 잡음",
    "  ",
    "남은 문제는 Warning 밴드(DCPA 0.6~1.6해리) 하나",
    "  DCPA 변화율 · 다중선박 맥락 · 회피기동 신호 → 실측으로 기각",
    "  절대 위치만 잔여 신호 확인 (+6.5%p) → 전자해도(ENC) 필요",
])
image_slide("PART 6 · 현재 성적", "최종 스코어카드 — 모델 vs 등속직진",
           "14-scorecard.png", title_size=20)
image_slide("PART 6 · 기각한 시도 ①", "τ 직접 회귀는 왜 실패했나 — 이봉분포",
           "15-tau-bimodal.png", title_size=20)
table_slide("PART 6 · 기각한 시도", "시도했다가 버린 것들",
           ["시도", "결과", "이유"],
           [["τ 직접 회귀", "기각", "예측이 τ≈0 또는 τ≈30 두 값으로만 쏠림 (이봉분포)"],
            ["SV10 SF/NA 무경보 차용", "기각", "안전 유형 조우의 57.4%가 진입 시점엔 다른 유형으로 바뀜"],
            ["선박 크기 비례 임계", "기각", "22m 소형선에서 위험 1.574% 를 놓쳐 7배 손실"],
            ["히스테리시스 없는 τ", "폐기", "한 조우 최대 149회 등급 뒤집힘"],
            ["변형 A (유지=Alarm)", "폐기", "등급 경계가 DCPA라 래칭 걸어도 오히려 더 뒤집힘"]],
           col_w=[3, 1.6, 7.4], size=12.5)
table_slide("PART 6 · 다음 단계", "남은 과제 (우선순위)",
           ["#", "과제", "기대 효과"],
           [["1", "입력 시퀀스에 6~8해리 완충구간 사용", "이력 조건 탈락 프레임 29.6% 회복"],
            ["2", "전자해도(ENC) 확보 → 지형 필터", "Warning 밴드 오차의 유일한 남은 경로"],
            ["3", "Warning 임계 0.55 운용 전환 검토", "오경보·누락 동시 개선 (재학습 불필요)"],
            ["4", "T_REQ(현재 5분) 운용 검증", "Alarm/Warning 경계 근거 확정"]],
           col_w=[0.6, 6, 5.4], size=13)

# =====================================================================
# 마무리
# =====================================================================
s = title_slide(
    "요약",
    "완료: 데이터 파이프라인 · τ 라벨 · TCN 모델 · 운용 임계 — Alarm 오경보 기준 충족",
)
add_textbox(s, 1.0, 4.6, 11.3, 2.2,
           "다음 단계: 입력 완충구간 확장, 전자해도 기반 지형 필터\n"
           "상세 근거: docs/1-data.md ~ docs/6-results.md",
           size=16, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.5)

prs.save(OUT)
print(f"저장: {OUT}  ({len(prs.slides.__iter__.__self__._sldIdLst)} 슬라이드)")
