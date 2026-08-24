"""파트3~6 발표용 그림 — docs/3~6.md 에서 검증된 집계 수치만 사용합니다.

개별 조우 원시데이터가 아니라 evaluate.py/threshold.py 출력 표를 그대로 그립니다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.use("Agg")
mpl.rcParams.update({
    "font.family": "NanumGothic",
    "axes.unicode_minus": False,
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deck" / "fig"
OUT.mkdir(parents=True, exist_ok=True)

C_HI = "#2563eb"
C_CV = "#94a3b8"
C_BAD = "#dc2626"
C_GOOD = "#16a34a"


def save(fig, name: str) -> None:
    p = OUT / f"{name}.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    print(f"  저장 {p.relative_to(ROOT)}")


# --- 11. 정확도의 함정 (파트3) --------------------------------------------------

def fig11() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    labels = ["정확도\n(모델 - CV)", "실제 경보 누락률\n(모델 - CV)"]
    deltas = [-4.19, 16.2 - 68.7]
    cols = [C_BAD, C_GOOD]
    y = np.arange(2)
    ax.barh(y, deltas, color=cols, height=0.5, zorder=3)
    ax.axvline(0, color="#0f172a", lw=1.2, zorder=4)
    # 값 라벨 — 막대가 충분히 길면 안쪽(흰 글씨), 짧으면 막대 끝 바깥(검은 글씨)
    for yi, v in zip(y, deltas):
        if abs(v) > 15:
            ax.text(-1.5, yi, f"{v:+.1f}%p", va="center", ha="right",
                   fontsize=13, weight="bold", color="white", zorder=5)
        else:
            ax.text(v - 1.5, yi, f"{v:+.1f}%p", va="center", ha="right",
                   fontsize=13, weight="bold", color="#0f172a", zorder=5)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=12)
    ax.set_xlim(-58, 12)
    ax.set_xlabel("모델 - 등속직진(CV)  (%p)")
    ax.set_title("⑪ 기동 구간에서: 정확도로 지고 실제 성능으로 이긴다",
                 fontsize=13, pad=32, loc="left")
    ax.text(0, 1.62, "CV 68.7%  vs  모델 16.2%  (실제 누락률 원값)",
           fontsize=10, color="#166534", ha="left")
    ax.text(0, 0.62, "→ CV가 근소 우위", fontsize=10, color="#7f1d1d", ha="left")

    fig.text(0.5, -0.08,
             "같은 층(기동 구간)에서 정확도는 모델이 4.19%p 낮지만, "
             "\"실제로 경보를 냈어야 하는데 못 낸 비율\"은 CV 68.7% vs 모델 16.2%다. "
             "층 안에 평시가 몰려 있으면 평시만 맞혀도 정확도가 높아진다.",
             ha="center", fontsize=10.5, color="#334155")
    save(fig, "11-accuracy-trap")


# --- 12. 절제실험 A/B/C/D (파트4) -----------------------------------------------

def fig12() -> None:
    # (이름, 누락%, W재현%, 오경보/h)
    rows = [("CV", 66.4, 5.8, 1.72), ("A\n항적만", 20.4, 55.3, 2.76),
            ("B\n+제원", 20.2, 54.6, 2.88), ("C (채택)\n+SV10위험도", 16.6, 61.6, 3.08),
            ("D\n+CV예측(순환)", 19.3, 57.4, 2.45)]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.0), gridspec_kw={"wspace": 0.3})
    x = np.arange(len(rows))
    cols = [C_CV, "#93c5fd", "#60a5fa", C_HI, "#c4b5fd"]

    miss = [r[1] for r in rows]
    ax[0].bar(x, miss, color=cols, width=0.6)
    for xi, v in zip(x, miss):
        ax[0].text(xi, v + 1.3, f"{v:.1f}%", ha="center", fontsize=10.5, weight="bold")
    ax[0].set_xticks(x); ax[0].set_xticklabels([r[0] for r in rows], fontsize=9.5)
    ax[0].set_ylabel("누락 (%, 낮을수록 좋음)")
    ax[0].set_ylim(0, 78)
    ax[0].set_title("누락률", fontsize=12, loc="left")

    wr = [r[2] for r in rows]
    ax[1].bar(x, wr, color=cols, width=0.6)
    for xi, v in zip(x, wr):
        ax[1].text(xi, v + 1.3, f"{v:.1f}%", ha="center", fontsize=10.5, weight="bold")
    ax[1].set_xticks(x); ax[1].set_xticklabels([r[0] for r in rows], fontsize=9.5)
    ax[1].set_ylabel("Warning 재현율 (%, 높을수록 좋음)")
    ax[1].set_ylim(0, 72)
    ax[1].set_title("Warning 재현율", fontsize=12, loc="left")

    fig.suptitle("⑫ 물리 지식을 어디까지 넣을 것인가 — C(+SV10 위험도)가 최선",
                 fontsize=13, x=0.02, ha="left", y=1.03)
    fig.text(0.5, -0.09,
             "C 는 선박 제원을 그대로 넣는 대신 SV10 안전거리 공식(Ds=3L)으로 압축해 "
             "넣은 것이다. 다만 macro F1(4급)로는 0.6826으로 꼴찌였다 — "
             "평시 지분이 큰 지표의 함정(파트3).",
             ha="center", fontsize=10.5, color="#334155")
    save(fig, "12-ablation")


# --- 13. Warning 임계 스윕 (파트5) -----------------------------------------------

def fig13() -> None:
    rows = [(0.15, 20.89, 0.109), (0.25, 15.93, 0.153),
            (0.55, 10.85, 0.264), (0.75, 8.76, 0.318)]
    fig, ax = plt.subplots(figsize=(11, 5.8))
    fh = [r[1] for r in rows]
    ms = [r[2] * 100 for r in rows]
    ax.plot(fh, ms, "o-", color=C_HI, lw=2.2, ms=9, zorder=3)
    for th, x, y in rows:
        ax.annotate(f"W임계 {th}", (x, y), textcoords="offset points",
                   xytext=(0, -18), ha="center", fontsize=10)

    # CV 는 점으로 찍으면 축이 밀려 모델 곡선이 압축되므로 기준선으로 표시
    ax.axhline(45.8, color=C_CV, lw=1.6, ls=":")
    ax.text(20.5, 46.7, "CV 누락 45.8%  (오경보 11.41건/h)", fontsize=10, color="#475569")

    # 현재(0.25) 강조
    ax.scatter([15.93], [15.3], s=160, facecolor="none", edgecolor=C_BAD, lw=2.2, zorder=5)
    ax.annotate("현재 운용", (15.93, 15.3), textcoords="offset points",
               xytext=(0, 16), ha="center", fontsize=10.5, color=C_BAD, weight="bold")
    # 0.55 강조
    ax.scatter([10.85], [26.4], s=160, facecolor="none", edgecolor=C_GOOD, lw=2.2, zorder=5)
    ax.annotate("오경보·누락 모두\nCV 압도", (10.85, 26.4), textcoords="offset points",
               xytext=(-55, 8), ha="right", fontsize=10.5, color=C_GOOD, weight="bold")

    ax.set_xlabel("오경보 (Warning 이상, 건/h)")
    ax.set_ylabel("누락 (%)")
    ax.set_ylim(5, 51)
    ax.invert_xaxis()
    ax.set_title("⑬ Warning 임계를 옮기면 — 재학습 없이 0분 만에",
                 fontsize=13, pad=14, loc="left")
    fig.text(0.5, -0.06,
             "같은 모델, 같은 가중치. 임계값 하나만 옮겨서 얻은 네 지점이다. "
             "Alarm 임계는 이미 고정 — 여기서 움직이는 자유도는 Warning 표시 방식뿐이다.",
             ha="center", fontsize=10.5, color="#334155")
    save(fig, "13-threshold-sweep")


# --- 14. 최종 스코어카드 (파트6) -------------------------------------------------

def fig14() -> None:
    # (지표, 모델, CV, 방향) 방향: True=낮을수록 좋음
    rows = [("오경보 Alarm+ (건/h)", 2.54, 1.65, True),
            ("오경보 Warning+ (건/h)", 15.93, 11.41, True),
            ("누락", 0.153, 0.458, True),
            ("Warning 재현율", 0.599, 0.075, False),
            ("선행률", 0.476, 0.180, False),
            ("깜빡임 (회/조우)", 1.56, 1.20, True)]
    fig, ax = plt.subplots(figsize=(12, 5.8))
    y = np.arange(len(rows))[::-1]
    h = 0.32
    for yi, (name, m, cv, lower_better) in zip(y, rows):
        mx = max(m, cv) * 1.15
        ax.barh(yi + h / 2, m / mx, height=h, color=C_HI, left=0)
        ax.barh(yi - h / 2, cv / mx, height=h, color=C_CV, left=0)
        ax.text(-0.02, yi, name, ha="right", va="center", fontsize=10.5,
               transform=ax.get_yaxis_transform())
        ax.text(m / mx + 0.015, yi + h / 2, f"{m:g}", va="center", fontsize=10, weight="bold")
        ax.text(cv / mx + 0.015, yi - h / 2, f"{cv:g}", va="center", fontsize=10, color="#475569")
        better = (m < cv) == lower_better
        if better:
            ax.text(1.22, yi, "우수", va="center", fontsize=10.5, color=C_GOOD, weight="bold")

    ax.set_xlim(0, 1.32)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_yticks([]); ax.set_xticks([])
    ax.grid(visible=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    hs = [plt.Rectangle((0, 0), 1, 1, fc=C_HI), plt.Rectangle((0, 0), 1, 1, fc=C_CV)]
    ax.legend(hs, ["모델", "CV (기준선)"], loc="upper right", frameon=False, fontsize=11)
    ax.set_title("⑭ 최종 스코어카드 — 평가셋 584,614 샘플 / 관측 277.6시간",
                 fontsize=13, pad=14, loc="left")
    fig.text(0.5, -0.03,
             "허용 오경보율(Alarm 이상 2.5건/h) 기준을 충족한다. "
             "'우수' 는 그 지표에서 모델이 CV보다 나은 방향임을 뜻한다.",
             ha="center", fontsize=10.5, color="#334155")
    save(fig, "14-scorecard")


# --- 15. tau 회귀 실패 — 이봉분포 (파트6) ----------------------------------------

def fig15() -> None:
    rows = [("0~1분", 54510, 0.0, "맞힘", C_GOOD),
            ("1~3분", 9094, 14.81, "빗나감", C_BAD),
            ("3~5분", 7258, 23.70, "완전히 빗나감", C_BAD),
            ("5~10분", 14166, 28.88, "\"안 온다\"", C_BAD),
            ("10~15분", 10996, 29.42, "\"안 온다\"", C_BAD),
            ("15~20분", 8606, 29.59, "\"안 온다\"", C_BAD),
            ("20~30분", 51228, 29.87, "맞힘", C_GOOD)]
    fig, ax = plt.subplots(figsize=(12.5, 5.8))
    x = np.arange(len(rows))
    # 실제 τ 대표값(구간 중앙)과 예측 중앙값
    true_mid = [0.5, 2, 4, 7.5, 12.5, 17.5, 25]
    pred = [r[2] for r in rows]
    ax.plot(x, true_mid, "o--", color="#0f172a", lw=1.8, ms=7, label="실제 τ (구간 중앙)")
    ax.plot(x, pred, "o-", color=C_HI, lw=2.4, ms=9, label="모델 예측 τ (중앙값)")
    for xi, r, p in zip(x, rows, pred):
        ax.annotate(r[3], (xi, p), textcoords="offset points", xytext=(0, 12),
                   ha="center", fontsize=9.5, color=r[4], weight="bold")
        ax.text(xi, -3.2, f"n={r[1]:,}", ha="center", fontsize=8.5, color="#64748b")
    ax.axhspan(1, 20, color="#fef3c7", alpha=0.4, zorder=0)
    ax.text(0.15, 20.6, "Warning·Alarm 이 사는 구간", fontsize=9.5, color="#92400e")
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=10)
    ax.set_xlabel("실제 τ 구간 (진입 샘플만)")
    ax.set_ylabel("τ (분)")
    ax.set_ylim(-6, 33)
    ax.legend(loc="center left", frameon=False, fontsize=10.5)
    ax.set_title("⑮ τ 직접 회귀는 왜 실패했나 — 예측이 두 극단으로만 간다",
                 fontsize=13, pad=14, loc="left")
    fig.text(0.5, -0.08,
             "모델은 \"지금 진입(τ≈0)\" 또는 \"30분 뒤(τ≈30, 사실상 안 옴)\" 두 값으로만 "
             "답한다. 이봉분포에서 L1 손실의 최적 점추정은 두 봉우리 중 하나로 떨어진다 "
             "— 등급 회귀로 되돌린 이유다.",
             ha="center", fontsize=10.5, color="#334155")
    save(fig, "15-tau-bimodal")


FIGS = {"11": fig11, "12": fig12, "13": fig13, "14": fig14, "15": fig15}

if __name__ == "__main__":
    keys = sys.argv[1:] or list(FIGS)
    for k in keys:
        print(f"[{k}]")
        FIGS[k]()
