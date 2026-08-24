"""파트2 발표용 그림 — 라벨 설계.

파트1과 같은 조우를 이어서 씁니다(연속성).
    선박  ship_15          조우  ship_15|ship_16|0
    2000-01-01 10:09~11:14

히스테리시스 그림만 다른 조우를 씁니다 — DCPA가 임계를 심하게 오가는 사례가
필요해서입니다.
    조우  ship_17|ship_18|7   2000-01-05 06:18~06:38 (session_2)

사용법
    .venv/bin/python deck/figs2.py            # 전체
    .venv/bin/python deck/figs2.py 1 3        # 지정한 것만
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import duckdb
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

SID_MAIN = "ship_15|ship_16|0"       # 파트1과 동일 조우
SID_FLICK = "ship_17|ship_18|7"      # 히스테리시스용 별도 조우

C_HI = "#2563eb"
C_CV = "#f59e0b"
C_MUTE = "#94a3b8"
C_BAD = "#dc2626"
GRADE_C = ["#e2e8f0", "#fbbf24", "#f97316", "#dc2626"]
GRADE_N = ["평시", "Warning", "Alarm", "Emergency"]

con = duckdb.connect(config={"threads": 8})
LAB2 = glob.glob(str(ROOT / "data/labels_hyst/session_2/*.parquet"))


def save(fig, name: str) -> None:
    p = OUT / f"{name}.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    print(f"  저장 {p.relative_to(ROOT)}")


def grade_strip(ax, tm, g, y, label, h=0.78):
    for k in range(4):
        m = g == k
        if m.any():
            ax.fill_between(tm, y, y + h, where=m, color=GRADE_C[k], step="mid", lw=0)
    ax.text(-tm.max() * 0.025, y + h / 2, label, ha="right", va="center", fontsize=10.5)


# --- 7. 구간최대 vs τ — 긴급성이 사라지는 문제 -----------------------------------

def fig7() -> None:
    d = con.execute(f"""SELECT t, rng_nm, y_h15, y_tau FROM read_parquet({LAB2})
        WHERE sid='{SID_MAIN}' ORDER BY t""").df()
    tm = (d.t - d.t.iloc[0]).dt.total_seconds().values / 60

    fig, ax = plt.subplots(3, 1, figsize=(12, 5.6), sharex=True,
                           gridspec_kw={"height_ratios": [1.3, 0.62, 0.62], "hspace": 0.2})

    ax[0].plot(tm, d.rng_nm, color="#0f172a", lw=2.0)
    ax[0].set_ylabel("거리 (해리)")
    ax[0].set_title("⑦ 첫 시도가 실패한 이유 — 구간최대 라벨은 긴급성을 지운다",
                    fontsize=13, pad=12, loc="left")

    grade_strip(ax[1], tm, d.y_h15.values, 0, "구간최대\n(y_h15)")
    grade_strip(ax[2], tm, d.y_tau.values, 0, "도달시간\n(τ 라벨)")
    for a in ax[1:]:
        a.set_ylim(-0.1, 0.9); a.set_yticks([]); a.grid(visible=False)
    ax[2].set_xlabel("경과 시간 (분)")

    # 평평한 구간 길이 주석 — 거리 패널 안에서만, 색 띠와 안 겹치게
    h15 = d.y_h15.values
    run_start = tm[np.argmax(h15 == 3)]
    run_end = tm[len(h15) - 1 - np.argmax(h15[::-1] == 3)]
    ax[0].annotate(f"이 구간 {run_end - run_start:.0f}분 내내 '3'으로 평평\n"
                   f"— 13분 전이나 1분 전이나 같은 표시",
                   xy=((run_start + run_end) / 2, 0.3),
                   xytext=((run_start + run_end) / 2, 3.4),
                   ha="center", fontsize=10, color=C_BAD,
                   arrowprops=dict(arrowstyle="->", color=C_BAD, lw=1.2))
    ax[2].text(tm.max() - 1, 0.39,
              "1→2→3  시간이 흐르면\n등급이 저절로 오른다",
              ha="right", va="center", fontsize=9.5, color="#0f172a")

    hs = [plt.Rectangle((0, 0), 1, 1, fc=GRADE_C[i]) for i in range(4)]
    fig.legend(hs, GRADE_N, loc="lower center", bbox_to_anchor=(0.5, -0.05),
              ncol=4, frameon=False, fontsize=10)
    fig.text(0.5, -0.12,
             "같은 조우, 같은 순간을 두 라벨로 자른 것이다. "
             "구간최대는 등속직진 정답률이 87~90%라 예측할 것이 없었다.",
             ha="center", fontsize=10.5, color="#334155")
    save(fig, "7-horizon-vs-tau")


# --- 8. DCPA 깜빡임과 히스테리시스 ---------------------------------------------

def fig8() -> None:
    d = con.execute(f"""SELECT t, dcpa_nm, tcpa_min, entered, entered_h
        FROM read_parquet({LAB2}) WHERE sid='{SID_FLICK}' ORDER BY t""").df()
    tm = (d.t - d.t.iloc[0]).dt.total_seconds().values / 60

    fig, ax = plt.subplots(3, 1, figsize=(12.5, 6.6), sharex=True,
                           gridspec_kw={"height_ratios": [1.5, 0.55, 0.55], "hspace": 0.18})

    ax[0].plot(tm, d.dcpa_nm, color="#0f172a", lw=1.6)
    ax[0].axhline(0.3, color=C_BAD, lw=1.4, ls="--")
    ax[0].axhline(0.5, color=C_CV, lw=1.2, ls=":")
    ax[0].text(tm.max(), 0.32, "진입 DCPA = 0.3해리", ha="right", va="bottom",
              fontsize=9.5, color=C_BAD)
    ax[0].text(tm.max(), 0.52, "이탈 DCPA = 0.5해리", ha="right", va="bottom",
              fontsize=9.5, color="#b45309")
    ax[0].set_ylabel("DCPA (해리)")
    ax[0].set_ylim(-0.08, 1.08)
    ax[0].set_title("⑧ DCPA는 프레임마다 튄다 — 그래서 정답이 뒤집힌다",
                    fontsize=13, pad=12, loc="left")

    def strip(ax_, arr, label):
        on = arr.astype(bool).values
        ax_.fill_between(tm, 0, 1, where=on, color=C_HI, step="mid", lw=0)
        ax_.fill_between(tm, 0, 1, where=~on, color="#e2e8f0", step="mid", lw=0)
        ax_.text(-tm.max() * 0.025, 0.5, label, ha="right", va="center", fontsize=10.5)
        ax_.set_ylim(0, 1); ax_.set_yticks([]); ax_.grid(visible=False)

    strip(ax[1], d.entered, "진입\n(래칭 전)")
    strip(ax[2], d.entered_h, "진입\n(래칭 후)")
    ax[2].set_xlabel("경과 시간 (분)")

    n_raw = int((d.entered.values.astype(int)
                 - np.roll(d.entered.values.astype(int), 1) > 0)[1:].sum())
    n_lat = int((d.entered_h.values.astype(int)
                 - np.roll(d.entered_h.values.astype(int), 1) > 0)[1:].sum())
    ax[0].text(0.4, 0.94, f"래칭 전 20분 동안 {n_raw}번 뒤집힘   →   래칭 후 {n_lat}번",
              ha="left", va="top", fontsize=11, color=C_BAD, weight="bold")

    hs = [plt.Rectangle((0, 0), 1, 1, fc=C_HI), plt.Rectangle((0, 0), 1, 1, fc="#e2e8f0")]
    fig.legend(hs, ["진입 상태", "평시"], loc="lower center",
              bbox_to_anchor=(0.5, -0.06), ncol=2, frameon=False, fontsize=10)
    fig.text(0.5, -0.13,
             "이 조우는 실제 사례다. 켜기(0.3해리)와 끄기(0.5해리) 선을 달리 두면 "
             "짧게 튀는 잡음은 무시하고 확실히 벗어날 때만 상태를 바꾼다.",
             ha="center", fontsize=10.5, color="#334155")
    save(fig, "8-hysteresis")


# --- 9. 켜짐 횟수 vs 실제 위험도 ------------------------------------------------

def fig9() -> None:
    # 파트2 문서에서 검증된 값 (session,sid 기준, entered 켜짐 → 실제 최소거리)
    rows = [("1회", 33540, 0.766, 27.8, 0.5),
            ("2~5회", 33487, 0.437, 37.9, 2.2),
            ("6~10회", 6141, 0.287, 53.2, 5.8),
            ("11회+", 2620, 0.174, 77.4, 11.2)]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"wspace": 0.32})

    x = np.arange(len(rows))
    v1 = [r[3] for r in rows]
    xlabs = [f"{r[0]}\n({r[1]:,}건)" for r in rows]
    ax[0].bar(x, v1, color=[C_MUTE, C_MUTE, "#fb923c", C_BAD], width=0.58)
    for xi, v in zip(x, v1):
        ax[0].text(xi, v + 2, f"{v:.1f}%", ha="center", fontsize=11, weight="bold")
    ax[0].set_xticks(x); ax[0].set_xticklabels(xlabs, fontsize=9.5)
    ax[0].tick_params(axis="x", pad=8)
    ax[0].set_ylabel("실제 0.3해리 이내 접근 (%)")
    ax[0].set_ylim(0, 92)
    ax[0].set_title("조우당 뒤집힌 횟수 → 실제 위험도", fontsize=12, loc="left")

    v2 = [r[4] for r in rows]
    ax[1].bar(x, v2, color=[C_MUTE, C_MUTE, "#fb923c", C_BAD], width=0.58)
    for xi, v in zip(x, v2):
        ax[1].text(xi, v + 0.3, f"{v:.1f}분", ha="center", fontsize=11, weight="bold")
    ax[1].set_xticks(x); ax[1].set_xticklabels([r[0] for r in rows], fontsize=10.5)
    ax[1].set_ylabel("진입 지속시간 중앙값 (분)")
    ax[1].set_ylim(0, 13.5)
    ax[1].set_title("조우당 뒤집힌 횟수 → 진입 지속시간", fontsize=12, loc="left")

    fig.suptitle("⑨ 깜빡임은 잡음이 아니다 — 가장 위험한 조우에 몰려 있다",
                 fontsize=13, x=0.02, ha="left", y=1.06)
    fig.text(0.5, -0.06,
             "진입이 발생한 조우 75,788건을 뒤집힌 횟수로 나눠 실제 접근·지속시간을 쟀다. "
             "네 막대가 모두 같은 방향이다 — 많이 뒤집힐수록 위험하고, 오래 간다.",
             ha="center", fontsize=10.5, color="#334155")
    save(fig, "9-toggle-danger")


# --- 10. 등급 경계를 DCPA 대신 TCPA 로 ------------------------------------------

def fig10() -> None:
    # (표시명, 평시%, W%, A%, E%, 뒤집힘/조우)
    variants = [
        ("래칭\n없음", 88.20, 3.75, 4.95, 3.10, 1.07),
        ("A\n유지=Alarm", 86.88, 3.48, 6.54, 3.10, 1.17),
        ("B\n유지=Emergency", 86.88, 3.48, 3.97, 5.67, 0.64),
        ("C (채택)\nTCPA≤5만 E", 86.88, 3.48, 6.20, 3.44, 0.50),
    ]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})

    x = np.arange(len(variants))
    bottom = np.zeros(len(variants))
    for k, name in enumerate(GRADE_N):
        vals = np.array([v[1 + k] for v in variants])   # 평시(k=0) ~ Emergency(k=3)
        ax[0].bar(x, vals, bottom=bottom, color=GRADE_C[k], width=0.6,
                  edgecolor="white", linewidth=0.8)
        bottom += vals
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([v[0] for v in variants], fontsize=10)
    ax[0].set_ylabel("등급 분포 (%)")
    ax[0].set_ylim(0, 100)
    ax[0].set_title("유지 구간 등급 규칙 4가지", fontsize=12, loc="left")
    hs = [plt.Rectangle((0, 0), 1, 1, fc=GRADE_C[i]) for i in range(4)]
    ax[0].legend(hs, GRADE_N, loc="upper center", bbox_to_anchor=(0.5, -0.14),
                ncol=4, frameon=False, fontsize=9.5)

    # W/A/E 만 확대한 인셋 — 평시가 압도적이라 차이가 안 보이므로
    axi = ax[0].inset_axes([0.08, 0.14, 0.86, 0.32])
    bottom2 = np.zeros(len(variants))
    for k in range(1, 4):
        vals = np.array([v[1 + k] for v in variants])
        axi.bar(x, vals, bottom=bottom2, color=GRADE_C[k], width=0.6,
               edgecolor="white", linewidth=0.6)
        bottom2 += vals
    axi.set_xticks([]); axi.set_ylim(0, 15)
    axi.set_title("W+A+E 확대", fontsize=8.5, color="#475569", pad=2)
    axi.tick_params(labelsize=7.5)

    flips = [v[5] for v in variants]
    cols = [C_MUTE, C_BAD, "#fb923c", C_HI]
    ax[1].barh(x, flips, color=cols, height=0.55)
    for xi, v in zip(x, flips):
        ax[1].text(v + 0.02, xi, f"{v:.2f}", va="center", fontsize=11, weight="bold")
    ax[1].set_yticks(x)
    ax[1].set_yticklabels([v[0].replace(chr(10), " — ") for v in variants], fontsize=9.5)
    ax[1].set_xlabel("등급 전환 / 조우")
    ax[1].set_xlim(0, 1.42)
    ax[1].invert_yaxis()
    ax[1].set_title("뒤집힘 횟수", fontsize=12, loc="left")
    ax[1].axvline(1.07, color=C_MUTE, lw=1, ls=":")

    fig.suptitle("⑩ 래칭만으로는 부족하다 — 등급 경계를 TCPA로 옮겨야 한다",
                 fontsize=13, x=0.02, ha="left", y=1.04)
    fig.text(0.5, -0.08,
             "A(진입 조건=DCPA 그대로)는 래칭 없음보다 더 뒤집힌다. DCPA는 튀지만 "
             "TCPA는 최근접이 다가올수록 단조 감소한다 — C가 그 위에 등급 경계를 둔다.",
             ha="center", fontsize=10.5, color="#334155")
    save(fig, "10-variant-compare")


FIGS = {"7": fig7, "8": fig8, "9": fig9, "10": fig10}

if __name__ == "__main__":
    keys = sys.argv[1:] or list(FIGS)
    for k in keys:
        print(f"[{k}]")
        FIGS[k]()
