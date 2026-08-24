"""파트1 발표용 그림 — 실제 데이터로 파이프라인 단계별 변화를 보여줍니다.

따라가는 대상
    선박  ship_15          (계단식 갱신이 있는 배)
    조우  ship_15|ship_16|0   2000-01-01 10:09~11:14

사용법
    .venv/bin/python deck/figs.py            # 전체
    .venv/bin/python deck/figs.py 1 5        # 지정한 것만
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

SHIP, TGT = "ship_15", "ship_16"
SID = "ship_15|ship_16|0"
T0, T1 = "2000-01-01 10:09", "2000-01-01 11:14"

C_HI = "#2563eb"      # 강조 / 모델
C_CV = "#f59e0b"      # 등속직진 기준선
C_MUTE = "#94a3b8"    # 회색
C_BAD = "#dc2626"     # 이상 / 위험
GRADE_C = ["#e2e8f0", "#fbbf24", "#f97316", "#dc2626"]
GRADE_N = ["평시", "Warning", "Alarm", "Emergency"]

con = duckdb.connect(config={"threads": 8})
CLEAN = glob.glob(str(ROOT / "data/clean/session_2/*.parquet"))
GRID = glob.glob(str(ROOT / "data/grid/session_2/*.parquet"))
PAIRS = glob.glob(str(ROOT / "data/pairs/session_2/*20000101*.parquet"))
LAB = glob.glob(str(ROOT / "data/labels_hyst/session_2/*.parquet"))


def save(fig, name: str) -> None:
    p = OUT / f"{name}.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    print(f"  저장 {p.relative_to(ROOT)}")


# --- 1. 원본 -> clean : 계단식 갱신 -------------------------------------------

def fig1() -> None:
    """위치가 멈췄다 튀는 패턴과, v_eff 가 SOG 와 맞아 살아남는 판정."""
    d = con.execute(f"""
        SELECT ts, lat, lon, sog, v_pos, v_eff, step_m, is_staircase, frame_valid
        FROM read_parquet({CLEAN})
        WHERE SHIP_CODE='{SHIP}'
          AND ts BETWEEN '2000-01-01 10:20:00' AND '2000-01-01 10:23:00'
        ORDER BY ts""").df()
    t = (d.ts - d.ts.iloc[0]).dt.total_seconds().values
    moved = d.step_m.values >= 1.0          # 실제로 위치가 변한 프레임
    sc = d.is_staircase.values

    fig, ax = plt.subplots(2, 1, figsize=(11.5, 6.8), sharex=True,
                           gridspec_kw={"height_ratios": [1, 1.2], "hspace": 0.13})

    # 위 — 남쪽으로 이동한 거리(계단 모양)
    dy = (d.lat.iloc[0] - d.lat).values * 110540
    ax[0].step(t, dy, where="post", color=C_MUTE, lw=1.8)
    ax[0].scatter(t, dy, s=10, color=C_MUTE, zorder=3)
    ax[0].scatter(t[sc], dy[sc], s=58, color=C_BAD, zorder=4,
                  label=f"v_pos > 40kt 인 프레임 {int(sc.sum())}개  →  전부 계단식 판정")
    ax[0].set_ylabel("이동 거리 (m)")
    ax[0].set_title(f"① 원본 → 정제  —  {SHIP} 의 위치 보고가 멈췄다 튄다"
                    f"   (2000-01-01 10:20~10:23, 3초 간격)",
                    fontsize=13, pad=12, loc="left")
    ax[0].legend(loc="upper left", frameon=False, fontsize=10)
    ax[0].annotate("18초간 위치 고정\n(SOG 는 11kt 로 항해 중이라고 보고)",
                   xy=(9, 6), xytext=(22, dy[-1] * 0.30), fontsize=10,
                   color="#334155", ha="left",
                   arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.1))

    # 아래 — v_pos 는 튀지만, 실제 이동 시점의 v_eff 는 SOG 위에 얹힌다
    ax[1].plot(t, d.sog, color="#0f172a", lw=2.0, ls="--",
               label="SOG   선박이 보고한 속력", zorder=2)
    ax[1].plot(t, d.v_pos, color=C_BAD, lw=1.5, alpha=0.9,
               label="v_pos  연속 두 점 미분 — 튄다", zorder=3)
    ax[1].scatter(t[moved], d.v_eff.values[moved], s=70, color=C_HI, zorder=5,
                  edgecolor="white", linewidth=1.2,
                  label="v_eff   실제 이동 시점 기준 — SOG 위에 얹힌다")
    ax[1].axhline(40, color=C_MUTE, lw=1.2, ls=":")
    ax[1].text(t[-1], 43, "VPOS_MAX = 40kt", ha="right", va="bottom",
               fontsize=9.5, color="#475569")
    ax[1].set_ylabel("속력 (kt)")
    ax[1].set_xlabel("경과 시간 (초)")
    ax[1].legend(loc="upper left", frameon=False, fontsize=10)
    ax[1].set_ylim(-8, float(d.v_pos.max()) * 1.75)

    # 판정 한 건을 숫자로 짚어 준다
    k = int(np.argmax(d.v_pos.values))
    ax[1].annotate(f"v_pos {d.v_pos.values[k]:.0f}kt  →  이상으로 보이지만\n"
                   f"v_eff {d.v_eff.values[k]:.1f}kt ≈ SOG {d.sog.values[k]:.1f}kt"
                   f"  →  계단식, 유지",
                   xy=(t[k], d.v_pos.values[k]),
                   xytext=(t[-1] * 0.62, float(d.v_pos.values.max()) * 1.52),
                   fontsize=10.5, color="#0f172a", ha="center", va="center",
                   bbox=dict(boxstyle="round,pad=0.45", fc="#f1f5f9", ec="#cbd5e1"),
                   arrowprops=dict(arrowstyle="->", color="#334155", lw=1.3))

    fig.text(0.5, -0.035,
             "누적 이동분이 선박이 보고한 SOG 와 맞으면 순간이동이 아니라 보고 지연이다.  "
             "이 판정으로 전 세션 v_pos 이상 26,303행 중 96.5%(25,394행)가 살아남았다.",
             ha="center", fontsize=10.5, color="#334155")
    save(fig, "1-staircase")


# --- 2. clean -> grid : 시각 정렬 ---------------------------------------------

def fig2() -> None:
    """두 배의 관측 시각이 어긋나 있다가 10초 격자에 맞춰진다."""
    W0, W1 = "2000-01-01 10:30:00", "2000-01-01 10:30:24"
    d = con.execute(f"""SELECT SHIP_CODE, ts FROM read_parquet({CLEAN})
            WHERE SHIP_CODE IN ('{SHIP}','{TGT}') AND frame_valid
              AND ts BETWEEN '{W0}' AND '{W1}' ORDER BY ts""").df()
    g = con.execute(f"""SELECT SHIP_CODE, t FROM read_parquet({GRID})
            WHERE SHIP_CODE IN ('{SHIP}','{TGT}')
              AND t BETWEEN '{W0}' AND '{W1}' ORDER BY t""").df()
    t0 = d.ts.min()
    sec = lambda x: (x - t0).dt.total_seconds().values

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    a_obs, b_obs = sec(d[d.SHIP_CODE == SHIP].ts), sec(d[d.SHIP_CODE == TGT].ts)

    # A 의 관측 시각마다 수직선 — B 에는 점이 없다는 것을 보이기 위해
    for x in a_obs:
        ax.plot([x, x], [1.95, 3.05], color=C_BAD, lw=0.8, ls=":", alpha=0.55, zorder=1)

    ax.scatter(a_obs, [3.0] * len(a_obs), s=90, color=C_MUTE, zorder=4)
    ax.scatter(b_obs, [2.2] * len(b_obs), s=90, color=C_MUTE, zorder=4)
    ax.text(-1.5, 3.0, SHIP, ha="right", va="center", fontsize=11)
    ax.text(-1.5, 2.2, TGT, ha="right", va="center", fontsize=11)
    ax.text(-8.5, 3.62, "원본 관측 (3초 간격)", ha="left", va="center",
            fontsize=11.5, color="#0f172a", weight="bold")

    for x in range(0, 25, 10):
        ax.plot([x, x], [-0.15, 1.35], color=C_HI, lw=0.9, ls=":", alpha=0.6, zorder=1)
    a_g, b_g = sec(g[g.SHIP_CODE == SHIP].t), sec(g[g.SHIP_CODE == TGT].t)
    ax.scatter(a_g, [1.0] * len(a_g), s=110, color=C_HI, zorder=4)
    ax.scatter(b_g, [0.2] * len(b_g), s=110, color=C_HI, zorder=4)
    ax.text(-1.5, 1.0, SHIP, ha="right", va="center", fontsize=11)
    ax.text(-1.5, 0.2, TGT, ha="right", va="center", fontsize=11)
    ax.text(-8.5, 1.62, "10초 격자", ha="left", va="center",
            fontsize=11.5, color=C_HI, weight="bold")

    ax.text(25.6, 2.6, "점선 위에 아래쪽 점이 없다\n= 같은 순간의 두 배 위치가 없다\n→ 거리·상대속도 계산 불가",
            fontsize=10.5, color=C_BAD, ha="left", va="center")
    ax.text(25.6, 0.6, "격자 위에서는\n항상 짝이 맞는다", fontsize=10.5,
            color=C_HI, ha="left", va="center")

    ax.set_ylim(-0.45, 4.05)
    ax.set_xlim(-9, 40)
    ax.set_xticks(range(0, 25, 5))
    ax.set_yticks([])
    ax.set_xlabel("경과 시간 (초)")
    ax.grid(visible=False)
    ax.set_title("② 정제 → 정규화  —  선박마다 제각각인 관측 시각을 공통 격자로",
                 fontsize=13, pad=12, loc="left")
    fig.text(0.5, -0.04,
             "전 세션 141,586,570 격자행 중 79.3%가 보간값이다. "
             "3초 관측을 10초 격자에 올리면 이론상 2/3 가 보간이고, 실측이 이와 일치한다.",
             ha="center", fontsize=10.5, color="#334155")
    save(fig, "2-grid")



# --- 3. grid -> pairs : 두 배가 만난다 -----------------------------------------

def fig3() -> None:
    """격자 위 두 항적과 최근접 지점. 여기서 DCPA/TCPA 가 처음 계산된다."""
    d = con.execute(f"""SELECT SHIP_CODE, t, x, y, sog FROM read_parquet({GRID})
        WHERE SHIP_CODE IN ('{SHIP}','{TGT}') AND t BETWEEN '{T0}' AND '{T1}'
        ORDER BY t""").df()
    pr = con.execute(f"""SELECT t, rng_nm, dcpa_nm, tcpa_min FROM read_parquet({PAIRS})
        WHERE ship_a='{SHIP}' AND ship_b='{TGT}' ORDER BY t""").df()
    cpa_t = pr.loc[pr.rng_nm.idxmin(), "t"]

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.4),
                           gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.22})

    for code, col in [(SHIP, C_HI), (TGT, "#0f766e")]:
        s_ = d[d.SHIP_CODE == code]
        ax[0].plot(s_.x / 1852, s_.y / 1852, color=col, lw=2.0, label=code)
        ax[0].scatter(s_.x.iloc[0] / 1852, s_.y.iloc[0] / 1852, s=64,
                      color=col, marker="o", zorder=4)
        ax[0].scatter(s_.x.iloc[-1] / 1852, s_.y.iloc[-1] / 1852, s=90,
                      color=col, marker=">", zorder=4)
        c = s_[s_.t == cpa_t]
        if len(c):
            ax[0].scatter(c.x.iloc[0] / 1852, c.y.iloc[0] / 1852, s=150,
                          facecolor="none", edgecolor=C_BAD, lw=2.0, zorder=5)
    ax[0].set_xlabel("동 (해리)"); ax[0].set_ylabel("북 (해리)")
    ax[0].set_aspect("equal")
    ax[0].legend(loc="best", frameon=False, fontsize=10)
    ax[0].set_title("항적 (10초 격자)", fontsize=11.5, loc="left", pad=22)
    ax[0].text(0.0, 1.02, "● 시작    ▶ 끝    ○ 최근접", transform=ax[0].transAxes,
               fontsize=9.5, color="#475569", ha="left", va="bottom")

    tm = (pr.t - pr.t.iloc[0]).dt.total_seconds() / 60
    ax[1].plot(tm, pr.rng_nm, color="#0f172a", lw=2.2, label="실제 거리")
    ax[1].plot(tm, pr.dcpa_nm, color=C_HI, lw=1.6, label="DCPA — 이대로 가면 가까워질 거리")
    ax[1].axhline(8.0, color=C_MUTE, lw=1.1, ls=":")
    ax[1].text(0, 8.15, "RADIUS_NM = 8해리 — 이 안에서만 쌍이 생성된다",
               ha="left", va="bottom", fontsize=9.5, color="#475569")
    mn = pr.rng_nm.min()
    k = int(pr.rng_nm.idxmin())
    ax[1].annotate(f"최근접 {mn:.3f}해리 ({mn * 1852:.0f}m)",
                   xy=(tm.iloc[k], mn), xytext=(tm.iloc[k] + 11, 1.4),
                   fontsize=10.5, color=C_BAD,
                   arrowprops=dict(arrowstyle="->", color=C_BAD, lw=1.3))
    ax[1].set_xlabel("경과 시간 (분)"); ax[1].set_ylabel("거리 (해리)")
    ax[1].legend(loc="upper right", frameon=False, fontsize=10)
    ax[1].set_ylim(-0.5, 11.2)
    ax[1].set_title("거리와 DCPA", fontsize=11.5, loc="left")

    fig.suptitle(f"③ 정규화 → 페어링  —  {SHIP} 와 {TGT} 가 만난다   "
                 f"(2000-01-01 10:09~11:14)", fontsize=13, x=0.02, ha="left", y=1.02)
    fig.text(0.5, -0.04,
             "격자 시각마다 반경 8해리 안의 모든 쌍을 만들고 DCPA·TCPA·조우유형을 계산한다. "
             "이 쌍은 378프레임, 최대 7.99해리에서 최소 0.162해리까지.\n"
             "실제 거리는 매끄럽지만 DCPA 는 프레임마다 튄다 — 파트2 히스테리시스의 출발점.",
             ha="center", fontsize=10.5, color="#334155")
    save(fig, "3-pairs")


# --- 4. pairs -> sessions : 6해리로 잘린다 --------------------------------------

def fig4() -> None:
    """세션은 6해리 안에서만 만들어진다. 그래서 접근 구간이 잘려 나간다."""
    pr = con.execute(f"""SELECT t, rng_nm FROM read_parquet({PAIRS})
        WHERE ship_a='{SHIP}' AND ship_b='{TGT}' ORDER BY t""").df()
    lb = con.execute(f"""SELECT t, hist_sec FROM read_parquet({LAB})
        WHERE sid='{SID}' ORDER BY t""").df()
    t0 = pr.t.iloc[0]
    tm = (pr.t - t0).dt.total_seconds() / 60
    out = pr.rng_nm >= 6.0

    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.plot(tm, pr.rng_nm, color="#0f172a", lw=2.2, zorder=3)
    ax.fill_between(tm, 0, pr.rng_nm.max() * 1.05, where=out, color=C_BAD,
                    alpha=0.13, zorder=1)
    ax.axhline(8.0, color=C_MUTE, lw=1.1, ls=":")
    ax.axhline(6.0, color=C_BAD, lw=1.5, ls="--")
    ax.text(tm.max(), 8.12, "RADIUS_NM = 8해리 (페어링)", ha="right",
            va="bottom", fontsize=10, color="#475569")
    ax.text(tm.max(), 6.12, "SESSION_RADIUS_NM = 6해리 (세션화)", ha="right",
            va="bottom", fontsize=10, color=C_BAD)

    # 입력 시퀀스가 실제로 시작되는 지점 (hist_sec >= 600)
    ok = lb[lb.hist_sec >= 600]
    if len(ok):
        x_ok = (ok.t.iloc[0] - t0).total_seconds() / 60
        ax.axvline(x_ok, color=C_HI, lw=1.6)
        ax.text(x_ok + 0.6, pr.rng_nm.max() * 0.93,
                "여기부터 학습 샘플이 생긴다\n(세션 시작 + 이력 10분)",
                fontsize=10.5, color=C_HI, va="top")

    n_out = int(out.sum())
    ax.text(tm[out].mean(), pr.rng_nm.max() * 0.55,
            f"{n_out}프레임\n({n_out * 10 / 60:.0f}분)\n버려짐",
            fontsize=11, color=C_BAD, ha="center", va="center", weight="bold")

    ax.set_xlabel("경과 시간 (분)"); ax.set_ylabel("거리 (해리)")
    ax.set_ylim(0, pr.rng_nm.max() * 1.05)
    ax.set_title("④ 페어링 → 세션화  —  6해리 밖 접근 구간이 잘려 나간다",
                 fontsize=13, pad=12, loc="left")
    fig.text(0.5, -0.045,
             f"페어 378프레임 중 {n_out}프레임이 6해리 밖이라 세션에 들어가지 않는다. "
             "세션 시작 후 이력 10분이 더 필요해 첫 샘플은 그보다 늦게 나온다.\n"
             "전 세션 기준 이력 조건만으로 프레임의 29.6%가 탈락한다 — 미착수 과제.",
             ha="center", fontsize=10.5, color="#334155")
    save(fig, "4-session")


# --- 5. sessions -> labels : tau 와 등급 ----------------------------------------

def fig5() -> None:
    """tau 가 줄고 등급이 오른다. 등속직진은 마지막에야 반응한다."""
    d = con.execute(f"""SELECT t, rng_nm, tau_min, y_tau, cv_ytau
        FROM read_parquet({LAB}) WHERE sid='{SID}' ORDER BY t""").df()
    tm = (d.t - d.t.iloc[0]).dt.total_seconds().values / 60
    tau = d.tau_min.values

    fig, ax = plt.subplots(3, 1, figsize=(12, 7.2), sharex=True,
                           gridspec_kw={"height_ratios": [1.5, 1.15, 0.62],
                                        "hspace": 0.16})

    ax[0].plot(tm, d.rng_nm, color="#0f172a", lw=2.2)
    ax[0].set_ylabel("거리 (해리)")
    mn_i = int(np.argmin(d.rng_nm.values))
    ax[0].annotate(f"최근접 {d.rng_nm.values[mn_i]:.3f}해리 "
                   f"({d.rng_nm.values[mn_i] * 1852:.0f}m)",
                   xy=(tm[mn_i], d.rng_nm.values[mn_i]),
                   xytext=(tm[mn_i] + 7, 2.4), fontsize=10.5, color=C_BAD,
                   arrowprops=dict(arrowstyle="->", color=C_BAD, lw=1.3))
    ax[0].set_title(f"⑤ 세션화 → 라벨  —  τ 가 줄고 등급이 오른다   "
                    f"({SID})", fontsize=13, pad=12, loc="left")

    m = ~np.isnan(tau)
    ax[1].plot(tm[m], tau[m], color=C_HI, lw=2.4)
    for lv, lab, cc in [(15, "τ = 15분  →  Warning", GRADE_C[1]),
                        (5, "τ = 5분  →  Alarm", GRADE_C[2]),
                        (0, "τ = 0  →  진입", GRADE_C[3])]:
        ax[1].axhline(lv, color=cc, lw=1.4, ls="--")
        ax[1].text(tm.max(), lv + 0.4, lab, ha="right", va="bottom",
                   fontsize=9.5, color="#475569")
    ax[1].set_ylabel("τ  (분)")
    ax[1].set_ylim(-1.6, 17.5)
    ax[1].text(tm.max() * 0.52, 12.6,
               "τ 는 시계처럼 줄어든다 — 진입 시각이 정해져 있으므로",
               fontsize=10.5, color=C_HI, ha="left", va="center")
    ax[1].text(tm.max() * 0.30, 2.9,
               "τ = 0 유지 = 진입 상태 (히스테리시스 래칭)",
               fontsize=10, color="#475569", ha="left", va="center")

    for i, (arr, lab) in enumerate([(d.y_tau.values, "모델 정답 (τ 라벨)"),
                                    (d.cv_ytau.values, "등속직진 (CV)")]):
        y = 1 - i
        for g in range(4):
            mask = arr == g
            if mask.any():
                ax[2].fill_between(tm, y, y + 0.78, where=mask,
                                   color=GRADE_C[g], step="mid", lw=0)
        ax[2].text(-1.2, y + 0.39, lab, ha="right", va="center", fontsize=10.5)
    ax[2].set_ylim(-0.15, 1.95)
    ax[2].set_yticks([])
    ax[2].set_xlabel("경과 시간 (분)")
    ax[2].grid(visible=False)

    # CV 가 얼마나 늦는지
    f_m = tm[d.y_tau.values > 0][0]
    f_c = tm[d.cv_ytau.values > 0][0]
    ax[2].annotate("", xy=(f_m, 1.86), xytext=(f_c, 1.86),
                   arrowprops=dict(arrowstyle="<->", color=C_BAD, lw=1.6))
    ax[2].text((f_m + f_c) / 2, 1.9, f"CV 는 {f_c - f_m:.1f}분 늦게 반응",
               ha="center", va="bottom", fontsize=10.5, color=C_BAD, weight="bold")

    hs = [plt.Rectangle((0, 0), 1, 1, fc=GRADE_C[i]) for i in range(4)]
    ax[2].legend(hs, GRADE_N, loc="lower center", bbox_to_anchor=(0.5, -1.05),
                 ncol=4, frameon=False, fontsize=10)

    fig.text(0.5, -0.08,
             "모델이 배워야 할 것은 이 격차다. 등속직진은 \"이미 위험한 것\"만 알고 "
             "\"곧 위험해질 것\"은 못 잡는다.",
             ha="center", fontsize=10.5, color="#334155")
    save(fig, "5-label")


# --- 6. 전체 퍼널 --------------------------------------------------------------

def fig6() -> None:
    """272M 행이 4.5M 샘플이 되기까지."""
    rows = [("원본 항적", 272_821_126, "행 = AIS 수신 1건"),
            ("정제", 272_821_126, "행을 지우지 않는다 — 플래그만"),
            ("10초 격자", 141_586_570, "3초 관측을 10초로 재표본"),
            ("조우 후보 쌍", 70_480_072, "8해리 안에 상대가 없으면 쌍이 없다"),
            ("조우 세션 프레임", 48_228_670, "6해리·2분 조건 미달 탈락"),
            ("학습 샘플", 4_512_960, "stride 60초 — 인접 샘플 중복 제거")]
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    y = np.arange(len(rows))[::-1]
    v = np.array([r[1] for r in rows], dtype=float)
    cols = [C_MUTE] * (len(rows) - 1) + [C_HI]
    ax.barh(y, v, color=cols, height=0.62)
    for yi, (name, n, why) in zip(y, rows):
        ax.text(-v[0] * 0.015, yi, name, ha="right", va="center", fontsize=11.5)
        ax.text(n + v[0] * 0.012, yi + 0.14, f"{n:,}", ha="left", va="center",
                fontsize=11, weight="bold")
        ax.text(n + v[0] * 0.012, yi - 0.2, f"{100 * n / v[0]:.2f}%   {why}",
                ha="left", va="center", fontsize=9.5, color="#475569")
    ax.set_xlim(0, v[0] * 1.62)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xticks([]); ax.set_yticks([])
    ax.grid(visible=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("⑥ 전체  —  2억 7천만 행이 450만 샘플이 되기까지",
                 fontsize=13, pad=14, loc="left")
    fig.text(0.5, -0.03,
             "\"1.65%만 남았다\"는 오해다. 격자는 다운샘플링, 페어는 혼자 있는 배 제외, "
             "마지막은 중복 제거 — 버리는 것의 성격이 전부 다르다.",
             ha="center", fontsize=10.5, color="#334155")
    save(fig, "6-funnel")


FIGS = {"1": fig1, "2": fig2, "3": fig3, "4": fig4,
        "5": fig5, "6": fig6}

if __name__ == "__main__":
    keys = sys.argv[1:] or list(FIGS)
    for k in keys:
        print(f"[{k}]")
        FIGS[k]()
