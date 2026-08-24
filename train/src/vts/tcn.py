"""VTS TCN — 시퀀스 인코더 + 다중 지평 회귀.

LightGBM 이 CV 베이스라인을 못 이긴 원인이 '시간 정보 미사용'이었습니다
(상위 피처가 전부 _last, 변화율은 14위). TCN 은 60스텝을 직접 보므로
그 한계가 없습니다.

출력은 두 방식을 지원합니다.
  회귀   : 위험도 스칼라 1개. 임계 3개로 등급을 자름
  순서형 : 경계 3개의 이진 확률 P(y>0), P(y>1), P(y>2)  (--ordinal)

등급 4개를 나누는 칸막이는 3개이므로 출력이 3개입니다. 회귀는 하나의
스칼라를 자르므로 임계가 서로 얽히지만, 순서형은 경계마다 독립이라
pos_weight 로 희소 클래스를 직접 다루고 확률을 그대로 쓸 수 있습니다.

분할은 선박쌍 단위입니다. 같은 두 선박이 평균 6회 조우하므로
시간으로 자르면 학습에서 본 쌍이 검증에 나타나 성능이 부풀려집니다.

사용법
    python -m vts.tcn --label ytau --feat-set C --epochs 20 \
        --dataset data/dataset_hyst --ckpt-dir models/tcn_hyst_C \
        --out preds/tcn_hyst_C
    python -m vts.tcn --label ytau --feat-set C --eval-only \
        --dataset data/dataset_hyst --ckpt-dir models/tcn_hyst_C \
        --out preds/tcn_hyst_C
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ["session_2", "session_6", "session_9", "session_12"]
EVAL = ["session_4", "session_7", "session_11", "session_15"]
GRADES = ["평시", "Warning", "Alarm", "Emergency"]
BINARY = {"interp_own", "interp_tgt", "tcpa_valid", "present"}

# --- τ 직접 회귀 (--target tau) ----------------------------------------------
# 30분에서 자릅니다. 진입 샘플의 25.5% 가 이보다 멀고(최대 574분), 그 구간은
# 등급이 어차피 평시라 실용상 잃는 게 없습니다. 자르지 않으면 꼬리가 손실을
# 지배해 정작 경계 근처를 못 배웁니다.
TAU_MAX = 30.0
# u = TAU_MAX - tau 이므로 tau 15/5/0분 경계가 u 15/25/30 이 됩니다.
TAU_TH = np.array([TAU_MAX - 15.0, TAU_MAX - 5.0, TAU_MAX - 1e-6])

# 물리 지식을 단계적으로 넣어 어디서 개선이 멈추는지 봅니다.
#   A  항적만                    B  + 선박 제원(어떤 배인가)
#   C  + SV10 위험도(공식 판단)   D  + CV 예측(등속직진 미래)
# C 는 B 를 공식으로 압축한 형태입니다(Ds=3L, Ts=7.85L/SOG 가 길이를 씀).
# C>B 면 도메인 지식 주입이 유효, C<B 면 압축에서 정보 손실입니다.
FEAT_SETS = {
    "A": {"loa": False, "sv10": False, "cv": False},
    "B": {"loa": True,  "sv10": False, "cv": False},
    "C": {"loa": True,  "sv10": True,  "cv": False},
    "D": {"loa": True,  "sv10": True,  "cv": True},
}
LOA_FEATS = ("loa_own", "loa_tgt", "lb_own", "lb_tgt")
SV10_FEATS = ("sv10_own", "sv10_tgt")


def select_cols(spec: dict, fs: dict) -> tuple[list[int], list[int]]:
    """피처셋 -> (시퀀스 열, 정적 열) 인덱스. 재생성 없이 열만 고릅니다."""
    seq = [i for i, n in enumerate(spec["seq_feats"])
           if fs["sv10"] or n not in SV10_FEATS]
    st = [i for i, n in enumerate(spec["static_feats"])
          if (fs["loa"] or n not in LOA_FEATS)
          and (fs["cv"] or not n.startswith("cv_h"))]
    return seq, st


# ---- 데이터 ----------------------------------------------------------------

def pair_hash(own: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """방향 무관 선박쌍 해시. md5 로 실행 간 재현성 확보."""
    key = np.where(own < tgt, own + "|" + tgt, tgt + "|" + own)
    return np.array([int(hashlib.md5(k.encode()).hexdigest()[:8], 16) % 100
                     for k in key], dtype=np.int16)


class Enc(Dataset):
    """세션별 memmap 을 하나의 인덱스로 묶어 제공."""

    def __init__(self, ds: Path, names: list[str], mask_fn=None,
                 static_cols: list[int] | None = None,
                 seq_cols: list[int] | None = None,
                 appr_idx: int | None = None, label: str = "y",
                 target: str = "grade"):
        """appr_idx 가 주어지면 마지막 스텝 tcpa > 0 인 접근중 샘플만 남깁니다.

        나머지 55% 는 최근접점을 이미 지났거나 CPA 계산이 불가한 구간으로,
        CV 가 무조건 평시를 내고 실제로도 91~92% 가 평시입니다. 학습에서
        빼면 경보 클래스 비율이 2배가 되고, CV 가 맞히던 구간을 모델이
        망치는 손실도 사라집니다(96.6% -> 98.3%).

        label='ytau' 면 도달시간 라벨(N,) 을 (N,1) 로 실어 헤드가 하나가 됩니다.
        이때 CV 는 대응 베이스라인이 없어 더미(-1)로 둡니다 — label.py 가
        구간최대 기준 cv_h* 만 만들기 때문입니다.
        """
        self.X, self.S, self.Y, self.C, self.idx = [], [], [], [], []
        self.seq_cols = seq_cols
        for si, n in enumerate(names):
            d = ds / n
            if not d.exists():
                continue
            X = np.load(d / "X.npy", mmap_mode="r")
            S = np.load(d / "S.npy")
            if label == "ytau" and target == "tau":
                # 등급 대신 도달시간 자체를 맞힙니다. 부호를 뒤집어 담는 이유는
                # "클수록 급함"이라는 기존 규약을 지키기 위해서입니다 — cut/tune/
                # threshold.py 가 전부 오름차순 임계를 전제합니다.
                #   u = TAU_MAX - clip(tau, 0, TAU_MAX),  미진입(-1) -> u = 0
                # 되돌리면 tau_hat = TAU_MAX - u 라 분 단위로 바로 읽힙니다.
                TC = np.load(d / "TAU.npy").astype(np.float32)  # (N,2) [실측, CV]
                TC = np.where(TC < 0, TAU_MAX, np.minimum(TC, TAU_MAX))
                Y, C = TAU_MAX - TC[:, :1], TAU_MAX - TC[:, 1:]
            elif label == "ytau":
                YC = np.load(d / "YTAU.npy")     # (N,2) = [실측, CV]
                Y, C = YC[:, :1], YC[:, 1:]
            else:
                Y = np.load(d / "Y.npy")
                C = np.load(d / "CV.npy")
            M = pd.read_parquet(d / "meta.parquet")
            keep = (np.ones(len(X), bool) if mask_fn is None
                    else mask_fn(M))
            if appr_idx is not None:
                keep &= np.asarray(X[:, -1, appr_idx], dtype=np.float32) > 0
            if static_cols is not None:
                S = S[:, static_cols]
            self.X.append(X); self.S.append(S); self.Y.append(Y); self.C.append(C)
            rows = np.flatnonzero(keep)
            self.idx.append(np.stack([np.full(len(rows), si), rows], 1))
        self.idx = np.concatenate(self.idx) if self.idx else np.zeros((0, 2), int)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        s, r = self.idx[i]
        x = np.asarray(self.X[s][r], dtype=np.float32)
        if self.seq_cols is not None:
            x = x[:, self.seq_cols]
        return (x,
                self.S[s][r].astype(np.float32),
                self.Y[s][r].astype(np.float32),
                self.C[s][r].astype(np.int64))


def norm_stats(dsx: Enc, feats: list[str], n: int = 200_000):
    """학습셋에서만 채널별 평균/표준편차. 이진 채널은 정규화 제외."""
    k = min(n, len(dsx))
    sel = np.linspace(0, len(dsx) - 1, k).astype(int)
    buf = np.stack([dsx[i][0] for i in sel])            # (k, T, F)
    mu = buf.reshape(-1, buf.shape[-1]).mean(0)
    sd = buf.reshape(-1, buf.shape[-1]).std(0) + 1e-6
    for j, f in enumerate(feats):
        if f in BINARY:
            mu[j], sd[j] = 0.0, 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


# ---- 모델 ------------------------------------------------------------------

class ResBlock(nn.Module):
    """Dilated causal conv 2개 + residual. 미래 정보 차단은 우측 트림으로."""

    def __init__(self, cin: int, cout: int, k: int, d: int, p: float):
        super().__init__()
        self.pad = (k - 1) * d
        self.c1 = nn.Conv1d(cin, cout, k, dilation=d, padding=self.pad)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, dilation=d, padding=self.pad)
        self.b2 = nn.BatchNorm1d(cout)
        self.dp = nn.Dropout(p)
        self.sc = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        y = self.dp(F.gelu(self.b1(self.c1(x)[:, :, :-self.pad])))
        y = self.b2(self.c2(y)[:, :, :-self.pad])
        return F.gelu(y + self.sc(x))


class TCN(nn.Module):
    def __init__(self, n_feat: int, n_static: int, n_head: int,
                 ch: int = 64, dilations=(1, 2, 4, 8, 16), p: float = 0.1,
                 n_out: int = 1):
        super().__init__()
        self.stem = nn.Conv1d(n_feat, ch, 1)
        blocks, cin = [], ch
        for i, d in enumerate(dilations):
            cout = ch * 2 if i >= len(dilations) - 2 else ch
            blocks.append(ResBlock(cin, cout, 3, d, p))
            cin = cout
        self.blocks = nn.Sequential(*blocks)
        # 마지막 스텝(현재 상태)과 전체 평균을 함께 씀.
        # LightGBM 에서 _last 피처가 상위를 독점했으므로 pooling 만으론 희석됨.
        self.head = nn.Sequential(
            nn.Linear(cin * 2 + n_static, 128), nn.GELU(), nn.Dropout(p),
            nn.Linear(128, 64), nn.GELU(),
        )
        # n_out=1 회귀 / n_out=3 순서형(경계 3개)
        self.n_out = n_out
        self.out = nn.ModuleList([nn.Linear(64, n_out) for _ in range(n_head)])

    def forward(self, x, s):
        z = self.blocks(self.stem(x))
        z = torch.cat([z[:, :, -1], z.mean(-1), s], 1)
        z = self.head(z)
        o = torch.stack([h(z) for h in self.out], 1)     # (B, n_head, n_out)
        return o.squeeze(-1) if self.n_out == 1 else o


# ---- 순서형 ----------------------------------------------------------------

def to_binary(y: torch.Tensor, k: int = 3) -> torch.Tensor:
    """등급 -> 경계별 이진. y=2(Alarm) -> [1, 1, 0]."""
    th = torch.arange(k, device=y.device, dtype=y.dtype)
    return (y.unsqueeze(-1) > th).float()


def ord_to_grade(logit: np.ndarray, th: np.ndarray | None = None) -> np.ndarray:
    """경계별 확률 -> 등급. 0.5(또는 지정 임계)를 넘는 경계 수.

    단조성 위반(P(y>1) > P(y>0))이 나오면 누적최소로 정리합니다.
    """
    p = 1.0 / (1.0 + np.exp(-logit))
    p = np.minimum.accumulate(p, axis=-1)
    t = np.array([0.5, 0.5, 0.5]) if th is None else th
    return (p > t).sum(-1).astype(np.int8)


def tune_ord(logit: np.ndarray, y: np.ndarray, rounds: int = 3) -> np.ndarray:
    """경계별 임계를 좌표하강으로 탐색. 회귀와 달리 경계마다 독립."""
    th = np.array([0.5, 0.5, 0.5])
    best = macro_f1(y, ord_to_grade(logit, th))
    for _ in range(rounds):
        for k in range(3):
            for v in np.arange(0.05, 0.96, 0.05):
                t2 = th.copy(); t2[k] = v
                sc = macro_f1(y, ord_to_grade(logit, t2))
                if sc > best:
                    best, th = sc, t2
    return th


# ---- 임계값 ----------------------------------------------------------------

def cut(p: np.ndarray, th: np.ndarray) -> np.ndarray:
    return np.searchsorted(th, p).astype(np.int8)


def sel_miss(p: np.ndarray, y: np.ndarray) -> float:
    """경보율을 실제와 맞췄을 때의 누락률 — 에폭 선택용 지표.

    기존 선택 기준은 검증 MAE 였습니다. 평시가 80% 라 MAE 는 사실상 평시
    성능이고, 경보 구간을 더 잘 잡지만 평시에서 미세하게 손해 보는 에폭이
    버려집니다. 실제로 B/C 학습에서 채택 에폭과 탈락 에폭의 MAE 차이가
    0.001 수준이었는데, 그 차이가 누락률에서 뭘 뜻하는지는 확인된 적이
    없었습니다.

    여기서는 "실제 경보 건수만큼만 경보를 낸다"고 강제한 뒤 몇 건을
    놓치는지 셉니다. 점수의 순위만 쓰므로 임계를 따로 정할 필요가 없고,
    경보율을 0.5/1/2 배로 바꿔가며 평균해 특정 운용점에 치우치지 않습니다.

    낮을수록 좋습니다(MAE 와 방향이 같아 조기종료 로직을 그대로 씁니다).
    """
    p, y = np.asarray(p).ravel(), np.asarray(y).ravel()
    al = y > 0
    if not al.any():
        return 1.0
    q = float(al.mean())
    out = []
    for k in (0.5, 1.0, 2.0):
        th = np.quantile(p, 1.0 - min(q * k, 1.0))
        out.append(float((p[al] < th).mean()))
    return float(np.mean(out))


def macro_f1(y: np.ndarray, g: np.ndarray) -> float:
    f = []
    for k in range(4):
        ty, tp = y == k, g == k
        n = (ty & tp).sum()
        r, pr = n / max(ty.sum(), 1), n / max(tp.sum(), 1)
        f.append(0.0 if r + pr == 0 else 2 * r * pr / (r + pr))
    return float(np.mean(f))


def tune(p: np.ndarray, y: np.ndarray, rounds: int = 3,
         th0: np.ndarray | None = None, top: float = 2.95,
         step: float = 0.05) -> np.ndarray:
    """임계 좌표하강. 기본은 등급 회귀(0~3) 범위이고, τ 회귀는 0~TAU_MAX 라
    시작점과 상한을 바깥에서 넘겨야 합니다."""
    th = np.array([0.5, 1.5, 2.5]) if th0 is None else np.asarray(th0, float)
    best = macro_f1(y, cut(p, th))
    for _ in range(rounds):
        for k in range(3):
            lo = th[k - 1] + step if k > 0 else step
            hi = th[k + 1] - step if k < 2 else top
            for v in np.arange(lo, hi + 1e-9, step):
                t2 = th.copy(); t2[k] = v
                s = macro_f1(y, cut(p, t2))
                if s > best:
                    best, th = s, t2
    return th


# ---- 학습 ------------------------------------------------------------------

def amp_ctx(dev: str, on: bool):
    """bf16 autocast. Ampere 이상은 bf16 이 fp32 와 지수 범위가 같아
    GradScaler 없이 안전합니다. 3080 Ti 측정에서 GPU 사용률이 99% 였으므로
    (데이터 로딩이 아니라) 연산이 병목이고, Tensor Core 가 직접 효과를 냅니다."""
    if not on or dev != "cuda":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16)


@torch.no_grad()
def infer(model, dl, mu, sd, dev, amp: bool = False):
    model.eval()
    P, Y, C = [], [], []
    for x, s, y, c in dl:
        x = ((x.to(dev, non_blocking=True) - mu) / sd).transpose(1, 2)
        with amp_ctx(dev, amp):
            o = model(x, s.to(dev, non_blocking=True))
        P.append(o.float().cpu().numpy())
        Y.append(y.numpy()); C.append(c.numpy())
    return np.concatenate(P), np.concatenate(Y), np.concatenate(C)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--dataset", default=None,
                    help="학습셋 디렉터리. 기본 <data-dir>/dataset")
    ap.add_argument("--out", default=str(ROOT / "preds" / "tcn"))
    ap.add_argument("--ckpt-dir", default=str(ROOT / "models" / "tcn"))
    ap.add_argument("--train", nargs="+", default=TRAIN)
    ap.add_argument("--eval", nargs="+", default=EVAL)
    ap.add_argument("--valid-pct", type=int, default=85)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-amp", action="store_true",
                    help="bf16 autocast 끄기 (기본은 켬)")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile. 첫 에폭에 컴파일 시간이 붙습니다")
    ap.add_argument("--feat-set", choices=list(FEAT_SETS), default="B",
                    help="A 항적만 / B +제원 / C +SV10위험도 / D +CV예측")
    ap.add_argument("--label", choices=["y", "ytau"], default="y",
                    help="y 구간최대(N,H) / ytau 도달시간(N,)")
    ap.add_argument("--target", choices=["grade", "tau"], default="grade",
                    help="grade 등급을 실수로 회귀 / tau 도달시간(분)을 직접 회귀. "
                         "tau 는 --label ytau 에서만")
    ap.add_argument("--no-static-cv", action="store_true",
                    help="[구] 정적 cv_h* 제외. --feat-set 이 우선")
    ap.add_argument("--approaching-only", action="store_true",
                    help="tcpa>0 인 접근중 구간만 학습 (나머지는 추론 시 평시)")
    ap.add_argument("--ordinal", action="store_true",
                    help="순서형 이진분류(경계 3개). 기본은 회귀")
    ap.add_argument("--pos-weight", type=float, nargs=3, default=[1.0, 2.0, 4.0],
                    help="순서형 경계별 양성 가중치. 상위 경계일수록 희소")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--class-weight", type=float, nargs=4, default=None,
                    metavar=("평시", "W", "A", "E"),
                    help="등급별 손실 가중. 기본 없음(=전부 1). 회귀 경로 전용")
    ap.add_argument("--asym", type=float, nargs=2, default=None,
                    metavar=("과소", "과대"),
                    help="예측이 정답보다 낮을 때/높을 때 손실 가중. 기본 없음"
                         "(=1:1 대칭). --class-weight 와 함께 곱해서 씀. 회귀 경로 전용")
    ap.add_argument("--select", choices=["mae", "miss"], default="mae",
                    help="에폭 선택 기준. mae 는 평시 80%% 에 지배되므로 "
                         "miss(경보율 맞춘 누락률) 권장. 기본값은 기존 재현용")
    a = ap.parse_args()

    ds = Path(a.dataset) if a.dataset else Path(a.data_dir) / "dataset"
    spec = json.loads((ds / "spec.json").read_text())
    hs_all, feats_all = spec["horizons"], spec["seq_feats"]
    fs = dict(FEAT_SETS[a.feat_set])
    if a.no_static_cv:
        fs["cv"] = False
    qcols, scols = select_cols(spec, fs)
    feats = [feats_all[i] for i in qcols]
    # ytau 는 지평이 하나로 합쳐진 라벨이라 헤드도 하나입니다.
    hs = hs_all if a.label == "y" else ["tau"]
    tau_reg = a.target == "tau"
    if tau_reg and a.label != "ytau":
        print("[error] --target tau 는 --label ytau 에서만", file=sys.stderr)
        return 1
    # miss 는 등급 라벨(0~3) 위에서만 정의됩니다. 다른 경로에서 NaN 이 되면
    # "vl < best" 가 늘 거짓이라 체크포인트가 조용히 안 남습니다.
    if a.select == "miss" and (a.label != "ytau" or tau_reg or a.ordinal):
        print("[error] --select miss 는 --label ytau 회귀에서만 "
              "(--target tau / --ordinal 과 함께 못 씁니다)", file=sys.stderr)
        return 1
    # 가중은 y 를 등급 인덱스로 씁니다. tau 회귀의 y 는 연속량(u)이라 무의미하고,
    # ordinal 은 pos_weight 가 따로 있습니다.
    if a.class_weight and (a.label != "ytau" or tau_reg or a.ordinal):
        print("[error] --class-weight 는 --label ytau 회귀에서만", file=sys.stderr)
        return 1
    if a.asym and (a.label != "ytau" or tau_reg or a.ordinal):
        print("[error] --asym 은 --label ytau 회귀에서만", file=sys.stderr)
        return 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0); np.random.seed(0)
    amp = not a.no_amp and dev == "cuda"
    if dev == "cuda":
        # 입력 크기가 고정(B,F,60)이라 cudnn 이 알고리즘을 한 번만 고르면 됩니다.
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ai = feats_all.index("tcpa_min") if a.approaching_only else None
    mk = lambda lo, hi: (lambda M: (pair_hash(M.ship_own.to_numpy(),
                                              M.ship_tgt.to_numpy()) >= lo)
                         & (pair_hash(M.ship_own.to_numpy(),
                                      M.ship_tgt.to_numpy()) < hi))
    tr_ds = Enc(ds, a.train, mk(0, a.valid_pct), scols, qcols, ai, a.label, a.target)
    va_ds = Enc(ds, a.train, mk(a.valid_pct, 100), scols, qcols, ai, a.label, a.target)
    print(f"device {dev}   학습 {len(tr_ds):,}   검증 {len(va_ds):,}")
    print(f"피처셋 {a.feat_set}  시퀀스 {len(qcols)}/{len(feats_all)}  "
          f"정적 {len(scols)}/{len(spec['static_feats'])}   "
          f"라벨 {a.label}({len(hs)}개 헤드)   "
          f"{'순서형' if a.ordinal else '회귀'}"
          + ("   [접근중만]" if a.approaching_only else ""))

    ckf = Path(a.ckpt) if a.ckpt else Path(a.ckpt_dir) / "best.pt"
    if a.eval_only and ckf.exists():
        # 학습 때 쓴 통계를 그대로 씁니다. 200k 샘플 재스캔(약 1분)이 빠지고,
        # 무엇보다 정규화가 체크포인트와 어긋날 여지가 없습니다.
        _c = torch.load(ckf, map_location="cpu", weights_only=False)
        mu_np, sd_np = _c["mu"], _c["sd"]
    else:
        mu_np, sd_np = norm_stats(tr_ds, feats)
    mu = torch.tensor(mu_np, device=dev)
    sd = torch.tensor(sd_np, device=dev)

    n_out = 3 if a.ordinal else 1
    model = TCN(len(feats), len(scols), len(hs), a.channels,
                p=a.dropout, n_out=n_out).to(dev)
    pw = torch.tensor(a.pos_weight, device=dev) if a.ordinal else None
    n_par = sum(p.numel() for p in model.parameters())
    print(f"파라미터 {n_par:,}   batch {a.batch}   "
          f"{'bf16' if amp else 'fp32'}{'  compile' if a.compile else ''}")
    if a.compile:
        model = torch.compile(model)

    ck = Path(a.ckpt_dir); ck.mkdir(parents=True, exist_ok=True)
    dlk = dict(num_workers=a.workers, pin_memory=(dev == "cuda"),
               persistent_workers=a.workers > 0, prefetch_factor=4)
    dl_tr = DataLoader(tr_ds, a.batch, shuffle=True, drop_last=True, **dlk)
    dl_va = DataLoader(va_ds, a.batch * 2, **dlk)

    cw = (torch.tensor(a.class_weight, device=dev, dtype=torch.float32)
          if a.class_weight else None)
    if cw is not None:
        print(f"등급 가중  평시 {cw[0]:.2f}  W {cw[1]:.2f}  "
              f"A {cw[2]:.2f}  E {cw[3]:.2f}")
    aw = (torch.tensor(a.asym, device=dev, dtype=torch.float32)
          if a.asym else None)
    if aw is not None:
        print(f"비대칭 가중  과소 {aw[0]:.2f}  과대 {aw[1]:.2f}")

    if not a.eval_only:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        sch = torch.optim.lr_scheduler.OneCycleLR(
            opt, a.lr, epochs=a.epochs, steps_per_epoch=len(dl_tr), pct_start=0.05)
        best, bad = 1e9, 0
        for ep in range(1, a.epochs + 1):
            model.train(); tot = n = 0; t0 = time.time()
            for x, s, y, _ in dl_tr:
                x = ((x.to(dev, non_blocking=True) - mu) / sd).transpose(1, 2)
                y = y.to(dev, non_blocking=True)
                with amp_ctx(dev, amp):
                    o = model(x, s.to(dev, non_blocking=True))
                    if a.ordinal:
                        loss = F.binary_cross_entropy_with_logits(
                            o, to_binary(y), pos_weight=pw)
                    elif cw is None and aw is None:
                        loss = F.smooth_l1_loss(o, y)
                    else:
                        # 등급별 가중(cw) — 평시가 83.5% 라 가중이 없으면 예측이
                        # 0 쪽으로 끌려갑니다(Warning 목표 1 의 예측 중앙값이
                        # 0.36 까지 눌림). 실측 결과 수축은 폈지만 순위분리력은
                        # 안 좋아져 재현율 개선은 못 얻었습니다 — 임계 조정으로도
                        # 만들 수 있는 효과였다는 뜻입니다.
                        #
                        # 비대칭 가중(aw) — cw 와 다른 축입니다. "어느 등급인가"가
                        # 아니라 "어느 방향으로 틀렸는가" 를 봅니다. 과소예측
                        # (o<y) 은 임계 이후 누락으로, 과대예측(o>y) 은 오경보로
                        # 이어지므로 원칙적으로 더 맞는 축입니다.
                        #
                        # 다만 한계가 있습니다 — y=0(평시) 인데 DCPA 가 실제로
                        # 0.5nm 안까지 붙었던 "니어미스" 프레임은 과대예측이
                        # 아니라 회피기동으로 라벨이 사후에 0 이 된 경우일
                        # 수 있는데, 이 손실은 그 구분을 못 합니다. 원거리
                        # 프레임과 니어미스 프레임을 똑같이 "과대예측=나쁨"
                        # 으로 벌합니다. sign(o-y) 는 detach — 가중치는 어느
                        # 방향인지만 보고, 그 자체가 그래디언트 경로가 되면
                        # 안 됩니다(가중치를 통한 우회 경로로 손실이 왜곡되지
                        # 않도록 — huber 항의 매끄러운 미분만 남깁니다).
                        w = torch.ones_like(y)
                        if cw is not None:
                            w = w * cw[y.long().clamp(0, 3)]
                        if aw is not None:
                            under = (o.detach() - y) < 0
                            w = w * torch.where(under, aw[0], aw[1])
                        loss = (F.smooth_l1_loss(o, y, reduction="none")
                                * w).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step()
                tot += loss.item() * len(x); n += len(x)
            P, Y, _ = infer(model, dl_va, mu, sd, dev, amp)
            G = (np.stack([ord_to_grade(P[:, i]) for i in range(len(hs))], 1)
                 if a.ordinal else P)
            mae = float(np.abs(G - Y).mean())
            # 두 기준을 항상 함께 찍습니다. 어느 에폭에서 둘이 엇갈리는지
            # 로그만 보고도 알 수 있어야 선택 기준 변경을 검증할 수 있습니다.
            ms = (sel_miss(P[:, 0], Y[:, 0])
                  if (a.label == "ytau" and not tau_reg and not a.ordinal)
                  else float("nan"))
            vl = ms if a.select == "miss" else mae
            print(f"  ep{ep:>3}  train {tot / n:.5f}  valid MAE {mae:.5f}  "
                  f"누락 {ms:.5f}  {time.time() - t0:.0f}s"
                  + ("  <-선택기준" if a.select == "miss" else ""))
            if vl < best - 1e-5:
                best, bad = vl, 0
                # compile 하면 키에 _orig_mod. 가 붙습니다. 벗겨서 저장해야
                # compile 없이도 같은 체크포인트를 읽을 수 있습니다.
                w = {k.replace("_orig_mod.", ""): v
                     for k, v in model.state_dict().items()}
                torch.save({"model": w, "mu": mu_np, "sd": sd_np,
                            "scols": scols, "args": vars(a)}, ck / "best.pt")
            else:
                bad += 1
                if bad >= a.patience:
                    print(f"  early stop (patience {a.patience})")
                    break

    sd_ck = torch.load(a.ckpt or ck / "best.pt", map_location=dev, weights_only=False)
    (model._orig_mod if a.compile else model).load_state_dict(sd_ck["model"])

    P, Y, C = infer(model, dl_va, mu, sd, dev, amp)
    ths = []
    print("\n검증 (선박쌍 분할)")
    for i, h in enumerate(hs):
        if a.ordinal:
            th = tune_ord(P[:, i], Y[:, i]); g = ord_to_grade(P[:, i], th)
        elif tau_reg:
            # 등급 경계를 u 공간에서 잡습니다. tau 15/5/0분 = u 15/25/30.
            yg = cut(Y[:, i], TAU_TH)
            th = tune(P[:, i], yg, th0=TAU_TH, top=TAU_MAX - 0.1, step=0.25)
            g = cut(P[:, i], th)
        else:
            th = tune(P[:, i], Y[:, i]); g = cut(P[:, i], th)
        ths.append(th)
        yi = cut(Y[:, i], TAU_TH) if tau_reg else Y[:, i]
        ci = cut(C[:, i], TAU_TH) if tau_reg else C[:, i]
        mm = yi != ci
        print(f"  H={str(h):>4}  정확도 {100 * (g == yi).mean():5.2f}%  "
              f"CV {100 * (ci == yi).mean():5.2f}%  "
              f"macroF1 {macro_f1(yi, g):.4f}  "
              f"불일치구간 {100 * (g[mm] == yi[mm]).mean():5.2f}%  "
              f"임계 {np.round(th, 2)}")
        if tau_reg:
            # 회귀의 본래 목적. 실제 진입한 구간에서 몇 분 틀렸나.
            e = Y[:, i] > 0
            err = np.abs((TAU_MAX - P[e, i]) - (TAU_MAX - Y[e, i]))
            print(f"           τ 오차  n {int(e.sum()):,}  MAE {err.mean():.2f}분  "
                  f"중앙 {np.median(err):.2f}분  p90 {np.percentile(err, 90):.2f}분"
                  f"   (임계를 분으로 읽으면 {np.round(TAU_MAX - th[::-1], 2)})")
    (ck / "thresholds.json").write_text(json.dumps(
        {"mode": "ordinal" if a.ordinal else "regression",
         "feat_set": a.feat_set, "label": a.label, "target": a.target,
         "tau_max": TAU_MAX if tau_reg else None,
         "seq_cols": qcols, "static_cols": scols,
         "thresholds": [t.tolist() for t in ths]}, ensure_ascii=False))

    # 검증셋 원출력. 임계를 다시 잡으려면 등급이 아니라 자르기 전 값이
    # 필요합니다. idx 는 (세션인덱스, 행) 이라 meta 를 되찾을 수 있습니다.
    # Y/C 는 등급으로 저장합니다. threshold.py 가 평가셋에서는 YTAU.npy(등급)를
    # 읽으므로 검증셋도 같은 자여야 합니다. τ 회귀는 Y 가 0~TAU_MAX 실수라
    # 그대로 int8 로 캐스팅하면 "u>0" 이 전부 경보로 읽혀 임계 선택이 망가집니다.
    Yv = cut(Y, TAU_TH) if tau_reg else Y
    Cv = cut(C, TAU_TH) if tau_reg else C
    np.savez_compressed(ck / "valid_raw.npz", P=P.astype(np.float32),
                        Y=Yv.astype(np.int8), C=Cv.astype(np.int8),
                        idx=va_ds.idx.astype(np.int32),
                        sessions=np.array(a.train))

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ti = feats.index("tcpa_min")
    for n in a.eval:
        # 평가는 항상 전체 구간. 열 선택은 학습과 같아야 합니다.
        e = Enc(ds, [n], None, scols, qcols, None, a.label, a.target)
        if len(e) == 0:
            continue
        dl = DataLoader(e, a.batch * 2, num_workers=a.workers)
        Pe, _, _ = infer(model, dl, mu, sd, dev, amp)
        G = np.stack([ord_to_grade(Pe[:, i], ths[i]) if a.ordinal
                       else cut(Pe[:, i], ths[i]) for i in range(len(hs))], 1)
        if a.approaching_only:
            Xn = np.load(ds / n / "X.npy", mmap_mode="r")
            appr = np.asarray(Xn[:, -1, ti], dtype=np.float32) > 0
            G[~appr] = 0                        # 통과후/CPA불가는 평시
        np.save(out / f"{n}.npy", G.astype(np.int8))
        np.save(out / f"{n}_raw.npy", Pe.astype(np.float32))
        print(f"  {n}: 예측 저장 {G.shape}"
              + (f"  (접근중 {100 * appr.mean():.1f}%)" if a.approaching_only else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())