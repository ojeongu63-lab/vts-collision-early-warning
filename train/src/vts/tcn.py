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
    python -m vts.tcn --epochs 20
    python -m vts.tcn --channels 128 --no-static-cv
    python -m vts.tcn --eval-only --ckpt models/tcn/best.pt
"""

from __future__ import annotations

import argparse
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
                 appr_idx: int | None = None):
        """appr_idx 가 주어지면 마지막 스텝 tcpa > 0 인 접근중 샘플만 남깁니다.

        나머지 55% 는 최근접점을 이미 지났거나 CPA 계산이 불가한 구간으로,
        CV 가 무조건 평시를 내고 실제로도 91~92% 가 평시입니다. 학습에서
        빼면 경보 클래스 비율이 2배가 되고, CV 가 맞히던 구간을 모델이
        망치는 손실도 사라집니다(96.6% -> 98.3%).
        """
        self.X, self.S, self.Y, self.C, self.idx = [], [], [], [], []
        for si, n in enumerate(names):
            d = ds / n
            if not d.exists():
                continue
            X = np.load(d / "X.npy", mmap_mode="r")
            S = np.load(d / "S.npy")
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
        return (np.asarray(self.X[s][r], dtype=np.float32),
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


def macro_f1(y: np.ndarray, g: np.ndarray) -> float:
    f = []
    for k in range(4):
        ty, tp = y == k, g == k
        n = (ty & tp).sum()
        r, pr = n / max(ty.sum(), 1), n / max(tp.sum(), 1)
        f.append(0.0 if r + pr == 0 else 2 * r * pr / (r + pr))
    return float(np.mean(f))


def tune(p: np.ndarray, y: np.ndarray, rounds: int = 3) -> np.ndarray:
    th = np.array([0.5, 1.5, 2.5])
    best = macro_f1(y, cut(p, th))
    for _ in range(rounds):
        for k in range(3):
            lo = th[k - 1] + 0.05 if k > 0 else 0.05
            hi = th[k + 1] - 0.05 if k < 2 else 2.95
            for v in np.arange(lo, hi + 1e-9, 0.05):
                t2 = th.copy(); t2[k] = v
                s = macro_f1(y, cut(p, t2))
                if s > best:
                    best, th = s, t2
    return th


# ---- 학습 ------------------------------------------------------------------

@torch.no_grad()
def infer(model, dl, mu, sd, dev):
    model.eval()
    P, Y, C = [], [], []
    for x, s, y, c in dl:
        x = ((x.to(dev) - mu) / sd).transpose(1, 2)
        P.append(model(x, s.to(dev)).float().cpu().numpy())
        Y.append(y.numpy()); C.append(c.numpy())
    return np.concatenate(P), np.concatenate(Y), np.concatenate(C)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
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
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-static-cv", action="store_true",
                    help="정적 cv_h* 4개 제외 (LightGBM 에선 빼도 동일했음)")
    ap.add_argument("--approaching-only", action="store_true",
                    help="tcpa>0 인 접근중 구간만 학습 (나머지는 추론 시 평시)")
    ap.add_argument("--ordinal", action="store_true",
                    help="순서형 이진분류(경계 3개). 기본은 회귀")
    ap.add_argument("--pos-weight", type=float, nargs=3, default=[1.0, 2.0, 4.0],
                    help="순서형 경계별 양성 가중치. 상위 경계일수록 희소")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()

    ds = Path(a.data_dir) / "dataset"
    spec = json.loads((ds / "spec.json").read_text())
    hs, feats = spec["horizons"], spec["seq_feats"]
    stf = spec["static_feats"]
    scols = ([i for i, n in enumerate(stf) if not n.startswith("cv_h")]
             if a.no_static_cv else list(range(len(stf))))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0); np.random.seed(0)

    ai = feats.index("tcpa_min") if a.approaching_only else None
    tr_ds = Enc(ds, a.train, lambda M: pair_hash(M.ship_own.to_numpy(),
                                                 M.ship_tgt.to_numpy()) < a.valid_pct,
                scols, ai)
    va_ds = Enc(ds, a.train, lambda M: pair_hash(M.ship_own.to_numpy(),
                                                 M.ship_tgt.to_numpy()) >= a.valid_pct,
                scols, ai)
    print(f"device {dev}   학습 {len(tr_ds):,}   검증 {len(va_ds):,}   "
          f"정적 {len(scols)}개   "
          f"{'순서형' if a.ordinal else '회귀'}"
          + ("   [접근중만]" if a.approaching_only else ""))

    mu_np, sd_np = norm_stats(tr_ds, feats)
    mu = torch.tensor(mu_np, device=dev)
    sd = torch.tensor(sd_np, device=dev)

    n_out = 3 if a.ordinal else 1
    model = TCN(len(feats), len(scols), len(hs), a.channels,
                p=a.dropout, n_out=n_out).to(dev)
    pw = torch.tensor(a.pos_weight, device=dev) if a.ordinal else None
    n_par = sum(p.numel() for p in model.parameters())
    print(f"파라미터 {n_par:,}")

    ck = Path(a.ckpt_dir); ck.mkdir(parents=True, exist_ok=True)
    dl_tr = DataLoader(tr_ds, a.batch, shuffle=True, num_workers=a.workers,
                       pin_memory=(dev == "cuda"), drop_last=True)
    dl_va = DataLoader(va_ds, a.batch * 2, num_workers=a.workers,
                       pin_memory=(dev == "cuda"))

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
                o = model(x, s.to(dev))
                loss = (F.binary_cross_entropy_with_logits(
                            o, to_binary(y), pos_weight=pw)
                        if a.ordinal else F.smooth_l1_loss(o, y))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step()
                tot += loss.item() * len(x); n += len(x)
            P, Y, _ = infer(model, dl_va, mu, sd, dev)
            G = (np.stack([ord_to_grade(P[:, i]) for i in range(len(hs))], 1)
                 if a.ordinal else P)
            vl = float(np.abs(G - Y).mean())
            print(f"  ep{ep:>3}  train {tot / n:.5f}  valid MAE {vl:.5f}  "
                  f"{time.time() - t0:.0f}s")
            if vl < best - 1e-5:
                best, bad = vl, 0
                torch.save({"model": model.state_dict(), "mu": mu_np, "sd": sd_np,
                            "scols": scols, "args": vars(a)}, ck / "best.pt")
            else:
                bad += 1
                if bad >= a.patience:
                    print(f"  early stop (patience {a.patience})")
                    break

    sd_ck = torch.load(a.ckpt or ck / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(sd_ck["model"])

    P, Y, C = infer(model, dl_va, mu, sd, dev)
    ths = []
    print("\n검증 (선박쌍 분할)")
    for i, h in enumerate(hs):
        if a.ordinal:
            th = tune_ord(P[:, i], Y[:, i]); g = ord_to_grade(P[:, i], th)
        else:
            th = tune(P[:, i], Y[:, i]); g = cut(P[:, i], th)
        ths.append(th)
        mm = Y[:, i] != C[:, i]
        print(f"  H={h:>2}  정확도 {100 * (g == Y[:, i]).mean():5.2f}%  "
              f"CV {100 * (C[:, i] == Y[:, i]).mean():5.2f}%  "
              f"macroF1 {macro_f1(Y[:, i], g):.4f}  "
              f"불일치구간 {100 * (g[mm] == Y[:, i][mm]).mean():5.2f}%  "
              f"임계 {np.round(th, 2)}")
    (ck / "thresholds.json").write_text(json.dumps(
        {"mode": "ordinal" if a.ordinal else "regression",
         "thresholds": [t.tolist() for t in ths]}, ensure_ascii=False))

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ti = feats.index("tcpa_min")
    for n in a.eval:
        e = Enc(ds, [n], None, scols)          # 평가는 항상 전체 구간
        if len(e) == 0:
            continue
        dl = DataLoader(e, a.batch * 2, num_workers=a.workers)
        Pe, _, _ = infer(model, dl, mu, sd, dev)
        G = np.stack([ord_to_grade(Pe[:, i], ths[i]) if a.ordinal
                       else cut(Pe[:, i], ths[i]) for i in range(len(hs))], 1)
        if a.approaching_only:
            Xn = np.load(ds / n / "X.npy", mmap_mode="r")
            appr = np.asarray(Xn[:, -1, ti], dtype=np.float32) > 0
            G[~appr] = 0                        # 통과후/CPA불가는 평시
        np.save(out / f"{n}.npy", G.astype(np.int8))
        print(f"  {n}: 예측 저장 {G.shape}"
              + (f"  (접근중 {100 * appr.mean():.1f}%)" if a.approaching_only else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())