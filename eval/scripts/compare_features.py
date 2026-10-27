"""학습셋 피처 분포 비교 — 공식 평가 세션(옛 원본) vs 새 세션(AIS 원문).

모델 입력(X: N×60×18, S: N×12)을 세션 묶음마다 표본으로 뽑아 분위·평균을 나란히 냅니다.
시퀀스 피처는 마지막 스텝 값과 윈도우 평균 둘 다 봅니다(보간·결측 비율은 윈도우 단위가 의미).

사용: python -I compare_features.py NAME=DATASET_DIR:sess,sess ...
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
groups = {}
for arg in sys.argv[1:]:
    name, rest = arg.split('=', 1)
    d, ss = rest.split(':', 1)
    groups[name] = (Path(d), [x for x in ss.split(',') if x])

spec = json.loads((next(iter(groups.values()))[0] / 'spec.json').read_text())
qf, sf = spec['seq_feats'], spec['static_feats']
stats = {}
for name, (d, ss) in groups.items():
    Xs, Ss, Ys, n_tot = [], [], [], 0
    for s in ss:
        X = np.load(d / s / 'X.npy', mmap_mode='r')
        S = np.load(d / s / 'S.npy')
        Y = np.load(d / s / 'YTAU.npy')[:, 0]
        n_tot += len(X)
        k = min(len(X), 40000)
        idx = np.sort(rng.choice(len(X), k, replace=False))
        Xs.append(np.asarray(X[idx], dtype=np.float32))
        Ss.append(S[idx])
        Ys.append(Y)
    X, S, Y = np.concatenate(Xs), np.concatenate(Ss), np.concatenate(Ys)
    pres = X[:, :, qf.index('present')] > 0.5
    r = {'표본 수': f'{n_tot:,}', '등급 W/A/E %': '/'.join(f'{100 * (Y == g).mean():.2f}' for g in (1, 2, 3)),
         'present 윈도우 평균': X[:, :, qf.index('present')].mean()}
    for f in ('interp_own', 'interp_tgt', 'gap_max', 'tcpa_valid'):
        v = X[:, :, qf.index(f)]
        r[f'{f} (실재 스텝 평균)'] = v[pres].mean()
    gm = X[:, -1, qf.index('gap_max')]
    for q in (50, 90, 99):
        r[f'gap_max 마지막 p{q}'] = np.percentile(gm, q)
    for f in ('rng_nm', 'dcpa_nm', 'rel_speed', 'sog_own', 'sog_tgt'):
        v = X[:, -1, qf.index(f)]
        r[f'{f} 마지막 p10/50/90'] = '/'.join(f'{x:.2f}' for x in np.percentile(v, [10, 50, 90]))
    for f in ('loa_own', 'lb_own'):
        v = S[:, sf.index(f)]
        r[f'{f} p10/50/90 (0=결측 {100 * (v == 0).mean():.1f}%)'] = '/'.join(f'{x:.2f}' for x in np.percentile(v, [10, 50, 90]))
    ecm = S[:, :6].argmax(1)
    r['조우유형 NA/SF/OT/CR/HO/AM %'] = '/'.join(f'{100 * (ecm == k).mean():.0f}' for k in range(6))
    stats[name] = r

df = pd.DataFrame(stats)
pd.set_option('display.width', 250)
pd.set_option('display.max_colwidth', 40)
print(df.to_string(float_format=lambda x: f'{x:.3f}'))
