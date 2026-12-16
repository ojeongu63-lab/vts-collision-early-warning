"""운용 모델(models/tcn_B_actual)로 임의 학습셋 세션을 추론 — 체크포인트·임계는 읽기만 합니다.

vts.tcn --eval-only 는 검증셋을 다시 돌려 models/<ck>/thresholds.json·valid_raw.npz 를 덮어쓰므로,
같은 계산(Enc → 체크포인트 정규화 → TCN → cut)을 평가 세션에만 수행합니다.
출력: OUT/<세션>.npy (운용 임계 [thresholds_op.json] 등급, int8), OUT/<세션>_raw.npy (원출력)

사용: python -I scripts/predict_sessions.py VTS DATASET_DIR OUT_DIR SESSION...
    VTS = 모델·코드가 있는 train/ (보통 ../train). 평가 표본·출력은 이 폴더 쪽 경로
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

vts_root, ds, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sessions = sys.argv[4:]
sys.path.insert(0, str(vts_root / 'src'))
from vts.tcn import FEAT_SETS, TCN, Enc, cut, infer, select_cols  # noqa: E402

ck_dir = vts_root / 'models/tcn_B_actual'
spec = json.loads((ds / 'spec.json').read_text())
ck = torch.load(ck_dir / 'best.pt', map_location='cpu', weights_only=False)
args = ck['args']
qcols, scols = select_cols(spec, FEAT_SETS[args['feat_set']])
assert list(scols) == list(ck['scols']), '정적 열이 체크포인트와 다릅니다'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
amp = not args['no_amp'] and dev == 'cuda'          # 학습·공식 추론과 같은 설정
model = TCN(len(qcols), len(scols), 1, args['channels'], p=args['dropout'], n_out=1).to(dev)
model.load_state_dict(ck['model'])
mu = torch.tensor(ck['mu'], device=dev)
sd = torch.tensor(ck['sd'], device=dev)
th = np.asarray(json.loads((ck_dir / 'thresholds_op.json').read_text())['thresholds'], float)
print(f'device {dev} amp {amp}  운용 임계 {th}')
out.mkdir(parents=True, exist_ok=True)
for n in sessions:
    e = Enc(ds, [n], None, scols, qcols, None, 'grade')
    if len(e) == 0:
        print(f'  {n}: 표본 없음')
        continue
    P, _, _ = infer(model, DataLoader(e, 2048, num_workers=8), mu, sd, dev, amp)
    G = cut(P[:, 0], th).reshape(-1, 1)
    np.save(out / f'{n}.npy', G.astype(np.int8))
    np.save(out / f'{n}_raw.npy', P.astype(np.float32))
    print(f'  {n}: {len(G):,} 표본, 등급 분포 {np.bincount(G[:, 0], minlength=4).tolist()}')
