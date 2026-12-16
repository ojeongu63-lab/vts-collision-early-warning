"""조각 평가 표본(CH/dataset/<세션>_c..)을 세션 하나로 합침 → OUT/<세션>/{X,S,YTAU,TAU}.npy + meta.parquet.

조각은 조우(sid) 단위로 나뉘어 있어 이어 붙이기만 하면 통째 실행과 같은 표본입니다.
디스크를 두 배로 쓰지 않도록 조각 하나를 옮겨 쓴 직후 그 조각을 지웁니다(--delete).

사용: python -I merge_chunks.py CH_DATASET OUT SESSION [--delete]
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

src, out, sess = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
delete = '--delete' in sys.argv
chunks = sorted(d for d in src.glob(f'{sess}_c*') if (d / 'meta.parquet').exists())
missing = sorted(d.name for d in src.glob(f'{sess}_c*') if not (d / 'meta.parquet').exists())
if missing:
    raise SystemExit(f'[error] 미완성 조각 {missing}')
arrs = ('X', 'S', 'YTAU', 'TAU')
n = [np.load(d / 'X.npy', mmap_mode='r').shape[0] for d in chunks]
first = {a: np.load(chunks[0] / f'{a}.npy', mmap_mode='r') for a in arrs}
dst = out / sess
dst.mkdir(parents=True, exist_ok=True)
mm = {a: np.lib.format.open_memmap(dst / f'{a}.npy', mode='w+', dtype=first[a].dtype,
                                   shape=(sum(n),) + first[a].shape[1:]) for a in arrs}
metas, pos = [], 0
for d, k in zip(chunks, n):
    for a in arrs:
        mm[a][pos:pos + k] = np.load(d / f'{a}.npy', mmap_mode='r')
        mm[a].flush()
    metas.append(pd.read_parquet(d / 'meta.parquet'))
    pos += k
    if delete:
        shutil.rmtree(d)
M = pd.concat(metas, ignore_index=True)
assert len(M) == pos and M.sid.nunique() == sum(m.sid.nunique() for m in metas), 'sid 가 조각 사이에 겹침'
M.to_parquet(dst / 'meta.parquet', index=False)
if not (out / 'spec.json').exists():
    shutil.copy(src / 'spec.json', out / 'spec.json')
print(f'{sess}: 조각 {len(chunks)}개 → 표본 {pos:,}, 조우 {M.sid.nunique():,} → {dst}')
