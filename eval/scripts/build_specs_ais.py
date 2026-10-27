"""session_16·17 선박의 제원표 — test_data 의 AIS 정보(5·24·19형)만. 매핑 테이블 등 외부 데이터는 쓰지 않습니다.

vts 의 data/static/ship_specs.parquet(매핑 테이블로 만든 고정 표)와 같은 자리에 쓰는 '기간 전체' 고정 표입니다 —
라벨(관제대상 판정)·평가 표본(길이·폭 피처, 제원 없는 쌍 제외)·콘솔 판정 표가 모두 이 표 하나를 씁니다.
(vts-realtime 의 제원 누적기 specs.ShipSpecs 는 같은 규칙이라 기간 끝 상태가 이 표와 같습니다.)

채우는 규칙 (pyais 해독 결과 static_a · static_b · pos_b19 에서)
    치수   길이 = 선수+선미, 폭 = 좌현+우현. 배별 최빈값. 5형 → 24형 B부 → 19형 순으로 앞 유형에 값이 있으면 그것만.
           페이로드가 치수 필드 끝까지 닿고(5형 270 · 24형 162 · 19형 301비트) 길이·폭이 모두 0 보다 큰 메시지만
    선종   배별 최빈값(0 = 미입력 제외). 같은 유형 순서, 선종 필드 끝(5형 240 · 24형 48 · 19형 271비트)까지 닿은 메시지만.
           국제 코드를 관제대상 판정(vts.label.TGT_TYPES)이 읽는 국문 낱말로 옮김
    총톤수 AIS 에 없으므로 비움 → 관제대상은 vts.label 의 '톤수 미상' 규칙(길이 48m 이상 또는 선종)으로 판정
최빈값이 여럿이면 작은 값. pyais 는 잘린 페이로드를 0 으로 채워 해독하므로 필드가 있었는지는 n_bits 로 판단합니다.

사용 (vts-test 루트에서):
    .venv/bin/python -I scripts/build_specs_ais.py data/ais_parsed data/static/ship_specs_aisonly.parquet data/session_16 data/session_17
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from vts.label import is_target, load_specs

parsed, out = Path(sys.argv[1]), Path(sys.argv[2])
sessions = sys.argv[3:]

# 대상 선박 = 세션(위치 원본)에 나온 배. n_rows 는 위치 행 수(비중 계산용)
codes = {}
for s in sessions:
    for f in Path(s).glob('*.parquet'):
        c = pq.read_table(f, columns=['SHIP_CODE']).column(0).to_pandas().value_counts()
        for k, n in c.items():
            codes[k] = codes.get(k, 0) + int(n)
t = pd.DataFrame({'ship_code': list(codes), 'n_rows': list(codes.values())})

COLS = ['mmsi', 'n_bits', 'ship_type', 'to_bow', 'to_stern', 'to_port', 'to_starboard']


def load(group, extra=()):
    return pd.concat([pd.read_parquet(f, columns=[*COLS, *extra]) for f in sorted((parsed / group).glob('*.parquet'))],
                     ignore_index=True)


t24 = load('static_b', ['partno'])
SRC = [('5형', load('static_a'), 270, 240),            # (이름, 메시지, 치수 끝 비트, 선종 끝 비트)
       ('24형', t24[t24.partno == 1], 162, 48),
       ('19형', load('pos_b19'), 301, 271)]


def mode_min(s):
    return s.mode().iloc[0]                          # mode() 는 정렬돼 나오므로 첫 값 = 동률 중 작은 값


def dims(df, need):
    d = df[df.n_bits >= need]
    d = d.assign(L=d.to_bow + d.to_stern, B=d.to_port + d.to_starboard)
    d = d[(d.L > 0) & (d.B > 0)]
    g = d.groupby('mmsi').agg(L=('L', mode_min), B=('B', mode_min), n_dims=('L', 'size'), n_len=('L', 'nunique'))
    g.index = g.index.astype(np.int64).astype(str)
    return g


def stype(df, need):
    d = df[(df.n_bits >= need) & (df.ship_type > 0)]
    g = d.groupby('mmsi').ship_type.agg(mode_min)
    g.index = g.index.astype(np.int64).astype(str)
    return g


def ais_type_ko(c):
    if pd.isna(c):
        return None
    c = int(c)
    if 60 <= c <= 69: return '여객선(AIS)'
    if 80 <= c <= 89: return '유조선(AIS)'
    if c in (31, 32, 52): return '예선(AIS)'
    if c == 50: return '도선선(AIS)'
    if 70 <= c <= 79: return '화물선(AIS)'
    if c == 30: return '어선(AIS)'
    return f'기타(AIS {c})'


D = pd.concat([dims(df, nd).assign(dims_src=k) for k, df, nd, _ in SRC])
D = D[~D.index.duplicated()]                         # 앞 유형 우선
ST = pd.concat([stype(df, nt) for _, df, _, nt in SRC])
ST = ST[~ST.index.duplicated()]

t = t.join(D, on='ship_code').join(ST.rename('ais_type'), on='ship_code')
t['loa'], t['beam'], t['gt'] = t.L.astype(float), t.B.astype(float), np.nan
t['ship_type'] = t.ais_type.map(ais_type_ko)
t['ais_type'] = t.ais_type.astype('Int64')
t['n_dims'], t['n_len'] = t.n_dims.astype('Int64'), t.n_len.astype('Int64')
t['usable'] = t.loa.notna() & t.beam.notna()
t = t[['ship_code', 'n_rows', 'ship_type', 'ais_type', 'gt', 'loa', 'beam', 'dims_src', 'n_dims', 'n_len', 'usable']]
out.parent.mkdir(parents=True, exist_ok=True)
t.to_parquet(out, index=False)

specs = load_specs(out)
tgt = t.ship_code.map(lambda c: is_target(c, specs))
w = t.n_rows / t.n_rows.sum()
print(f'{len(t):,}척 → {out}')
print(f'  치수(길이·폭) {int(t.usable.sum()):,}척 / 위치 행 {100 * w[t.usable].sum():.0f}%   출처 '
      + ' · '.join(f'{k} {int((t.dims_src == k).sum()):,}척' for k, *_ in SRC))
print(f'  선종          {int(t.ship_type.notna().sum()):,}척 / 위치 행 {100 * w[t.ship_type.notna()].sum():.0f}%')
print(f'  관제대상      {int(tgt.sum()):,}척 / 위치 행 {100 * w[tgt].sum():.0f}%   (길이 48m 이상 또는 선종 여객·유조·예선·도선)')
print(f'  치수 없음     {int((~t.usable).sum()):,}척 (그중 선종도 없음 {int((~t.usable & t.ship_type.isna()).sum()):,}척)')
print(f'  길이 값이 둘 이상인 배 {int((t.n_len > 1).sum()):,}척 (최빈값을 씀)')
