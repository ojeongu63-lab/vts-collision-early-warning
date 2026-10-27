"""부산 AIS 원문(test_data/*.data)을 pyais 로 전부 해독 → 메시지 유형 묶음별·날짜별 parquet.

줄 형식 `[YYYY-MM-DD HH:MM:SS.mmm] [IP] !AIVDM,...*CS` 에서 머리를 떼고 NMEA 문장만 pyais 에 넘깁니다.
AIS 메시지 안에는 '초'만 있으므로 수신 시각(KST, 시간대 없음)을 행마다 붙입니다.

    OUT/<묶음>/<YYYYMMDD>.parquet     묶음: pos_a(1·2·3) pos_b(18) pos_b19(19) pos_long(27)
                                      static_a(5) static_b(24) base(4·11) aton(21) binary(6·8·25·26)
                                      safety(12·14) sar(9) other(그 밖, 필드는 JSON 한 열)
    OUT/_stats/<YYYYMMDD>.json        줄 수·버린 줄 사유별 수

모든 행 공통 열: rx_time(첫 조각 수신 시각) · chan · n_frag · n_bits(조립된 페이로드 비트 수) · src_file(시 단위 파일 이름)
· src_line(첫 조각 줄 번호, 1부터). 그 뒤는 pyais asdict(enum_as_int=True) 그대로(열 이름·단위·결측값 규약 = pyais).
bytes 는 hex 문자열. pyais 는 잘린 페이로드를 0 으로 채워 해독하므로, 필드가 실제로 있었는지는 n_bits 로 판단합니다.

버리는 줄: 머리 없음 · NMEA 형식 오류(잘린 줄 등) · 체크섬 불일치 · 짝 없는 조각 · 전부 0 페이로드(체크섬은 맞지만
0형으로 해독되는 잡음) · 해독 실패(규격에 없는 유형 등). 사유별 수는 _stats 에 남깁니다.

사용: python -I scripts/parse_pyais.py OUT FILE...     (저장소 루트에서, 날짜 하나 = 프로세스 하나)
"""
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from pyais import NMEAMessage

GROUP = {1: 'pos_a', 2: 'pos_a', 3: 'pos_a', 18: 'pos_b', 19: 'pos_b19', 27: 'pos_long',
         5: 'static_a', 24: 'static_b', 4: 'base', 11: 'base', 21: 'aton',
         6: 'binary', 8: 'binary', 25: 'binary', 26: 'binary', 12: 'safety', 14: 'safety', 9: 'sar'}


def clean(d):
    return {k: (v.hex() if isinstance(v, (bytes, bytearray)) else v) for k, v in d.items()}


def run_day(args):
    out, day, files = args
    rows = defaultdict(list)
    st = Counter()
    frags = {}
    for path in files:
        src = Path(path).stem
        with open(path, 'rb') as f:
            for ln, line in enumerate(f, 1):
                st['줄'] += 1
                line = line.rstrip(b'\r\n')
                k = line.find(b'] !')
                if not line.startswith(b'[') or k < 0:
                    st['머리 없음'] += 1
                    continue
                rx, raw = line[1:24].decode(), line[k + 2:]
                try:
                    m = NMEAMessage(raw)
                except Exception:
                    st['NMEA 형식 오류'] += 1
                    continue
                if not m.is_valid:
                    st['체크섬 불일치'] += 1
                    continue
                first = (rx, ln)
                if m.frag_cnt > 1:
                    key = (m.seq_id, m.channel)
                    if m.frag_num == 1:
                        if key in frags:
                            st['짝 없는 조각'] += len(frags[key][1])
                        frags[key] = (first, [m])
                        continue
                    if key not in frags or len(frags[key][1]) != m.frag_num - 1:
                        st['짝 없는 조각'] += 1 + (len(frags.pop(key)[1]) if key in frags else 0)
                        continue
                    frags[key][1].append(m)
                    if m.frag_num < m.frag_cnt:
                        continue
                    first, parts = frags.pop(key)
                    try:
                        m = NMEAMessage.assemble_from_iterable(parts)
                    except Exception:
                        st['짝 없는 조각'] += len(parts)
                        continue
                if not m.payload or set(m.payload) == {ord('0')}:
                    st['전부 0 페이로드'] += 1
                    continue
                try:
                    d = m.decode().asdict(enum_as_int=True)
                except Exception as e:
                    st[f'해독 실패: {type(e).__name__}'] += 1
                    continue
                g = GROUP.get(d['msg_type'], 'other')
                base = {'rx_time': first[0], 'chan': m.channel, 'n_frag': m.frag_cnt,
                        'n_bits': 6 * len(m.payload) - m.fill_bits, 'src_file': src, 'src_line': first[1]}
                if g == 'other':
                    base.update(msg_type=d['msg_type'], mmsi=d.get('mmsi'), fields=json.dumps(clean(d), ensure_ascii=False))
                else:
                    base.update(clean(d))
                rows[g].append(base)
                st[f'해독 {g}'] += 1
    st['짝 없는 조각'] += sum(len(v[1]) for v in frags.values())
    for g, r in rows.items():
        df = pd.DataFrame(r)
        df['rx_time'] = pd.to_datetime(df['rx_time'], format='%Y-%m-%d %H:%M:%S.%f').astype('datetime64[ms]')
        dst = Path(out) / g
        dst.mkdir(parents=True, exist_ok=True)
        df.to_parquet(dst / f'{day}.parquet', index=False, compression='zstd')
    (Path(out) / '_stats').mkdir(parents=True, exist_ok=True)
    (Path(out) / '_stats' / f'{day}.json').write_text(json.dumps(dict(st), ensure_ascii=False, indent=1))
    return day, dict(st)


if __name__ == '__main__':
    out, files = sys.argv[1], sorted(sys.argv[2:])
    days = defaultdict(list)
    for f in files:
        days[Path(f).stem[:8]].append(f)
    with Pool(20) as pool:
        res = pool.map(run_day, [(out, d, fs) for d, fs in sorted(days.items())], chunksize=1)
    tot = Counter()
    for _, st in res:
        tot.update(st)
    print(f'{len(res)}일 · ' + ' · '.join(f'{k} {v:,}' for k, v in sorted(tot.items(), key=lambda kv: -kv[1])))
