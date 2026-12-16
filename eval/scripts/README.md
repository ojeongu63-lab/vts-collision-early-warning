# 부산 AIS 원문(test_data) — 변환·기존 모델 평가 스크립트

`test_data/*.data`(AIS NMEA 원문, 1시간 1파일 1,151개, 6.3GB)를 vts 원본과 같은 6열 parquet 세션으로 바꾸고,
vts 와 같은 파이프라인(전처리 → 라벨 → 평가 표본 → 예측 → 평가)으로 운용 모델(`../train/models/tcn_B_actual`, 재학습 없음)을 평가합니다.
처음엔 학습 쪽(지금의 train/) `scripts/ais2026/` 에 있었고, 10-23 따로 떼어 낸 뒤 10-26 경로를 이 폴더 기준으로 고쳤습니다.

- 모든 명령은 **eval/ 에서** 실행합니다. `.sh` 는 스스로 루트로 이동합니다.
- 데이터·결과는 이 폴더(`data/`·`preds/`·`reports/`), 모델·코드·정적 자료(해안선 등)는 `../train` 에서 읽기만 합니다.
- `python -m vts.*` 는 기본 데이터 폴더가 `../train/data` 입니다. **항상 `--data-dir data`** 를 붙여야 이 폴더의 데이터를 읽고 씁니다.
- 제원은 test_data 의 AIS 정보(5·24·19형)만 씁니다. 매핑 테이블 등 외부 데이터는 쓰지 않습니다(10-23).
- 로그·중간 산출물은 `data/_ais2026_work/`(git 제외)에 둡니다.

## 실행 순서

```bash
PY=../.venv/bin/python; D=scripts; W=data/_ais2026_work; mkdir -p $W

# 1) pyais 로 전 기간 해독 → data/ais_parsed/<묶음>/<날짜>.parquet (약 2분)
#    뒤 단계는 pos_a·pos_b·pos_b19(위치)·static_a·static_b(제원) 묶음만 씀
$PY -I $D/parse_pyais.py data/ais_parsed test_data/*.data

# 2) 위치 묶음(pos_a·pos_b·pos_b19) → 세션 parquet. 결손(01-17~01-28) 전후로 session_16 / session_17
$PY -I $D/convert_sessions.py data/ais_parsed data

# 3) 제원표 — AIS 5·24·19형(static_a·static_b·pos_b19)만, 기간 전체 고정 표 (vts 의 ship_specs.parquet 자리)
$PY -I $D/build_specs_ais.py data/ais_parsed data/static/ship_specs_aisonly.parquet data/session_16 data/session_17

# 4) 전처리 체인 (vts.pipeline 과 같은 순서: preprocess → normalize → dedup → pairing → sessionize)
$D/run_chain.sh > $W/chain.log 2>&1

# 5) 라벨
$PY -m vts.label session_16 session_17 --data-dir data --specs data/static/ship_specs_aisonly.parquet --out-dir data/labels_ais2026 --memory 64GB

# 6) 평가 표본(조우 시작 기준 2일 조각 → 6시간 창, 5개 동시) → 합치기·예측·평가
$PY -I $D/make_chunks.py "$PWD" data/_ais2026_chunks 2 session_16 session_17
$PY -I $D/resplit_chunks.py "$PWD" data/_ais2026_chunks 6
$D/run_dataset_chunks.sh
$D/run_eval2.sh > $W/eval2.log 2>&1   # 합치기(조각 지움)·예측·평가 → $W/eval_part1·2·all.txt(기간 1·2·합계), features.txt(피처 분포 비교)
#   10-26 결과는 이 스크립트의 단계를 하나씩 돌려 $W/eval/eval_<세션>.txt 로 저장했습니다(피처 분포 비교는 AIS 제원 기준으로는 안 돌림)

# 7) 콘솔 판정 표 (세션마다 연속 3일: 01-08~10 · 02-10~12, 하루 6시간 창 4개, GPU 메모리 때문에 최대 6개 동시)
$D/run_stream_days.sh > $W/stream_days.log 2>&1
for s in session_16 session_17; do $PY -I $D/merge_stream.py $W/stream_win reports/stream $s; done
#   합친 뒤 $W/stream_win(창 parquet, 3.5G)은 지워도 됩니다(10-26 지움). 콘솔 띄우기는 루트 README.md 의 '콘솔 보기'
```

## 파일

| 단계 | 파일 | 하는 일 |
|---|---|---|
| 해독 | `parse_pyais.py` | 전 메시지를 pyais(3.3.1)로 유형 묶음별 parquet. 모든 행에 수신 시각·채널·원문 위치(`src_file`·`src_line`) |
| 변환 | `convert_sessions.py` | `ais_parsed` 의 1·2·3·18·19형 위치 → 6열 parquet. 시각은 **정수 초로 내림**(ms 그대로면 격자 실측 판정이 거의 0 → 보간 왜곡). 한 줄로 온 것·침로까지 닿는 페이로드(`n_bits`)만 |
| 제원 | `build_specs_ais.py` | `ais_parsed` 의 5·24·19형만으로 제원표 (필드까지 닿는 페이로드만, 배별 최빈값) |
| 전처리 | `run_chain.sh` | 기존 `vts.*` 단계를 두 세션에 |
| 평가 표본 | `make_chunks.py`, `resplit_chunks.py`, `run_dataset_chunks.sh`, `merge_chunks.py` | 조각 나누기·병렬 실행·합치기 |
| 예측·평가 | `predict_sessions.py`, `run_eval2.sh`, `compare_features.py` | 아래 주의 참고 |
| 콘솔 판정 표 | `run_stream_days.sh`, `merge_stream.py` | 6시간 창 판정 표를 `_full` 이름으로 합침 |

## 주의

- `vts.tcn --eval-only` 는 검증셋을 다시 돌려 `models/tcn_B_actual` 의 tracked 파일(`thresholds.json`·`valid_raw.npz`)을 덮어씁니다.
  그래서 `predict_sessions.py` 가 같은 계산(Enc → 체크포인트 정규화 → TCN → cut)을 평가 세션에만 합니다.
  공식 세션(session_4)에서 공식 예측과 등급 100% 일치를 확인했습니다(10-26 경로 정리 뒤에도 다시 확인).
- `vts.dataset` 은 세션 하나가 크면 DuckDB spill 이 폭발합니다(11.8M 프레임 조각에서 48GB+25GB). 부산 세션은 라벨 행이
  vts 공식 15세션 합의 1.3배(session_16)·2.6배(session_17)라 조각으로 나눕니다.
  조우(sid)를 자르지 않고 나누므로 조각 결과의 합은 통째 실행과 같습니다.
- `merge_chunks.py --delete` 는 합친 조각을 바로 지웁니다(`data/_ais2026_chunks` 는 실행 뒤 남지 않음).
- `vts.stream` 과 평가 콘솔(`../train/reports/stream_console/server.py`)의 `--data-dir`·`--specs`·`--labels-dir` 은 이 작업 때 추가한 옵션입니다.
  다른 원천 세션은 제원표와 라벨 루트가 달라서, 콘솔도 `--specs data/static/ship_specs_aisonly.parquet --labels-dir data/labels_ais2026` 로 띄웁니다.
- `parse_pyais.py` 결과(`data/ais_parsed`)는 열 이름·단위·결측값이 pyais 규약입니다(속력 102.3·위도 91·경도 181·선수방위 511·초 60 이 결측).
  날짜마다 열이 조금씩 다를 수 있어 DuckDB 로 읽을 때 `read_parquet('data/ais_parsed/pos_a/*.parquet', union_by_name=true)`.
  pyais 의 알려진 차이(10-22 손 해독기와 01-08 줄 단위 대조, 위치는 99.999% 이상 같음):
  ① 문자 필드(선명·호출부호·행선지)에 `@`(채움 문자) 뒤 잡문자가 남음 ② 규격에 없는 선종 코드(4·10 등)를 0 으로 바꿈(5형의 0.8%)
  ③ 잘린 페이로드를 0 으로 채워 해독 — 그래서 변환·제원표는 `n_bits` 로 필드가 실제로 있었는지 확인합니다.
  2~3조각으로 온 1형(하루 41건)은 수신기에서 두 메시지가 붙은 것으로 버립니다.
- 10-26 정리: 원문 조사·손 해독기 대조 스크립트(10-19~22), 매핑 테이블 제원 스크립트, 첫 평가 시도·10-22 재구축 기록은 지웠습니다.
  pyais 의 위치·정적 아닌 묶음(기지국·항로표지·문자 등)도 쓰지 않아 지웠습니다(`parse_pyais.py` 를 다시 돌리면 다시 생김).
