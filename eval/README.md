# eval — 부산 AIS 원문으로 기존 모델 평가

2026-10-19 받은 부산 AIS 원문(NMEA `!AIVDM`, 1시간 1파일 1,151개, 6.3GB)으로
`train/` 의 운용 모델(`tcn_B_actual`, 재학습 없음)이 처음 보는 데이터에서도 통하는지 평가하고,
평가 콘솔에서 세션별 스트리밍 판정을 봅니다.

| 폴더 | 역할 |
|---|---|
| `../train` | 원래 작업 — 라벨·TCN 모델·파이프라인·판정기·평가 콘솔. **여기서는 손대지 않고 가져다 씀** |
| `eval/` (이 폴더) | 새 데이터(부산 AIS 원문)로 그 모델을 평가 |
| `../serving` | 같은 원문을 Kafka 로 실시간 재생 — 원문은 이 폴더의 `test_data/` 를 읽음 |

`vts` 패키지(`train/`)는 저장소 루트의 uv workspace 로 들어옵니다. 처음 한 번 저장소 루트에서 `uv sync`.
모델(`../train/models/tcn_B_actual`)과 해안선·관제구역 같은 정적 자료(`../train/data/static`)는 vts 에서 읽기만 합니다.
방식은 vts 와 같습니다(원문 → 6열 세션 parquet → 전처리 → 라벨 → 평가 표본 → 예측 → 평가). 다른 것은 입력 형식(`.data`)과
제원뿐입니다 — 제원은 test_data 의 AIS 정보(5·24·19형)만 쓰고 매핑 테이블 등 외부 데이터는 쓰지 않습니다.
실행 순서와 스크립트 설명은 [`scripts/README.md`](scripts/README.md).

## 구성

```
eval/
  scripts/        해독·변환·제원·라벨·평가·판정 표 스크립트와 설명(scripts/README.md)
  results/        평가 결과 원문 — eval_<세션>.txt · 비교 기준(before_pyais/) · 라벨 대조(compare_labels.txt)
  test_data/      원문 .data 1,151개                                   (git 제외)
  data/           ais_parsed(pyais 해독, 위치·제원 묶음) · session_16·17(6열 세션)
                  labels_ais2026(라벨) · static/ship_specs_aisonly.parquet(AIS 만으로 만든 제원표)
                  _ais2026_work(로그·평가 결과)                                                  (git 제외)
  preds/          tcn_B_actual_ais2026_op (예측 결과)                                           (git 제외)
  reports/        stream/(콘솔용 판정 표) · stream_console/(콘솔 캐시·시나리오)                    (git 제외)
```

전처리 중간 산출물(`data/grid`·`pairs`·`sessions`, 18GB)과 평가 표본(`data/dataset_ais2026`, 27GB)은 평가가 끝나 10-28 지웠습니다.
다시 필요하면 [`scripts/README.md`](scripts/README.md) 의 4단계(전처리)와 6단계(평가 표본)로 만듭니다. 라벨은 남아 있어 5단계는 건너뜁니다.

`session_16` = 2025-12-31 23시 ~ 2026-01-16, `session_17` = 2026-01-29 ~ 02-28 (그 사이 01-17~01-28 은 원문 결손).

## 결과 (2026-10-26, AIS 제원 기준)

평가 표본 session_16 4,301,484개(조우 114,594) · session_17 8,293,928개(조우 225,731).
결과 원문은 [`results/eval_<세션>.txt`](results/), 비교 기준(vts 공식 평가 4세션)은 [`results/before_pyais/eval_official.txt`](results/before_pyais/eval_official.txt).

| 지표 | 부산 합계 | session_16 | session_17 | vts 공식 |
|---|---|---|---|---|
| 누락 | 15.3% | 15.5% | 15.2% | 14.8% |
| 오경보 (Alarm 이상, 건/h) | 7.13 | 6.88 | 7.26 | 1.02 |
| 시간당 경보 | 68.7 | 64.1 | 71.0 | 11.5 |
| 이벤트 정밀도 | 0.896 | 0.893 | 0.898 | 0.911 |
| 예고 중앙 (라벨 자체) | 5.8분 (7.0분) | 5.8분 (7.0분) | 5.8분 (7.0분) | 8.0분 (11.5분) |
| Warning 선행률 | 0.663 | 0.662 | 0.663 | 0.754 |

- **누락은 공식과 거의 같습니다** — 처음 보는 해역·데이터에서도 경보를 놓치는 비율은 그대로입니다.
- **오경보/h 가 7배인 것은 교통량 차이**입니다. 시간당 경보 자체가 6배이고, 경보 중 오경보 비율은 10.4%(공식 8.9%)입니다.
- **예고가 짧은 것은 조우가 늦게 잡혀서**입니다. 모델이 아니라 라벨 자체의 예고(사건까지 남은 시간)가 7.0분으로 공식(11.5분)보다 짧습니다.
- **평가 밖 사건**: 평가에 든 사건 34,102건은 라벨 유효 사건 62,388건의 55% 입니다. 제원(길이)이 없는 배가 낀 쌍은 vts 규칙대로
  평가 표본에서 빠지는데(사건의 40.9%), 그 95% 는 A급인데 5형 치수가 0 인 항만 작업선(선종 없음·유조·도선·예선·어선)입니다.
  나머지는 이력 부족입니다. vts 공식 평가 세션에서 빠지는 비율은 합쳐 10% 입니다([`results/compare_labels.txt`](results/compare_labels.txt)).

## 콘솔 보기

판정 표(`reports/stream/`)는 세션마다 연속 3일입니다 — session_16 01-08~10, session_17 02-10~12(3초 틱, 72시간씩).
01-08·02-10 은 serving 이 같은 판정을 내는지 맞춰 보는 날입니다. 콘솔은 vts 의 것을 이 폴더 경로로 띄웁니다(vts 콘솔 8766 과 따로 8767).

```bash
T=$PWD   # eval/ 폴더
nohup setsid ../.venv/bin/python -u ../train/reports/stream_console/server.py --port 8767 --sessions session_16 session_17 \
  --stream-dir $T/reports/stream --cache-dir $T/reports/stream_console/cache --scenarios-dir $T/reports/stream_console/scenarios \
  --specs $T/data/static/ship_specs_aisonly.parquet --labels-dir $T/data/labels_ais2026 \
  > data/_ais2026_work/console.log 2>&1 < /dev/null &
# → http://127.0.0.1:8767/   끄기: pkill -f 'server.py --port 8767'
```

콘솔이 읽는 것은 판정 표·라벨·제원표·캐시뿐입니다(캐시가 없으면 첫 기동 때 세션마다 20초쯤 만듦).
20분 조각을 열 때 느립니다 — 부산은 조각 행 수가 vts 의 10배 이상(평균 30만~41만, 최대 354만 행)이라
서버에서 행을 조립·전송하는 데 수 초가 걸립니다. 고칠 후보(콘솔용 표에서 관제범위 밖 행 빼기, 조각 길이 줄이기)는 있으나 보류 중입니다.

## 경과

- 10-19 첫 평가(손 해독기·매핑 테이블 제원): 누락 15.9%. 결과는 [`results/before_pyais/`](results/before_pyais/).
- 10-22 출발점을 pyais 해독으로 교체.
- 10-23 학습 저장소(지금의 train/)에서 떼어 냄. 제원은 test_data 의 AIS 정보만 쓰기로 함.
- 10-26 `scripts/` 경로를 이 폴더 기준으로 고침 — 데이터·결과는 eval, 모델·코드는 `../train`, `python -m vts.*` 는 항상 `--data-dir data`.
  AIS 전용 제원표부터 라벨 → 평가 표본 → 예측 → 평가를 다시 하고(위 결과), 콘솔 판정 표를 만듦.
- 10-28 문서 정리, 첫 커밋. 콘솔 서버를 끄고 전처리 중간 산출물과 평가 표본(45GB)을 지움.
