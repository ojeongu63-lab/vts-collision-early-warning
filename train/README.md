# vts — 부산항 VTS 항적 처리 · 충돌위험 예측

부산 VTS 선박 항적(AIS 기반) 원본 parquet 2.7억 행을 **정제 → 공통 시간격자 정규화 →
조우 탐지 → 라벨 → 학습셋 구축 → 모델 학습·평가** 까지 처리합니다.

선박마다 관측 시각이 제각각이라 그대로는 선박 간 페어 계산이 불가능하므로 공통 격자에
올리는 것이 출발점이고, 최종 목표는 두 선박의 최근 10분 항적으로 **실제 최근접
(거리 ≤0.3nm)까지 남은 시간(τ')** 을 예측해 IALA G1110 의 세 경보 등급으로 내보내는
것입니다.

전처리는 DuckDB 단일 SQL, 학습셋은 numpy memmap, 모델은 PyTorch TCN(비교용 LightGBM)
입니다. 원본은 수정하지 않습니다.

---

## 라벨 정의 (2026-08-26 확정)

**사건** = 두 선박이 0.5nm 안에 연속으로 머문 구간에서 최소 거리가 0.3nm 이하인 것.
T\* = 최소 거리 시각, τ' = T\* 까지 남은 시간. 등급은 τ' 하나로 정합니다.

| 등급 | 조건 |
|---|---|
| Warning | 5 < τ' ≤ 15분 |
| Alarm | 0 < τ' ≤ 5분, 그리고 T\* 뒤 0.5nm 안에 머무는 동안(≤5분) |
| Emergency | τ' ≤ 2분 또는 거리 ≤ 0.3nm |
| 평시 | 그 밖. 단, 앞으로 15분 동안 세션이 이어져 사건이 없음이 확인된 프레임만 표본 |

등속 투영(DCPA/TCPA)은 라벨에서 빠지고 입력 피처와 CV 베이스라인(`cv_ytau`)으로만 씁니다.

**범위** = 관제대상선박(선박교통관제법 §13)이 한 척 이상 낀 쌍: GT ≥ 300 / (GT 미상 &
길이 ≥ 48m) / 여객·예선·도선·급수·통선·유조·유류·화학·가스·석유 선종. 나머지 쌍과
아래 제외 규칙에 걸린 사건 구간은 **마스크(y = −1, `mask_reason`)** 로 표본에서 빠집니다
(평시가 아닙니다): 중복 트랙(dup) · 동행(comp) · 공식 해안선 교차(land, 프레임 단위) ·
같이 붙어서 시작(start) · 접현(along). 근거와 실측 수치는 `data/labels_actual/spec.json`
과 라벨 검토 화면(`reports/label_review/`)에 있습니다.

## 운용 기준 (2026-08-27 확정)

모델은 **피처셋 B(항적+제원) TCN `models/tcn_B_actual`**, 임계는 검증셋 무릎 규칙
**[W 0.33, A 1.79, E 2.65]** (`models/tcn_B_actual/thresholds_op.json`, 운용 예측
`preds/tcn_B_actual_op/`). 학습셋은 **3분 이력부터 표본**(`min_fill 0.3`)입니다 — 사건 세션의
48% 가 정지해 있던 배가 움직이며 시작해 완충지대가 없는데, 10분 이력을 요구하면 라벨 경보
프레임의 40% 를 모델이 못 봅니다. 평가셋(session_4/7/11/15, 591k 표본, 279h) 실측:

| | 누락 | A잡음 | Alarm 오경보/h | Warning 오경보/h | 사건 사전경보율 | 예고 중앙 / ≥10분 |
|---|---|---|---|---|---|---|
| 모델 | 14.8% | 97.6% | 1.02 | 8.6 | 99.9% | 8.0분 / 41% |
| CV(등속 투영) | 29.0% | 81.6% | 1.79 | — | 99.4% | 6.7분 / 37% |

라벨 자체의 예고 상한은 중앙 11.5분·≥10분 53% (사건 세션이 T\* 15분 안에 시작하는 경우가
42% 라서). 10분 이력을 요구하던 이전 학습셋의 모델은 같은 평가셋에서 누락 17.6%, 같은
Warning 오경보에서 3~4%p 높았습니다(교차 평가 — 로그는 2026-08-28 정리로 삭제, 결론은 reports/actual/README.md).

등급별 손실 가중(`--class-weight`)은 같은 곡선의 다른 운용점을 낼 뿐 순위를 바꾸지 않아 쓰지
않습니다. 운용점을 옮기려면 모델이 아니라 임계(Warning 오경보 허용치)를 정하십시오. 전문은
`reports/actual/evaluate_tcn_B_actual_op_knee.txt`.

---

## 문서

**전 과정의 근거·성적·재현 방법은 [docs/](../docs/README.md) 에 정리되어 있습니다.**

> docs/ 는 2026-08-28 현행 파이프라인(실제 근접 사건 라벨 · `tcn_B_actual` · 무릎 임계 · 스트리밍 판정·콘솔) 기준으로 갱신되어 있습니다.
> LightGBM 베이스라인(`lgbm_B_actual`)과의 비교는 `reports/lgbm_vs_tcn_actual/`, 옛 라벨과의 대조는 `reports/actual/label_redefinition_compare.html`.


---

## 실행

> **공개판 안내** — 원래 저장소에는 운용 모델(`models/tcn_B_actual`, 2.9MB) · 정적 캐시(`data/static`)가 함께 있어
> 클론 + 원본 세션 parquet 하나면 스트리밍 판정(`vts.stream`)까지 바로 실행됐습니다. 공개본에서는 둘 다 기관 데이터와
> 그것으로 학습한 가중치라 뺐으므로, 아래 명령은 그 파일과 원본 데이터가 있을 때의 사용법입니다.
> 공개본에 남은 것은 코드 · 문서 · 라벨/학습셋 정의 스냅샷(`spec.json`) · 실측 증빙(`reports/actual` 등)입니다.
> 해안선 등 지형 공공데이터를 받는 곳은 [저장소 README](../README.md#이-저장소에-없는-것) 에 있습니다.

전 과정을 재현하려면 아래가 같은 위치에 있어야 합니다(모두 공개본에 없음).

| 전달받을 것 | 내용 | 필요한 단계 |
|---|---|---|
| `data/session_N/*.parquet` | 원본 트랙 스트림 15세션, 1.7GB ([1 §1.3](../docs/1-data.md)) | 전처리~학습 전부. 판정만 볼 거면 한 세션이면 됨 |
| `ship_mmsi/매핑 테이블_ver_1.7·2.1.xlsx` | 선박 제원 원천 xlsx (통합 결과 `data/static/ship_specs.parquet`) | `ship_specs` 재생성 때만 |
| `data/static/해양수산부…` SHP | 해안선 등 원천 124MB — 국립해양조사원 공공데이터, 캐시는 여기서 만듦 | 캐시 재생성 때만 |
| `data/`(labels·dataset) · `preds/` · `reports/stream` 판정 표 | 라벨 1.6G · 학습셋 8.5G · 예측 · 판정 표 971M — 원본이 있으면 전부 재생성 가능 | 평가 · 임계 · 평가 콘솔 |

### 빠른 시작 — 원본 세션 parquet 하나로

```bash
git clone <이 저장소 주소> && cd vts-collision-early-warning
uv sync && source .venv/bin/activate && cd train   # 저장소 루트의 작업 공간 · Python 3.11 · GPU 권장 (cu121 torch 자동 설치)
# 원본 parquet 를 data/session_16/ 처럼 둔다 — 폴더명은 session_ 으로 시작

# ① 실사용(운용): 판정 → 관제 화면. 라벨·전처리 불필요
python -m vts.stream --session session_16 --tick 3 --ships --tag _full
python reports/stream_console/server.py      # http://127.0.0.1:8766 → 실시간 모드 ON = 운용 화면

# ② 사후 검토: 정답 라벨을 만들어 판정과 대조
python -m vts.pipeline session_16            # 전처리→라벨 6단계 + 그 세션 콘솔 캐시 정리
pkill -f "stream_console/server.py"; python reports/stream_console/server.py
#   화면에서 실시간 모드 OFF + '실제 라벨' 버튼 → 정답 겹침·사례 항법·성적
```

원래 저장소에서는 클론만으로 ①·② 전부 동작했습니다(공개본에는 가중치·정적 캐시가 없어 그대로는 돌지 않음) — 2026-08-31 새 클론 + 원본 세션 하나(session_14)로 판정 31초·라벨 6단계·콘솔
기동까지 전 과정 검증. 라벨 없는 세션은 콘솔에 `라벨없음`(운용 화면 전용)으로 뜹니다. 화면 규칙·판정기 상세는
[docs/8](../docs/8-streaming.md).

### 단계별 전체 명령 (재현·재실험)

```bash
# 진단 — 임계값을 다시 정할 때 근거 재산출
python -m vts.diagnose --memory 64GB --out reports/diagnose.json

# 정제 (전 세션 / 특정 세션 / 저장 없이 통계만)
python -m vts.preprocess
python -m vts.preprocess session_2 session_12
python -m vts.preprocess --dry-run

# 정규화
python -m vts.normalize --threads 24 --memory 64GB
python -m vts.normalize --grid 15 --dry-run

# 중복 트랙 제거 — 판정만 보려면 --report-only
python -m vts.dedup --report-only
python -m vts.dedup --report reports/dedup.json

# 페어링(8해리, 세션 반경보다 넓게 — 완충지대 확보) -> 세션화(6해리)
python -m vts.pairing session_9 --radius 8
python -m vts.sessionize session_9 --radius 6 --gap 180 --min-dur 120

# 선박 제원 통합(한 번만). 관제대상 판정(라벨)과 제원 피처(학습셋)에 씁니다
python -m vts.ship_specs

# 라벨 — 실제 근접 사건. 공식 해안선(data/static, 국립해양조사원 SHP)과 제원이 있어야 합니다.
# 기본 출력 data/labels_actual (spec.json 에 정의 기록)
python -m vts.label session_2 session_6 session_9 session_12 session_4 session_7 session_11 session_15   # 8세션 ~2분

# 새 세션을 원본 → 라벨까지 한 번에 (전처리~라벨 체인을 순서대로 실행 + 콘솔의 그 세션 캐시 정리)
python -m vts.pipeline session_16
python -m vts.pipeline session_16 --from label      # 전처리 산출물이 이미 있으면 라벨만

# 학습셋 — 기본이 data/labels_actual -> data/dataset_actual, 완충지대(6~8해리) 사용, 3분 이력부터 표본(--min-fill 0.3).
# 마스크 프레임 제외, 평시는 미래 15분 확보, 제원 미상 쌍 제외
python -m vts.dataset                                                     # 8세션 ~11분

# 학습셋 변환 검증 — 시간축·값·라벨 대조, 저장 열만으로 라벨 독립 재계산, 누설 검사
python -m vts.verify
python -m vts.verify session_2 --samples 300

# 모델 학습 — 피처셋 B(항적+제원). --select miss 는 best.pt 를 검증 MAE(평시에 지배됨)
# 대신 경보율을 맞췄을 때의 누락률로 고릅니다
python -m vts.tcn --feat-set B --epochs 20 --select miss \
    --ckpt-dir models/tcn_B_actual --out preds/tcn_B_actual

# 재추론만 (원출력 저장 / 학습 없이)
python -m vts.tcn --feat-set B --eval-only --select miss \
    --ckpt-dir models/tcn_B_actual --out preds/tcn_B_actual

# 임계 재조정 — 검증셋에서 고르고 평가셋에서 확인. 운용 기준은 --knee (무릎 규칙):
# 누락↔Warning오경보, A재현↔Alarm오경보 두 독립 곡선에서 각각 이상점 최근접점
python -m vts.threshold --pred preds/tcn_B_actual --fit-valid --knee \
    --save-preds preds/tcn_B_actual_op

# 평가 — 모델 종류 무관. [9b] 사건 예고 시간(사건마다 첫 경보가 T* 보다 얼마나 앞섰나)을 함께 냅니다
python -m vts.evaluate --pred preds/tcn_B_actual_op \
    --sessions session_4 session_7 session_11 session_15

# 스트리밍 판정 — 원본 트랙 스트림을 3초 틱으로 흘려 넣어 온라인 판정(외삽·8nm 페어링·10초 슬롯 이력·
# 관제대상 포함 쌍만·이력 min_fill 부터·정지 유예 180초). 판정 표(+ --ships 선박 표) → reports/stream/. 라벨이 있으면 y·sid 주석
python -m vts.stream --session session_4 --start "2024-02-09 05:00" --hours 7 --tick 3   # 7시간 창
python -m vts.stream --session session_4 --tick 3 --ships --tag _full                   # 세션 전체 + 선박 표 (평가 콘솔 입력, 4.7일 ~15분)
python -m vts.stream --compare --session session_4 --tick 3 --tag _full                 # 배치 예측과 대조
# 평가 4세션 전체 실측: 매칭 98.6~99.7%, |Δr| 중앙 0.001, 등급 일치 99.0~99.4% (reports/stream/compare_*_full.txt)
# --mov-hold 0 이면 배치와 같은 페어링 규칙(매 틱 sog>1kt). 원본 시각 szMsgSendDT 는 KST(시간대 없음) — docs/1-data.md

# 평가 콘솔 — 판정 표가 있는 세션을 자동 발견해 실시간 관제 화면처럼 재생(20분 조각).
# 실시간 모드 ON = 운용 화면(그 시각까지 받은 것만 — 판정·시나리오 탭) · OFF = 사후 검토(라벨 겹침·사례·성적).
# 라벨은 선택 — 없는 세션은 운용 화면만 제공 (새 parquet 도 판정 표만 만들면 뜸)
python reports/stream_console/server.py            # http://127.0.0.1:8766  (캐시 reports/stream_console/cache, 시나리오 scenarios/)
python reports/label_review/server.py              # http://127.0.0.1:8765  라벨 검토 화면

# LightGBM 베이스라인 (비교용. 운용 경로는 아님)
python -m vts.lgbm --cache                    # 통계 피처만 추출
python -m vts.lgbm --feat-set B
```

모든 임계값은 CLI 인자로 노출되어 있어 코드 수정 없이 재실험할 수 있습니다.

### 단위 규약

**계산은 SI, 저장·표시는 해사 단위.** 상수와 변환은 `src/vts/units.py` 한 곳에 있습니다.

| 종류 | 단위 | 컬럼 접미사 | 예 |
|---|---|---|---|
| 거리 | nm | `_nm` | `rng_nm`, `dcpa_nm` |
| 속력·접근속도·상대속도 | kt | `_kt` | `sog`, `range_rate_kt` |
| 시간 (TCPA, τ') | 분 | `_min` | `tcpa_min`, `tau_min` |
| 방위·침로 | deg | | `brg_rel_ab`, `cog` |
| 길이 (제원) | m | | `loa`, `beam` |
| 수신 간격 | 초 | | `gap_before` |
| 경보율 | 건/h | | |

내부 기하 계산(격자의 `x`/`y`, `vx`/`vy`, KD-tree 반경)은 미터·m/s 입니다 — 위경도를 로컬 ENU
미터로 바꿔 벡터 연산을 하는 것이 표준이고 nm 으로 바꿔 얻는 것이 없습니다.

**현재 예외**: `pairing` 이 저장하는 `range_rate`·`rel_speed` 와 학습 피처의 같은 열은 m/s
입니다. 다음 데이터 재생성 때 `_kt` 로 바꿉니다. 모델 입력은 `(x−mu)/sd` 라 단위 변환이
선형 배율이면 체크포인트의 mu·sd 를 같은 배율로 바꾸는 것으로 재학습 없이 옮길 수 있습니다.
리포트·화면은 이미 kt 로 환산해 보여줍니다.

---

## 개발 환경

```bash
uv sync      # 저장소 루트에서 — train · eval · serving 이 한 작업 공간(.venv · uv.lock 하나)
```

Python 3.11. 주요 의존성: duckdb, lightgbm, pandas, numpy, scipy, pyarrow,
matplotlib, openpyxl, torch(`uv sync` 가 cu121 GPU 빌드를 받습니다 — 저장소 루트 `pyproject.toml` 의
pytorch 인덱스).

전처리·정규화·세션화는 **DuckDB(CPU)** 로, 페어링은 **scipy cKDTree + numpy(CPU)** 로,
라벨은 numpy + DuckDB 로 동작합니다. 전 세션 정규화가 24코어 기준 수십 초 규모라 이 단계는
GPU 이식의 실익이 없습니다.

GPU 는 TCN 학습에서 씁니다(3080 Ti 12GB 실측). bf16 autocast 기본, 에폭당 41초.
