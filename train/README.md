# vts — 부산항 VTS 항적 처리 · 충돌위험 예측

부산 VTS 선박 항적(AIS 기반) 원본 parquet 2.7억 행을 **정제 → 공통 시간격자 정규화 →
조우 탐지 → 학습셋 구축 → 모델 학습·평가** 까지 처리합니다.

선박마다 관측 시각이 제각각이라 그대로는 선박 간 페어 계산이 불가능하므로 공통 격자에
올리는 것이 출발점이고, 최종 목표는 두 선박의 최근 10분 항적으로 **근접상황 진입까지
남은 시간(τ)** 을 예측해 IALA G1110 의 세 경보 등급으로 내보내는 것입니다.

전처리는 DuckDB 단일 SQL, 학습셋은 numpy memmap, 모델은 LightGBM / PyTorch 입니다.
원본은 수정하지 않습니다.

---

## 문서

**전 과정의 근거·현재 성적·재현 방법은 [docs/](docs/README.md) 에 정리되어 있습니다.**
데이터 → 라벨 → 지표 → 모델 → 임계 → 결과·기각·한계까지, 모든 수치는 실측이고 근거를
함께 적었습니다.

> **docs/ 는 아직 아래 두 반영분을 담지 못했습니다** — ① 완충지대(6~8해리)를
> 학습 입력 이력으로 사용(기본값 전환), ② SV10 위험도의 CPA 통과 후 부호
> 오류 수정. 둘 다 검증 완료·운용 반영됐고(아래 실행 명령이 현재 기준입니다),
> docs 서술 갱신은 남은 작업입니다.

- 압축 진행 보고: [brief/report.md](brief/report.md)
- 발표 자료(PPTX) 빌드: [deck/](deck/) — `docs/1-data.md` ~ `docs/6-results.md` 를 입력으로 씁니다

---

## 실행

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

# 페어링(8해리, 세션 반경보다 넓게 — 완충지대 확보) -> 세션화(6해리) -> 라벨
python -m vts.pairing session_9 --radius 8
python -m vts.sessionize session_9 --radius 6 --gap 180 --min-dur 120
python -m vts.label session_9 --horizons 3 5 10 15

# 선박 제원 통합(한 번만) -> SV10 위험도. sessionize 다음, dataset 이전
python -m vts.ship_specs
python -m vts.sv10_risk session_9

# 학습셋 — 기본이 완충지대 사용(6~8해리 구간을 입력 이력으로). 이전 동작은 --no-buffer
python -m vts.dataset session_9 --k 10 --stride 60

# 학습셋 변환 검증 — 미래 정보 누설까지 확인. 완충지대를 썼으면 --pairs-dir 필요
python -m vts.verify
python -m vts.verify session_2 --samples 300 --pairs-dir data/pairs

# 히스테리시스 라벨 — 라벨만 다시 만들고 학습셋은 배열만 갈아끼움 (22초).
# SV10/완충지대처럼 라벨 외의 것도 바뀌었으면 relabel 대신 dataset 을 다시 돌립니다.
python -m vts.label --hysteresis --emg-tc 5 --out-dir data/labels_hyst
python -m vts.dataset --labels-dir data/labels_hyst --out-dir data/dataset_hyst_sv10

# 모델 학습 — τ 라벨, 피처셋 C(제원+SV10) 권장. --select miss 는 best.pt 를
# 검증 MAE(평시 83.5% 에 지배됨) 대신 경보율을 맞췄을 때의 누락률로 고릅니다
python -m vts.tcn --label ytau --feat-set C --epochs 20 --select miss \
    --dataset data/dataset_hyst_sv10 \
    --ckpt-dir models/tcn_C_sv10_miss --out preds/tcn_C_sv10_miss

# 재추론만 (원출력 저장 / 학습 없이)
python -m vts.tcn --label ytau --feat-set C --eval-only --select miss \
    --dataset data/dataset_hyst_sv10 \
    --ckpt-dir models/tcn_C_sv10_miss --out preds/tcn_C_sv10_miss

# 임계 재조정 — 검증셋에서 고르고 평가셋에서 확인. 운용 기준은 --knee (무릎 규칙):
# 누락↔Warning오경보, A재현↔Alarm오경보 두 독립 곡선에서 각각 이상점 최근접점.
# (예산 방식 --false-ratio 는 Warning 예산이 느슨해 w 가 스윕 바닥까지 내려갔음)
python -m vts.threshold --pred preds/tcn_C_sv10_miss --dataset data/dataset_hyst_sv10 \
    --fit-valid --knee --save-preds preds/tcn_C_sv10_miss_op

# 평가 — 모델 종류 무관
python -m vts.evaluate --pred preds/tcn_C_sv10_miss_op --label ytau \
    --dataset data/dataset_hyst_sv10 \
    --sessions session_4 session_7 session_11 session_15

# LightGBM 베이스라인 (비교용. 현재 운용 경로는 아님)
python -m vts.lgbm --cache                    # 통계 피처만 추출
python -m vts.lgbm --label ytau --feat-set C
```

모든 임계값은 CLI 인자로 노출되어 있어 코드 수정 없이 재실험할 수 있습니다.

### 단위 규약

**계산은 SI, 저장·표시는 해사 단위.** 상수와 변환은 `src/vts/units.py` 한 곳에 있습니다.

| 종류 | 단위 | 컬럼 접미사 | 예 |
|---|---|---|---|
| 거리 | nm | `_nm` | `rng_nm`, `dcpa_nm` |
| 속력·접근속도·상대속도 | kt | `_kt` | `sog`, `range_rate_kt` |
| 시간 (TCPA, τ) | 분 | `_min` | `tcpa_min`, `tau_min` |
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
uv sync
```

Python >= 3.11. 주요 의존성: duckdb, polars, pandas, numpy, scipy, pyarrow,
matplotlib, torch(cu121), jupyter.

전처리·정규화·세션화·라벨은 **DuckDB(CPU)** 로, 페어링은 **scipy cKDTree + numpy(CPU)** 로
동작합니다. 전 세션 정규화가 24코어 기준 수십 초 규모라 이 단계는 GPU 이식의 실익이 없습니다.

GPU 는 TCN 학습에서 씁니다(3080 Ti 12GB 실측). bf16 autocast 기본, 에폭당 41초.
