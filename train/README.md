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

# 페어링 -> 세션화 -> 라벨 -> 학습셋
python -m vts.pairing session_9 --radius 8
python -m vts.sessionize session_9 --radius 6 --gap 180 --min-dur 120
python -m vts.label session_9 --horizons 3 5 10 15
python -m vts.dataset session_9 --k 10 --stride 60

# 학습셋 변환 검증 — 미래 정보 누설까지 확인
python -m vts.verify
python -m vts.verify session_2 --samples 300

# 히스테리시스 라벨 — 라벨만 다시 만들고 학습셋은 배열만 갈아끼움 (22초)
python -m vts.label --hysteresis --emg-tc 5 --out-dir data/labels_hyst
python -m vts.relabel --labels data/labels_hyst --out data/dataset_hyst \
    --verify data/labels          # 재구성 경로가 기존 배열을 재현하는지 확인

# 모델 학습 — τ 라벨, 피처셋 C(제원+SV10) 권장
python -m vts.tcn --label ytau --feat-set C --epochs 20 \
    --dataset data/dataset_hyst \
    --ckpt-dir models/tcn_hyst_C --out preds/tcn_hyst_C

# 재추론만 (원출력 저장 / 학습 없이)
python -m vts.tcn --label ytau --feat-set C --eval-only \
    --dataset data/dataset_hyst \
    --ckpt-dir models/tcn_hyst_C --out preds/tcn_hyst_C

# 임계 재조정 — 검증셋에서 고르고 평가셋에서 확인
python -m vts.threshold --pred preds/tcn_hyst_C --dataset data/dataset_hyst \
    --fit-valid --sweep-w 0.25 0.45 0.10 \
    --sweep-a 1.15 1.30 1.45 1.60 1.75 1.90 \
    --false-ratio 2.0 2.0 --save-preds preds/tcn_hyst_C_op

# 평가 — 모델 종류 무관
python -m vts.evaluate --pred preds/tcn_hyst_C_op --label ytau \
    --dataset data/dataset_hyst \
    --sessions session_4 session_7 session_11 session_15

# LightGBM 베이스라인 (비교용. 현재 운용 경로는 아님)
python -m vts.lgbm --cache                    # 통계 피처만 추출
python -m vts.lgbm --label ytau --feat-set C
```

모든 임계값은 CLI 인자로 노출되어 있어 코드 수정 없이 재실험할 수 있습니다.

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
