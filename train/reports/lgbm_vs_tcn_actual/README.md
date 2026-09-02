# LightGBM vs TCN — 새 라벨(실제 근접 사건)에서 같은 자로 비교 (2026-08-28)

옛 `models/lgbm`(08-18, 옛 라벨·피처셋 C)은 `tcn_B_actual` 과 라벨이 달라 비교 불가였고
08-28 삭제됨. 여기서는 LightGBM 을 **같은 학습셋·분할·타깃·임계 규칙·평가 코드**로
다시 만들어 비교했다.

| 조건 | LightGBM `lgbm_B_actual` | TCN `tcn_B_actual` |
|---|---|---|
| 학습셋 | `data/dataset_actual` (min_fill 0.3) | 같음 |
| 학습/평가 세션 | 2·6·9·12 / 4·7·11·15 | 같음 |
| 검증 분할 | 선박쌍 md5 해시 85/15 | 같음 (같은 `pair_hash`) |
| 입력 | 시퀀스 18 → 통계·물리 파생 77 + 정적 12 = 89 | 시퀀스 18 + 정적 12 (TCN) |
| 타깃 | 등급 0~3 회귀 (L1) | 등급 회귀 (smooth L1) |
| 운용 임계 | 검증셋 무릎 규칙 [0.35, 1.91, 2.40] | 검증셋 무릎 규칙 [0.33, 1.79, 2.65] |
| 학습 비용 | 피처 추출 28s + 학습 224s (CPU 24스레드, 1,798트리) | GPU 20 epoch |

## 1. 무릎 운용점에서의 성적 (평가셋 591,468 표본, 278.8h)

| | LightGBM | TCN | CV |
|---|---|---|---|
| 누락 (실제 경보를 평시로) | 25.0% | **14.8%** | 29.0% |
| Warning 오경보/h | 5.49 | 8.62 | 9.17 |
| Alarm 오경보/h | 0.95 | 1.02 | 1.79 |
| A잡음 (Alarm 이상을 W 로라도) | 96.0% | 97.6% | 81.6% |
| A재현 / A정밀 | 64.2% / 89.4% | 67.1% / 80.4% | 56.2% |
| CV 불일치 구간 정확도 | 33.5% | **39.0%** | 0 |
| 사건 예고 중앙 / ≥10분 | 6.5분 / 28% | **8.0분 / 41%** | 6.7분 / 37% |
| Warning 선행률 | 0.723 | 0.754 | 0.626 |

무릎 규칙이 두 모델에 **다른 Warning 예산**을 골랐으므로(5.5 vs 8.6/h) 이 표의 누락은
그대로 비교하면 안 된다. 아래 곡선으로 같은 예산에서 읽는다.

## 2. 같은 Warning 오경보 예산에서의 누락 (평가셋 W 임계 스윕, A·E 고정)

| Warning 오경보/h | LightGBM 누락 (w) | TCN 누락 (w) | 차이 |
|---|---|---|---|
| ≈10.0 | 15.9% (0.05, 스윕 바닥) | 11.8% (0.25) | TCN −4.1%p |
| ≈8.0 | 18.7% (0.10) | 15.7% (0.35) | TCN −3.0%p |
| ≈7.1 | 20.4% (0.15) | 17.5% (0.40) | TCN −2.9%p |
| ≈5.6 | 25.0% (0.35) | 21.7% (0.50) | TCN −3.3%p |
| ≈4.4 | 28.3% (0.55) | 25.9% (0.60) | TCN −2.4%p |
| ≈3.1 | 34.1% (0.85) | 33.2% (0.75) | TCN −0.9%p |

**TCN 이 모든 예산에서 누락이 낮다** (예산이 클수록 격차 3~4%p). LightGBM 은 W 임계를
스윕 바닥(0.05)까지 내려도 Warning 오경보 10/h·W재현 63% 에서 멈춘다 — L1 회귀가 평시
94% 에 끌려 Warning 프레임 점수가 0 근처에 뭉치기 때문(macroF1 임계 W=0.10).

Alarm 축은 거의 같다: 기준 임계에서 LightGBM A재현 81.3%/오경보 1.88/h, TCN 78.3%/1.71/h.
Alarm 은 현재 dcpa/tcpa 로 거의 결정되는 구간이라 두 모델이 갈리지 않는다.

## 3. 결론

- 새 라벨에서도 **TCN 이 LightGBM 보다 낫다**. 격차는 Warning 구간(기동을 미리 읽어야
  하는 곳)에 집중되고, Alarm 구간은 동률.
- LightGBM 이 TCN 보다 나은 지표는 Alarm 정밀도(89 vs 80%)와 학습 비용뿐.
- 피처 중요도 상위: `rng_nm_last`, `rng_over_dcpa`, `t_to_close`, `dcpa_nm_last`,
  `tcpa_min_last` — 현재값이 지배하고 추세 피처는 `range_rate_slope_r` 이 11위. 시퀀스를
  통계로 압축하면 기동 신호가 흐려진다는 옛 진단(docs/4-model §4.2)이 새 라벨에서도 유효.

## 파일

- `train_lgbm_B_actual.txt` — 학습 로그 (피처 중요도 20)
- `threshold_{lgbm,tcn}_B_actual_knee.txt` — 검증셋 무릎 규칙 + 평가셋 확인
- `evaluate_{lgbm,tcn}_B_actual_op_knee.txt` — evaluate.py 전체 표 (같은 코드로 같은 날 재실행)
- `sweep_w_eval_{lgbm,tcn}_B_actual.txt` — 평가셋 W 임계 곡선 (§2 의 원자료)
- 모델·예측: `models/lgbm_B_actual/`, `preds/lgbm_B_actual{,_op}/`. 피처 캐시 `data/features/dataset_actual/`(1.4G)는
  2026-09-02 정리로 삭제 — 재학습 때 `python -m vts.lgbm --cache`(약 30초)로 다시 만들어짐

## 재현

```bash
python -m vts.lgbm --feat-set B                                   # ≈4.5분
python -m vts.threshold --pred preds/lgbm_B_actual --fit-valid --knee --save-preds preds/lgbm_B_actual_op
python -m vts.evaluate --pred preds/lgbm_B_actual_op --sessions session_4 session_7 session_11 session_15
python -m vts.threshold --pred preds/lgbm_B_actual --sweep-w 0.05 1.00 0.05   # 평가셋 곡선 (저장 없음)
```
