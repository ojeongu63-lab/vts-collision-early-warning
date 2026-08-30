# reports/actual — 실제 근접 사건 라벨 파이프라인의 공식 산출물 (2026-08-27 확정 운용 기준)

| 파일 | 내용 |
|---|---|
| `label_actual.log` | 8세션 라벨 생성 로그 — 사건 수·마스크·등급 비율·예고 시간·CV 일치 |
| `dataset_actual.log` | 학습셋 `data/dataset_actual` 생성 로그 (min_fill 0.3 = 3분 이력부터 표본, 앞 패딩) |
| `verify_actual.log` | 학습셋 정의 일치 검사(verify.py) — 8세션 통과 |
| `train_tcn_B_actual.log` | `models/tcn_B_actual` 학습 로그 (피처셋 B, 학습 2·6·9·12, --select miss) |
| `threshold_tcn_B_actual_knee.log` | 검증셋 무릎 규칙 임계 [0.33, 1.79, 2.65] → `thresholds_op.json` |
| `evaluate_tcn_B_actual_op_knee.txt` | **공식 평가** (평가 4·7·11·15, 591,468 표본): 누락 14.8% · A잡음 97.6% · Alarm 오경보 1.02/h · 예고 8.0분 |
| `label_redefinition_compare.html` | 옛 투영 진입 라벨 vs 새 라벨 — 항목별 차이·근거·성적 대조 (아티팩트 원본) |

LightGBM 과의 비교는 `reports/lgbm_vs_tcn_actual/`. 채택하지 않은 변형(10분 이력 요구 학습셋, 손실 가중 1·4·6·6, 교차 평가)의 로그는
2026-08-28 정리로 삭제했고 결론만 남깁니다: 가중은 운용점 이동일 뿐 순위 개선이 아니었고(누락 곡선 동일), 3분 이력부터 표본을 쓰는
현재 학습셋이 누락 17.6→14.8% 로 개선되어 채택됨.
