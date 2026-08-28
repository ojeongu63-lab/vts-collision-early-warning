# vts 기술 문서 — 부산항 VTS 충돌위험 예측

> **⚠ 구판 안내 (2026-08-28):** 이 문서는 2026-08-21 기준의 옛 라벨(등속 투영 진입 τ, `labels_hyst`)과 그때의 모델·성적을 서술합니다. 2026-08-26 라벨이 **실제 근접 사건**(거리 ≤0.5nm 구간의 최소거리 ≤0.3nm, T* 까지의 τ′)으로 재정의되어 학습셋(`data/dataset_actual`)·모델(`models/tcn_B_actual`)·임계가 바뀌었습니다. 현재 정의는 `src/vts/label.py` 독스트링과 README, 옛/새 정의의 대조·근거·성적은 `reports/actual/label_redefinition_compare.html` 을 보세요.

AIS 원본 2억 7천만 행에서 충돌위험 예측 모델까지의 전 과정. **모든 수치는 실측이며
근거를 함께 적었습니다.**

---

## 한 문장 요약

> 두 선박의 **최근 10분 항적**으로 **근접상황 진입까지 남은 시간(τ)** 을 예측해
> IALA G1110 의 4등급으로 내보냅니다. 기준선은 **등속직진(CV)** — ARPA·ECDIS 가
> 지금 하는 계산입니다.

---

## 현재 성적

평가셋 584,614 샘플 / 관측 277.6시간 / 피처셋 C + 히스테리시스 라벨 + 운용 임계

```
              오경보A/h   오경보W/h     누락    W재현   선행률   깜빡임
모델             2.54      15.93     0.153   0.599   0.476   1.56
CV               1.65      11.41     0.458   0.075   0.180   1.20
```

**허용 오경보율 Alarm 이상 2.5건/h 기준을 충족합니다.**

---

## 문서 구성

| # | 문서 | 내용 |
|---|---|---|
| 1 | [문제와 데이터](1-data.md) | 원본 → 전처리 → 조우 탐지. **모든 임계값의 실측 근거** |
| 2 | [라벨 설계](2-label.md) | τ 정의, 4등급 매핑, 히스테리시스. **왜 DCPA 조건이 필수인가** |
| 3 | [지표 설계](3-metrics.md) | 평시 86.88%에서 무엇을 보면 안 되는가 |
| 4 | [모델과 학습](4-model.md) | TCN 구조, 피처셋 A/B/C/D, 절제실험 |
| 5 | [임계와 운용 조정](5-threshold.md) | 재학습 없이 경보량을 바꾸는 법 |
| 6 | [결과 · 기각 · 한계](6-results.md) | 성적, 기각한 시도들, 남은 과제 |

---

## 이 프로젝트를 이해하는 열쇠 다섯 개

**① 등속직진(CV)이 판단 기준입니다** — 모델 단독 점수는 의미가 없습니다. 등속에서
TCPA 는 산수이고 **DCPA 는 누군가 기동해야만 변합니다.** 그래서 모델의 기여분은 곧
"기동을 미리 읽어낸 만큼"입니다. → [1 §1.2](1-data.md)

**② 진입 정의에 DCPA 조건이 없으면 예측 문제가 아닙니다** — TCPA 만으로 정의하면
CV 가 82%를 맞힙니다. DCPA 조건을 넣으면 32%로 떨어집니다. → [2 §2.3](2-label.md)

**③ 평시가 86.88%라 정확도·macroF1·MAE 를 쓰면 안 됩니다** — 실제로 이 함정 때문에
"선박 제원이 기여하지 않는다"는 잘못된 결론을 낸 적이 있습니다.
→ [3 §3.2](3-metrics.md)

**④ 에피소드 키는 항상 `(session, sid, dir)` 입니다** — `sid` 는 VTS 세션 안에서만
고유합니다. 이 함정에 **세 번** 걸렸습니다. → [1 §1.8](1-data.md), [3 §3.5](3-metrics.md)

**⑤ 라벨을 바꿨으면 두 실험의 숫자는 같은 자가 아닙니다** — 반드시 라벨이 일치하는
구간에서만 비교하십시오. → [2 부록 A.5](2-label.md)

---

## 남은 과제

| # | 과제 | 비용 | 기대 효과 |
|---|---|---|---|
| 1 | **완충지대를 입력 시퀀스에 사용** | 파이프라인 수정 | 탈락 프레임 29.6% 회복 |
| 2 | **전자해도(ENC) 확보 → 지형 필터** | 외부 자료 필요 | **Warning 밴드의 유일한 경로** |
| 3 | `T_REQ` 운용 검증 | 관제 절차 확인 | 라벨 경계 근거 확립 |

자세한 것은 [6 §6.11](6-results.md).

---

## 재현

```bash
# 학습
python -m vts.tcn --label ytau --feat-set C --epochs 20 \
    --dataset data/dataset_hyst \
    --ckpt-dir models/tcn_hyst_C --out preds/tcn_hyst_C

# 임계 재조정
python -m vts.threshold --pred preds/tcn_hyst_C --dataset data/dataset_hyst \
    --fit-valid --sweep-w 0.25 0.45 0.10 \
    --sweep-a 1.15 1.30 1.45 1.60 1.75 1.90 \
    --false-ratio 2.0 2.0 --save-preds preds/tcn_hyst_C_op

# 평가
python -m vts.evaluate --pred preds/tcn_hyst_C_op --dataset data/dataset_hyst \
    --sessions session_4 session_7 session_11 session_15 --label ytau
```

기준선 태그: `baseline-grade-regression`

---

## 기타

- `deck/README.md` — 파트 1 발표 자료 지침(PPTX 는 `deck/build.py` 가 `docs/1-data.md` ~
  `docs/6-results.md` 를 직접 읽어 생성합니다). 문서 본편이 아닙니다.
- `brief/report.md` — 6개 문서 전체를 압축한 진행 보고. 이 역시 문서 본편이 아닙니다.
