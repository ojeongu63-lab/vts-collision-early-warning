# vts 기술 문서 — 부산항 VTS 충돌위험 예측

2026-08-28 기준 **현행** 파이프라인의 기록입니다. 원본 트랙 스트림 → 전처리 → 실제 근접 사건 라벨 →
TCN 학습 → 무릎 임계 → 3초 틱 스트리밍 판정 → 평가 콘솔까지. **모든 수치는 실측이며 파일 위치를 함께 적었습니다.**

> 문서 속 경로(`src/…` · `reports/…` · `data/…` · `models/…`)는 학습 폴더 [`train/`](../train/) 기준입니다.
> `data/`·`models/` 는 기관 데이터와 그것으로 학습한 가중치라 공개 저장소에는 없습니다.
> 9·10장(2026-10월)은 새 데이터 검증과 운영 구조로, 각 폴더의 README 가 문서입니다.

---

## 한 문장 요약

> 두 선박의 **최근 10분 항적**(10초 격자 60칸, 3분 이상 채워지면 판정)으로 **실제 근접 사건**(거리 0.5nm 구간의
> 최소거리 ≤0.3nm)의 **최근접 시각 T\* 까지 남은 시간 τ′** 를 예측해 IALA G1110 의 4등급(평시 / Warning / Alarm /
> Emergency)으로 내보냅니다. 기준선은 **등속 외삽(CV)** — ARPA·ECDIS 가 지금 하는 계산입니다.

---

## 현행 운용 기준 (2026-08-27 확정)

| 항목 | 값 |
|---|---|
| 라벨 | 실제 근접 사건 (`data/labels_actual`, `src/vts/label.py`) — [2. 라벨 설계](2-label.md) |
| 학습셋 | `data/dataset_actual` (시퀀스 60×18 + 정적 12, min_fill 0.3, 완충지대 사용) — [7. 입력 피처 명세](7-features.md) |
| 모델 | 피처셋 B TCN `models/tcn_B_actual` (파라미터 300,737) — [4. 모델과 학습](4-model.md) |
| 임계 | 검증셋 무릎 규칙 **[W 0.33, A 1.79, E 2.65]** (`thresholds_op.json`) — [5. 임계와 운용 조정](5-threshold.md) |
| 실시간 | `src/vts/stream.py` 3초 틱 판정기(정지 유예 180초) + 평가 콘솔 `reports/stream_console` — [8. 스트리밍 판정과 콘솔](8-streaming.md) |

**평가셋**(session_4·7·11·15, 591,468 표본, 278.8시간) 성적:

```
                  누락    A잡음   Alarm 오경보/h   Warning 오경보/h   사건 예고 중앙 / ≥10분
TCN (운용점)     14.8%   97.6%       1.02             8.62            8.0분 / 41%
CV (등속 외삽)   29.0%   81.6%       1.79             9.17            6.7분 / 37%
라벨 자체 상한                                                          11.5분 / 53%
```

허용 오경보(Alarm 이상 2.5건/h)를 충족합니다. 관제범위(4개 섹터) 안만 보면 라벨 경보 프레임 누락 0.6~2.0%,
Alarm 오경보 0.6~2.1/h — 누락의 대부분은 부산항 밖 해역에서 납니다. → [6. 결과와 한계](6-results.md)

---

## 문서 구성

| # | 문서 | 내용 |
|---|---|---|
| 1 | [문제와 데이터](1-data.md) | 원본(3초 트랙 스트림, KST) → 정제 → 10초 격자 → 8nm 페어링 → 조우 세션. 전처리 임계값의 실측 근거 |
| 2 | [라벨 설계](2-label.md) | 실제 근접 사건 · τ′ · 4등급 · 관제대상 범위 · 제외 규칙(마스크). 옛 투영 진입 라벨을 버린 근거 |
| 3 | [지표 설계](3-metrics.md) | 평시 94~97% 에서 무엇을 보면 안 되는가. 누락·오경보/h·사건 예고 시간, 콘솔의 관제범위 안 지표 |
| 4 | [모델과 학습](4-model.md) | 등급 회귀 TCN, 분할, 학습 설정, LightGBM 과의 비교, 기각한 변형 |
| 5 | [임계와 운용 조정](5-threshold.md) | 세 경계의 독립성, 무릎 규칙, 재학습 없이 경보량을 바꾸는 법 |
| 6 | [결과 · 한계](6-results.md) | 배치·스트리밍·관제범위 안 성적, 예고 시간 분석, 남은 과제 |
| 7 | [입력 피처 명세](7-features.md) | 동적 18 · 정적 12 피처의 뜻·원천·단위·정규화 |
| 8 | [스트리밍 판정과 콘솔](8-streaming.md) | 실시간 판정 규칙(수신·틱·정지 유예·육지 플래그), 배치 대조, 평가 콘솔(실시간 모드·시나리오), 콘솔 서버 내부(API 행 형식·캐시·시나리오 JSON) |
| 9 | [새 데이터에서 검증 — `eval/`](../eval/README.md) | 처음 보는 부산 AIS 원문(NMEA)으로 재학습 없이 평가. 결과·해석·평가 밖 사건 ([실행 순서](../eval/scripts/README.md)) |
| 10 | [운영 구조 — `serving/`](../serving/README.md) | Kafka 해독·판정 서비스, 원문 파일 판정과의 행 단위 대조, 재시작 복구, 지금 구성 vs 실무 구성 |

옛 라벨(등속 투영 진입 τ)과의 항목별 대조·근거·성적은 `reports/actual/label_redefinition_compare.html` 에 있습니다.

---

## 이 프로젝트를 이해하는 열쇠

**① 정답은 "일어난 일"입니다.** 옛 라벨은 등속 투영으로 계산한 "진입"을 정답으로 삼았는데 그 41~51% 가 실제로는
0.5nm 안까지 오지 않았고, 옛 Warning 프레임의 91% 가 미래 기동에 의존했습니다. 새 라벨은 실제로 0.3nm 안까지
들어온 사건만 정답으로 삼습니다. → [2](2-label.md)

**② 등속 외삽(CV)이 판단 기준입니다.** 새 라벨에서 CV 는 예고 프레임의 68~73% 를 맞힙니다. 모델의 가치는 그 위에
얹는 14%p(누락 29→15%)와 절반의 Alarm 오경보입니다. → [3](3-metrics.md), [6](6-results.md)

**③ 평시가 94~97% 라 정확도·macroF1·MAE 를 쓰면 안 됩니다.** 누락과 오경보/h 를 항상 쌍으로 봅니다. → [3 §3.2](3-metrics.md)

**④ 세 임계 경계는 독립입니다.** 누락·Warning 오경보는 W 경계만, Alarm 재현·Alarm 오경보는 A 경계만의 함수입니다.
운용점은 모델이 아니라 임계(Warning 오경보 허용치)로 정합니다. → [5](5-threshold.md)

**⑤ 실시간 판정은 미래를 보지 않습니다.** 판정기는 t 까지 받은 메시지만 쓰고, 재생과 실시간의 결과가 같습니다.
그래서 안정성(정지 유예, 기호 유예)은 판정 단계의 상태기계로 만듭니다. → [8](8-streaming.md)

**⑥ 라벨을 바꿨으면 두 실험의 숫자는 같은 자가 아닙니다.** 옛 라벨의 누락 15% 와 새 라벨의 누락 15% 는 다른
시험지의 점수입니다. → `label_redefinition_compare.html` §6

---

## 남은 과제

| # | 과제 | 성격 |
|---|---|---|
| 1 | 60초 수신 공백으로 배·쌍이 사라지는 문제 (session_15 경보 끊김의 73%) | 판정기 유예 파라미터 — 정지 유예와 같은 방식 |
| 2 | 정지 표적 페어링 (sog 0 인 배와의 쌍) | 라벨·학습셋·재학습 필요 |
| 3 | 세션 끊김에 걸친 τ′ 이어붙이기 (사건의 8%, 이득 ≤3분) | 라벨 |
| 4 | 콘솔의 마스크 억제 (접현·동행 쌍의 경보 표시 규칙) | 화면 규칙 |
| 5 | 6nm 진입 사건의 ≥10분 예고 76 → 93%(라벨 상한) 간격 | 모델/입력 진단 |
| 6 | Warning 오경보 8.6/h 의 운용 수용성, Alarm 경계 5분(T_REQ)의 근거 | 운용 검증 |

자세한 것은 [6 §6.7](6-results.md).

---

## 재현 (요약 — `train/` 에서, 전체 명령은 [train/README](../train/README.md))

```bash
python -m vts.label                      # 8세션 라벨 (~2분)         → data/labels_actual
python -m vts.dataset                    # 학습셋 (~11분)             → data/dataset_actual
python -m vts.verify                     # 정의 일치·미래 누설 검사
python -m vts.tcn --feat-set B --epochs 20 --select miss --ckpt-dir models/tcn_B_actual --out preds/tcn_B_actual
python -m vts.threshold --pred preds/tcn_B_actual --fit-valid --knee --save-preds preds/tcn_B_actual_op
python -m vts.evaluate --pred preds/tcn_B_actual_op --sessions session_4 session_7 session_11 session_15
python -m vts.stream --session session_4 --tick 3 --ships --tag _full      # 스트리밍 판정 표 (세션 전체)
python reports/stream_console/server.py                                    # 평가 콘솔 http://127.0.0.1:8766 (#…&demo=1: 선박 별칭·날짜 숨김)
```
