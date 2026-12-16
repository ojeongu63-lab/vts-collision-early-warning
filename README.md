# 부산항 VTS 충돌위험 조기경보

**정답을 다시 정의해 놓친 위험을 절반으로 — 부산항 VTS 충돌위험 조기경보**

> Early warning of ship-to-ship close approaches for Busan Port VTS, built from 270M radar-track rows.
> Redefining the ground truth — from "projected CPA" to "actually came within 0.3 nm" — halved the missed-risk rate of the ARPA-style constant-velocity baseline (14.8% vs 29.0%).
> Then validated on unseen raw AIS without retraining, and moved into Kafka decode/judge services checked row by row against offline runs.

| 놓친 위험 | 잘못 울린 Alarm | 예고 시간 (중앙) | 실시간 판정 = 배치 |
|---|---|---|---|
| **14.8%** | **1.02건/h** | **8.0분** | **99%** |
| 현장 장비 방식 29.0%의 절반 | 장비 방식 1.79 · 허용 2.5 이내 | 장비 방식 6.7분 · 정답 자체 상한 11.5분 | 3초 틱 판정과 배치 예측의 등급 일치 99.0~99.4% |

학습에 쓰지 않은 평가 4구간 279시간 기준입니다. 장비 방식은 현장 레이더(ARPA)가 하는 “지금 방향·속도 그대로” 계산(등속 외삽, CV)입니다.

## 세 단계

| 단계 | 한 일 | 대표 숫자 | 어디 |
|---|---|---|---|
| **1. 만들었다** | 항적 2.7억 행 → 정제·10초 격자·조우 탐지 → **‘실제로 가까워진 일’로 다시 정의한 정답** → TCN → 무릎 규칙 임계 → 3초 틱 실시간 판정기·관제 화면 | 누락 14.8% (장비 방식 29.0%) | [`train/`](train/README.md) · [`docs/`](docs/README.md) |
| **2. 새 데이터에서 검증했다** | 처음 보는 부산 AIS 원문(NMEA)을 해독하고 제원표를 새로 만들어, 같은 규칙의 정답으로 **재학습 없이** 채점 | 누락 15.29% (장비 방식 29.65%) · Alarm 오경보 7.13건/h — 학습 평가의 7배지만 시간당 경보 자체가 6배인 교통량 차이 · 표본 1,260만 | [`eval/`](eval/README.md) |
| **3. 운영 구조로 옮겼다** | 판정기를 파일·Kafka 와 떼어 내 Kafka 해독·판정 서비스로. 원문 파일 판정과 **행 단위 대조**, 강제 종료 뒤 재시작 복구 | 판정 열 12개 다른 행 0 · 틱당 32~204ms (예산 3초) | [`serving/`](serving/README.md) |

**[케이스 스터디 읽기 →](https://ojeongu63-lab.github.io/vts-collision-early-warning/)** — 전환점·진단·실패한 시도까지 담은 긴 글입니다.
파일 하나짜리라 [`docs/case-study/index.html`](docs/case-study/index.html) 을 받아 브라우저로 열어도 됩니다.

![관제 화면 — 운용 모드](docs/case-study/shot_live.png)

*관제 화면(평가 콘솔) 운용 모드 — 그 시각까지 받은 메시지만으로 판정한 경보 쌍과 경보 목록. 공개용 캡처는 시연 모드로 찍어 선박 코드를 별칭(S001…)으로 바꾸고 날짜를 숨겼습니다.*

![관제 화면 — 사후 검토 모드의 사례 집중 보기](docs/case-study/shot_case.png)

*사후 검토 모드 — 사례 항법으로 고른 경보 쌍을 두 척 집중 보기와 쌍 시계열(위험 점수 r · 거리 · 스트리밍 판정 띠)로 봅니다.*

## 구조

```
[train/ 학습 경로 — 배치, 필요할 때만]
  원본 트랙 2.7억 행 ─▶ 정제 · 10초 격자 ─▶ 조우 탐지(8해리 쌍) ─▶ 정답(실제 근접 사건) · 학습셋 ─▶ TCN 학습 ─▶ 무릎 임계 3개
                                                                                     └─ 운용에 넘기는 것: 가중치 + 임계 (2.9MB)
[train/ 운용 경로 — 3초마다]
  메시지 수신 ─▶ 틱: 등속 외삽 · 8해리 페어링 · 쌍별 10분 이력 ─▶ 판정기(양방향 추론 → 등급) ─▶ 판정 표 ─▶ 관제 화면

[eval/ 새 데이터 검증 — 모델·임계 고정]
  AIS 원문(NMEA) ─▶ pyais 해독 · AIS 정보만으로 만든 제원표 ─▶ 같은 규칙의 정답 ─▶ 예측 ─▶ 채점

[serving/ Kafka 서비스 — 판정기는 같은 것]
  ais.raw ─▶ [해독 서비스: 해독기 + 제원 누적기] ─▶ ais.position ─▶ [판정 서비스: 틱 구동기 → 판정기] ─▶ ais.alert
  (원문 그대로)                                    (위치 + 그 시점까지 받은 제원)                          (3초마다 경보 목록)
```

## 폴더

| 폴더 | 내용 |
|---|---|
| [`train/`](train/README.md) | 학습·운용 경로 — 파이썬 패키지 `vts`(정제부터 판정기까지), 평가 콘솔·정답 검토 화면, 실측 증빙 `reports/` |
| [`docs/`](docs/README.md) | 기술 문서 1~8장(근거·성적·재현) + 9·10장(eval · serving) 목차 |
| [`eval/`](eval/README.md) | 새 데이터 검증 — 원문 해독·제원표·채점 스크립트, 결과 원문 `results/` |
| [`serving/`](serving/README.md) | Kafka 해독·판정 서비스 — 패키지 `vts_realtime`, `docker-compose.yml`, 대조 도구 |
| [`docs/case-study/`](docs/case-study/) | 케이스 스터디 원본(`portfolio.html`)과 빌드(`build.py` → `index.html`), 사례 익명화(`anon.py`) |
| [`tests/`](tests/) | 공개판 검사 — 올라가는 파일에 선박 식별자·내부 주소 꼴이 없는지, 사례 익명화. push 마다 GitHub Actions 로 |

세 폴더는 uv 작업 공간 하나입니다(`uv.lock` 하나, Python 3.11). 저장소 루트에서 `uv sync`.

## 기술 스택

Python 3.11 · uv · DuckDB · NumPy · SciPy · PyTorch(TCN) · LightGBM · pyais · Kafka 4.3(KRaft, confluent-kafka) · Docker Compose ·
표준 라이브러리 HTTP 서버 + 바닐라 JS

## 역할과 기간

- **재직 중 1인 수행한 업무 프로젝트 · 데이터와 모델 가중치는 기관 소유라 공개본에서 제외**
- 데이터 · 정답 설계 · 모델 · 실시간 판정기 · 화면 · Kafka 서비스 · 문서를 혼자 맡았습니다.
- 2026-08-10 ~ 10-28. 커밋 84개(학습 08-10 ~ 09-02, 새 데이터 검증·운영 구조 10월)는 원래 세 저장소의 기록을 합친 것으로,
  날짜와 메시지는 그대로 두고 기관 데이터 파일과 선박 식별자만 기록 전체에서 빼거나 가짜 값으로 바꿨습니다.
- 개발에 AI 코딩 도구 Claude Code 를 활용했습니다.

## 이 저장소에 없는 것

- **기관 데이터** — 원본 트랙, AIS 원문, 선박 제원표·매핑 테이블, 정답(라벨)·학습셋, 판정 표.
- **모델 가중치**(`train/models/`)와 예측(`train/preds/`) — 기관 데이터로 학습한 것이라 뺐습니다.
- 그래서 **코드는 읽기용**입니다. 받아서 바로 돌지는 않고, `uv sync` 뒤 패키지 import 와 주요 명령의 `--help` 까지만 데이터 없이 됩니다.
  각 폴더 README 의 실행법은 데이터가 있을 때의 것을 그대로 남겼습니다.
- 선박 식별자는 형식만 같은 가짜 값입니다 — 해시 선박 코드는 `ship_01`…, MMSI 는 `100000001`…. 사례의 두 배는 “예선 A · 화물선 B”, 캡처의 배는 S001… 별칭입니다.

지형 자료는 공공데이터라 직접 받을 수 있습니다.

| 자료 | 받는 곳 | 두는 곳 · 쓰는 코드 |
|---|---|---|
| 해안선 · 선석 · 통항분리구역 SHP | 공공데이터포털(data.go.kr) 파일 데이터 「해양수산부 국립해양조사원_해안선」 · 「…_선석」 · 「…_통항분리구역」 | `train/data/static/` · `train/src/vts/geo.py` |
| 정박지 · 도선구역 좌표 | 해양경찰청 VTS 안내 페이지 (주소는 스크립트 안에) | `train/reports/label_review/build_kcg_areas.py` |
| 지도 오버레이(해안선·항만 구조물·해사 객체) | OpenStreetMap · OpenSeaMap (Overpass API) | `train/reports/label_review/fetch_osm_overlay.py` |
