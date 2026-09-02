# 8. 스트리밍 판정과 평가 콘솔

**이전 ←** [7. 입력 피처 명세](7-features.md) · **처음으로 →** [문서 목차](README.md)

---

## 8.1 판정기 — `src/vts/stream.py`

원본은 AIS 원 메시지가 아니라 **배마다 ~3초(위상 제각각)로 갱신되는 레이더 추적기/융합 트랙 스트림**입니다
([1 §1.3](1-data.md)). 판정기는 이 메시지를 수신 시각 순으로 밀어 넣고 3초 틱마다 **그때까지 받은 것만으로** 판정합니다.
미래를 보는 곳이 없으므로 기록 데이터 재생과 실시간의 결과가 같습니다.

```
① 수신 (메시지마다)   선박 상태 갱신 — 좌표 범위 검사, SOG > 40kt 거부, COG 측정불가(3600) 처리,
                       위치 점프(> 40kt) 거부, 현재 상태보다 오래된(늦게 온) 메시지 무시.
                       sog > 1kt 이고 COG 유효면 '마지막 이동 시각' 갱신
② 틱 (3초)             마지막 수신 후 60초(COAST_MAX) 안인 배만 활성, 위치는 틱 시각까지 등속 외삽
   페어링              활성 & COG 유효 & (sog > 1kt  또는  마지막 이동 후 180초 안 — 정지 유예) 인 배 사이 8nm 쌍
   이력                쌍마다 10초 슬롯 링버퍼(60칸 = 10분)에 격자 시각에 가장 가까운 틱의 값을 저장
   판정 대상           거리 6nm 안 · 양쪽 제원(길이) 있음 · 관제대상 포함 · 이력 채움 ≥ 30%
   추론                두 방향(자선 a / 자선 b) 시퀀스 + 정적 피처 → 모델 r → 임계 [0.33, 1.79, 2.65] 로 등급
   육지 플래그          두 척을 잇는 직선이 공식 해안선과 교차하면 land = 1 (15초마다 재판정). 판정은 그대로, 억제는 화면
③ 출력                 판정 표 parquet (6nm 안 모든 쌍·틱, 판정 안 한 쌍은 g = −1) + --ships 선박 표
```

**정지 유예 180초** (2026-08-28): 저속 표적의 sog 가 1kt 근처에서 흔들리면 쌍이 3초마다 생겼다 사라져 경보 목록이
깜빡였습니다(s4 경보 중 끊김 3,466회, 86% 가 문턱 깜빡임). 들어올 땐 즉시, 나갈 땐 3분 뒤 — 라벨의 `RUN_GAP` 과 같은
값입니다. `--mov-hold 0` 이면 배치와 같은 규칙(매 틱 sog > 1kt)이고, 옛 표와 행·등급이 100% 일치함을 확인했습니다.
효과는 [6 §6.6](6-results.md).

**배치와 다른 점(의도된 것)**: 보간 대신 외삽, gap 은 수신 경과시간으로 근사, 세션 경계·라벨 지평 조건 없음(6nm 안이면
판정), 정지 유예. 이 차이의 총합이 `--compare` 의 등급 일치 99.0~99.4% 입니다([6 §6.3](6-results.md)).

**판정 표 열**: `ep`(틱 epoch) · `ship_a, ship_b` · `g0, r0`(자선 = a 관점 등급·원점수) · `g1, r1`(자선 = b) · `dcpa_nm, tcpa_min,
rng_nm` · `land` · `scope` · `fill` · `range_rate_kt, rel_speed_kt` · `y, sid`(라벨이 있으면 주석). 선박 표: `ep, code, lat, lon,
cog, sog, age`(마지막 수신 후 초).

성능: 부산항 100~200척 기준 틱당 6~14ms(병목은 페어링·이력 파이썬 루프, GPU 는 한가). 4세션(279h)을 병렬로 22분.

```bash
python -m vts.stream --session session_4 --tick 3 --ships --tag _full                    # 세션 전체 → reports/stream/
python -m vts.stream --session session_4 --start "2024-02-09 05:00" --hours 7 --tick 3   # 시간 창 (원본 시각 = KST)
python -m vts.stream --compare --session session_4 --tick 3 --tag _full                  # 배치 예측과 대조
```

**시각**: 원본 `szMsgSendDT` 는 시간대 정보가 없는 KST 값입니다. 파이프라인의 epoch 은 이를 UTC 로 간주해 만든 수이므로
UTC 형식으로 그대로 찍으면 KST 이고 **+9시간 하면 안 됩니다**([1 §1.3](1-data.md)).

---

## 8.2 평가 콘솔 — `reports/stream_console/`

08-25 리플레이 HTML 의 화면 구성(상단 재생 막대 · 지도 · 우측 경보 목록 · 하단 상태줄)을 그대로 두고, 데이터는 파이썬
서버(`server.py`, DuckDB)가 **판정 표가 있는 세션들을 자동 발견**해 20분 조각(400틱)으로 냅니다. 브라우저는 보는 시각 주변 조각만 받고 다음
조각을 미리 읽어 끊김 없이 재생합니다.

```bash
python reports/stream_console/server.py      # http://127.0.0.1:8766  (캐시 reports/stream_console/cache, 첫 기동 ~10초)
```

아래는 화면 규칙입니다. 서버가 내는 API 응답·행 형식·캐시 파일·시나리오 JSON 의 계약은 [§8.5](#85-콘솔-서버-내부--api--캐시--시나리오-형식)에 있습니다.

| 요소 | 규칙 |
|---|---|
| 관제범위 | 두 척 중 한 척이라도 4개 섹터 안인 쌍만 표시·집계 (부산 밖은 세지 않음). 범위 밖 배는 흐리게 |
| 육지 | `제외`(기본): 두 척 사이에 공식 해안선이 끼면 경보를 숨김 — 선택한 쌍도 억제 구간에선 경보색 대신 회색 점선 `육지` 로(지도·목록·시계열·집계가 같은 화면 등급, 2026-08-31) · `제외+표시`: 숨긴 쌍을 회색 점선으로 · `미적용` |
| 선박 기호 | 관제대상 = 거의 흰색(어두운 테두리), 아님 = 어두운 회색·작게. 삼각 = 최근 3분 안 0.5kt 이상, 원 = 정지, 속 빈 = 외삽 15초+ (기호 모양에도 유예를 두어 0.5kt 근처 깜빡임 1,496/h → 168/h) |
| 수신 두절 | **배 단위**: 조우 상대의 마지막 수신이 15초를 넘으면 경보 목록·지도 라벨·쌍 시계열 헤더의 코드 옆에 `⚠n초`(활성에서 빠지면 `⚠60s+`) — 어느 선박에 조치할지 특정. **전역**: 전 선박이 두절이면 지도 상단 띠 + 상태줄 ⚠ (원본 피드 공백 — s14 는 2.9h 에 60초+ 19회). 둘 다 그 시각까지 정보만 쓰므로 실시간 모드에서도 표시 |
| 경보 목록 | 현재 W 이상 쌍: 등급·코드·섹터·경보 지속(n분째)·관점별 조우유형(ECM-I, 서버가 틱마다 재계산)·DCPA/TCPA/거리·r |
| 클릭 | 집중 보기(두 척만, 따라감) + 지도 아래 **쌍 시계열 패널**: 스트리밍 띠(등급/평시 흰색/판정 없음/빈칸 = 쌍 없음) · 억제 띠(육지) · r(0~3.2, 임계 점선) · 거리(0~6nm). 실제 라벨을 켜면 라벨 띠·놓침 띠·τ′·T\* |
| 판정 중단 | 경보 중이던 쌍이 정지·수신 공백·6nm 이탈로 행이 없어져도 10분간 지도에 점선을 남김(이유는 선박 상태로 추정) |
| 실제 라벨 | 사후 정답 겹치기 — 라벨 점선, ⊗ 헛경보, 자주색 점선 놓침, 회색 점 마스크 |
| 사례 | 사건 전체 / 예고 문제(놓침·5분 미만·Alarm 없음) / Alarm 오경보 / Warning 오경보 + 점검용 넷. ‹ › 또는 n/p 로 이동 |
| 밀도 띠 | 5분 구간별 스트리밍 W/A/E 쌍·틱 수, 라벨 경보 있는 구간 점, 선택 범주 눈금. 클릭 = 이동 |
| 성적 | 상태줄 끝 툴팁 — 관제범위 안 사건·누락·오경보/h·예고 ([3 §3.7](3-metrics.md) 정의) |

**실시간 모드 = 운용 화면 / 해제 = 사후 검토** (2026-08-31 구분 확정): 켜면 관제사가 보는 실제 상황 —
그 시각까지 받은 것만으로 **판정만** 표시하고(밀도 띠도 완료된 5분 구간만), 라벨·사례·성적 같은 사후 정보는
숨깁니다. 우측은 **[경보 목록 | 시나리오]** 탭. 끄면 사후 검토 — 판정이 맞았는지 라벨(사후 정답)과 대조합니다.

**라벨은 선택 입력**입니다(2026-08-31): `data/labels_actual/<세션>` 이 없는 세션도 판정 표만 있으면 콘솔에
뜹니다(세션 목록에 `라벨없음`, 실시간 모드 고정 = 운용 화면 전용). 실시간 화면의 모든 요소는 판정 표·선박
표만으로 그려지므로 **진짜 새 parquet 를 라벨 없이 바로 띄울 수 있습니다.** 나중에 사후 검토가 필요해지면
`python -m vts.pipeline <세션>` 한 줄(전처리→라벨 체인 + 그 세션 콘솔 캐시 정리; 전처리 산출물이 이미
있으면 `--from label`) 뒤 재기동 — 사후 검토가 켜집니다.

**시나리오 탭**: 관제대상이 포함되고 관제범위 안인 쌍의 **판정 구간**(판정 틱이 10분 넘게 끊기면 다른 구간) 중 화면
경보가 W 이상이었던 것 전부 — 평가 4세션 기준 s4 973 · s7 1,449 · s11 548 · s15 635 개 (새 세션은 판정 표에서 자동 생성 — s10 204 등). 카드 = `코드 ↔ 코드 · ECM(a 관점 / b 관점)`,
`섹터 · 최고 등급 · 경보 시간 · 최근접 · 판정 구간 길이`. 클릭하면 **첫 화면 경보 2분 전**부터 집중 보기로 재생되어
판정 없음 → 평시 → W/A/E 로 변해가는 것을 볼 수 있습니다. 목록은 `reports/stream_console/scenarios/<세션>.json`
(없으면 자동 생성, 손으로 고쳐도 됨).

시각 이동(슬라이더·MM-DD HH:MM)은 시뮬레이션 시각을 옮기는 것이라 실시간 모드에서도 남깁니다 — 어느 시각이든 화면은
그 시각까지 것만 씁니다. 실제 시스템으로 가면 판정기의 `ingest()`(파일을 시간순으로 읽는 부분)를 수신 큐로, 콘솔을
틱마다 프레임을 밀어 넣는 구조로 바꾸면 되고 판정 루프와 화면 규칙은 그대로입니다.

---

## 8.3 라벨 검토 화면 — `reports/label_review/`

```bash
python reports/label_review/server.py        # http://127.0.0.1:8765
```

`data/labels_actual` 만 읽어 사건(유효/제외)·제외 규칙 R1~R5c·범위 밖·A결함/B정의 범주별로 조우 세션을 열람합니다.
공식 층(해안선·통항분리·선석), 해경 정박지·도선구역(`build_kcg_areas.py`), OSM 오버레이(`fetch_osm_overlay.py`)를
같이 그립니다. 항적은 `data/grid` 에서 읽습니다.

---

## 8.4 추론 패키지 — `dist/vts-inference`

원본 세션 parquet 하나를 넣으면 판정 표 + 선박 표 + 경보 CSV 가 나오는 독립 패키지(21MB, zip 20.6MB). `src/vts` 모듈 18개(2026-08-28 빌드 — 08-31 추가된 `pipeline.py` 는 없음),
`models/tcn_B_actual`, `data/static`(제원·섹터·해안선 캐시), `data/dataset_actual/spec.json`, 샘플 원본(session_11),
기준 출력(2시간 창)과 `compare.py`(재현 확인, 등급 일치 100% PASS)로 구성됩니다. 평가 콘솔은 라벨이 필요해 넣지
않았습니다. 구성과 주의는 패키지의 README.

```bash
./run_stream.sh session_11 --start "2024-09-04 05:00" --hours 2     # 2시간 창: GPU 40초
python compare.py                                                   # 기준 출력과 대조
```

---

## 8.5 콘솔 서버 내부 — API · 캐시 · 시나리오 형식

평가 콘솔은 `reports/stream_console/server.py`(표준 라이브러리 `http.server` + DuckDB) 한 파일과 `console.html` 한 파일입니다.
화면을 고치거나 다른 화면을 붙일 때 필요한 **계약**을 적습니다. 정의의 원천은 코드이고, 행의 열 이름 목록은 `/api/static` 의
`pair_row`·`ship_row` 로도 받을 수 있습니다.

### 입력과 기동

| 항목 | 값 |
|---|---|
| 판정 표 | `reports/stream/stream_<세션>_3s_full.parquet` 와 `ships_<세션>_3s_full.parquet` 가 **둘 다** 있는 세션만 자동 발견 (`--sessions` 로 제한 가능) |
| 라벨 (선택) | `data/labels_actual/<세션>/*.parquet` 이 있으면 `labeled = true` — 라벨 열(y·τ′·사건·마스크)이 조인되고 사례·성적이 만들어짐. 없으면 빈 조인, 운용 화면 전용 |
| 정적 | `data/static/busan_vts_zones.json`(4섹터) · `khoa_busan.json`(공식 층, `vts.geo.load_khoa`) · `busan_kcg_areas.json`(정박지·도선구역, 없어도 됨) · `ship_specs.parquet`(제원·관제대상 판정) · `models/tcn_B_actual/thresholds_op.json`(임계) · `data/labels_actual/spec.json`(라벨 상수, 없으면 코드 기본값) |
| 옵션 | `--host 127.0.0.1 --port 8766 --threads 8` · `--prepare`(캐시만 만들고 종료) · `--no-prepare` · `--sessions session_4 session_7` · `-v`(요청 로그·조각 조립 시간). DuckDB `memory_limit` 은 코드 상수 24GB |
| 상수 | 틱 3초 · 라벨 격자 10초 · 조각 1,200초(400틱) · 밀도 구간 300초 · 경보 구간을 끊는 공백 60초 · 오경보 구간 최소 길이 W 60초 / A 30초 · 늦은 예고 5분 · 시나리오 구간 공백 600초 / 앞 여유 30초 / 첫 경보 앞 120초 |

기동하면 세션 메타를 만들고, 백그라운드 스레드가 세션마다 밀도·사례 캐시를 준비합니다(`state`: `pending → building → ready`,
실패 시 `error: …`). 캐시가 준비되기 전의 `/api/density`·`/api/cases` 는 HTTP 202 와 `{"state": …}` 를 돌려줍니다.
조각(`/api/chunk`)과 쌍 시계열(`/api/pair`)은 캐시 없이 매 요청마다 DuckDB 로 계산합니다.

### API

모두 GET, JSON(2KB 를 넘고 브라우저가 받으면 gzip). 시각은 전부 epoch 초이며 원본 KST 를 UTC 로 간주해 만든 값입니다(§8.1 시각 주의).

| 경로 | 응답 |
|---|---|
| `/` | `console.html` |
| `/api/sessions` | `{tick, chunk, sessions: [{name, t0, t1, hours, n_ships, n_rows, n_judged, n_alarm_ticks, n_pairs, state, labeled}]}` — 세션별 `meta.json` 내용 + 상태 |
| `/api/static` | `zones`(섹터 다각형) · `khoa` · `kcg` · `th`(임계 [W, A, E]) · `mask_reasons` / `mask_labels` · `label{close_d, close_x, warn_max}` · `cats`(사례 범주 10개: key·group·label·desc) · `stale_sec 60` · `ecm`(6종 이름) · `model` · **`pair_row` · `ship_row`**(아래 행 형식의 열 이름) · `defs`(지표 정의 문구) |
| `/api/chunk?s=&t0=` | `t0` 를 1,200초 격자로 내린 20분 조각 `{session, t0, t1, tick, codes, ships: [{code, loa, type, target}], sids, frames: [{t, ships: [[…]], pairs: [[…]]}]}` — 틱 400개. `codes`·`sids` 는 그 조각 안에서만 유효한 색인표 |
| `/api/pair?s=&a=&b=` | 쌍 하나의 세션 전체 시계열 `{a, b, rows: [[…]], ships: [info, info]}` — 쌍 시계열 패널이 씀 |
| `/api/density?s=` | `cache/<세션>/density.json` 그대로 |
| `/api/cases?s=` | `cache/<세션>/cases.json.gz` 그대로 (압축된 채 전송) |
| `/api/scenarios?s=` | `scenarios/<세션>.json` 그대로 — 없으면 판정 표에서 만들어 저장한 뒤 응답 |

**선박 행** (`ship_row`, 7열): `[idx, lat, lon, cog, sog, age, smax180]`. `idx` 는 조각 `codes` 색인, `age` 는 마지막 수신 후 초(위치는
그만큼 외삽된 값), `smax180` 은 최근 180초 최대 sog(선박 기호 모양용). `cog`·`sog`·`smax180` 은 없으면 `null`.

**쌍 행** (`pair_row`, 19열):

| # | 이름 | 뜻 |
|---|---|---|
| 0–1 | `a`, `b` | 조각 `codes` 색인 (판정 표의 `ship_a < ship_b` 순) |
| 2 | `g` | 화면 처리 전 등급 = max(g0, g1). −1 = 판정 없음 |
| 3–4 | `g0`, `g1` | 자선 = a / 자선 = b 관점 등급 |
| 5 | `r` | max(r0, r1), 소수 3자리. 판정 없으면 `null` |
| 6 | `y` | 같은 10초 격자의 라벨 등급 (0~3, −1 마스크). 라벨 행이 없거나 세션에 라벨이 없으면 **−9** |
| 7 | `tau` | 라벨 τ′(분), 없으면 `null` |
| 8–10 | `dcpa`, `tcpa`, `rng` | 판정 표의 등속 투영·거리 (nm · 분 · nm, 반올림) |
| 11 | `land` | 1 = 공식 해안선 교차 플래그 (억제는 화면이 함) |
| 12 | `scope` | 1 = 관제대상 포함 쌍 (0 이면 화면이 다루지 않음) |
| 13 | `fill` | 이력 채움 비율. 제원 없는 쌍은 `null` |
| 14 | `pair` | 조각 `sids` 색인 (`"a|b"` 문자열) |
| 15 | `reason` | `mask_reasons` 색인 (0 = 없음) |
| 16 | `since` | 이 쌍이 속한 연속 경보 구간의 시작 epoch (경보 지속 표시). 화면 틱 격자에 맞춰 내림, 없으면 `null` |
| 17–18 | `ecm_ab`, `ecm_ba` | 관점별 조우유형 색인(`ecm` 목록 0~5). 판정 표에 없어 **서버가 그 틱의 외삽 위치·침로로 `pairing.ecm_lookup` 을 재계산** |

라벨 조인은 판정 틱 `ep` 를 10초로 내린 값(`(ep // 10) * 10`)과 라벨 프레임 시각을 맞춥니다. 라벨 없는 세션은 조인 원본이 빈 SELECT 로
바뀌어 `y = −9`, `tau = null`, `reason = 0` 이 됩니다.

**쌍 시계열 행** (`/api/pair`, 17열): `[ep, g, g0, g1, r0, r1, dcpa, tcpa, rng, land, scope, fill, y, tau, event_id, t_star, reason]` —
`y` 없음 −9, `event_id` 없음 −1, `t_star` 없음 `null`.

### 캐시 — `reports/stream_console/cache/<세션>/`

| 파일 | 내용 | 만드는 시점 |
|---|---|---|
| `meta.json` | `name, t0, t1, hours, n_ships, n_rows, n_judged, n_alarm_ticks, n_pairs` | 기동 시 (없으면) |
| `alert_runs.parquet` | 연속 경보 구간 `ship_a, ship_b, t_start, t_end` — `scope = 1 · land = 0 · max(g0, g1) ≥ 1` 인 틱을 쌍별로 60초 공백까지 묶은 것. 조각의 `since` 와 사례 집계의 원천 | 첫 조각 요청 또는 캐시 준비 |
| `density.json` | `{bin: 300, t0, cols: [stream_W, stream_A, stream_E, label_W, label_A, label_E], rows: [[6열]…], rows_in: [[6열]…]}` — 5분 구간별 스트리밍 경보 틱 수와 라벨 경보 프레임 수. `rows_in` 은 한 척이라도 섹터 안인 것만. 라벨 없으면 라벨 열은 0 | 캐시 준비 |
| `cases.json.gz` | `{labeled, cats: [{key, group, label, desc, n, n_in}], sids, items: [[cat, pair, t0, t1, level, value, tstar, in_zone]…], item_row, summary, summary_in}` | 캐시 준비 |

`items` 의 `cat` 은 `cats` 색인, `pair` 는 `sids` 색인, `level` 은 최고 등급, `value` 는 범주에 따라 예고 분(사건류) · 구간 길이 초(오경보류) ·
마스크 사유(마스크 구간), `in_zone` 은 항목 창 안 어느 틱에서든 한 척이 섹터 안이면 1. 범주 10개의 뜻은 [3 §3.7](3-metrics.md)과
`/api/static` 의 `cats`. `summary` / `summary_in`(전체 / 관제범위 안)의 키: `hours, events, events_judged, events_unjudged,
unjudged_by{no_spec, short_hist, out_of_range}, prealert_rate, lead_med, lead_ge5, lead_ge10, leadA_med, alarmA_rate, label_alert_frames,
label_alert_judged, label_alert_unjudged, miss_rate, seen_rate, fa_alarm_h, fa_warn_h, events_miss, events_late, events_noA, land_sup,
masked_alert, nolabel_alert` (+ 옛 화면 호환용 `fa_alarm_h_in`, `fa_warn_h_in`). `alarmA_rate` 는 판정된 사건 중 예고 창에 Alarm 이상이
뜬 비율이며 배치 `evaluate.py` 의 시간당 건수와 다른 뜻입니다. 라벨 없는 세션은 `labeled: false, items: [], summary: null`.

**언제 지우나** — 범주·집계 로직을 바꾸면 `density.json`·`cases.json.gz` 를 지우고 재기동(4세션 약 10초). 라벨을 다시 만들면 그 세션
폴더 전체와 `scenarios/<세션>.json` 을 지웁니다(`vts.pipeline` 이 자동으로 함). `meta.json`·`alert_runs.parquet` 는 판정 표가 바뀔 때만.

### 시나리오 — `reports/stream_console/scenarios/<세션>.json`

```json
{"session": "session_4", "generated": "auto: …", "gap_sec": 600, "pre_sec": 30, "pre_alert_sec": 120,
 "n_runs_all": 9538, "n_runs_inzone": 7235,
 "items": [{"id": 1, "pair": "ship_01|ship_02", "a": "ship_01", "b": "ship_02",
            "t0": 1700000030, "t1": 1700000042, "n": 5, "t_view": 1700000000,
            "alert_sec": 3, "alarm_sec": 3, "gmax": 3, "gmax_raw": 3, "rmin_nm": 0.25,
            "t_alert": 1700000042, "t_alarm": 1700000042, "zone": "zone4_shinhang",
            "ecm_ab": "OT", "ecm_ba": "OT", "note": ""}]}
```

| 필드 | 뜻 |
|---|---|
| `t0`, `t1`, `n` | 판정 구간(`scope = 1`, `g0 ≥ 0` 인 틱이 600초 넘게 끊기지 않은 것)의 첫·끝 판정 틱과 틱 수 |
| `t_view` | 화면 시작 = max(세션 시작, `t0` − 30초, `t_alert` − 120초) |
| `gmax` / `gmax_raw` | 육지 억제 뒤 / 억제 전 최고 등급. 목록에는 `gmax ≥ 1` 인 구간만 |
| `alert_sec`, `alarm_sec` | `land = 0` 인 W 이상 / A 이상 틱 수 × 3초 |
| `t_alert`, `t_alarm` | 첫 화면 경보 / 첫 Alarm 틱. 없으면 `null` |
| `rmin_nm` | 구간 안 최소 거리 |
| `zone` | 섹터 key — `t0` 시각(60초 안 최신 위치)에 먼저 섹터 안인 배의 섹터. 없으면 첫 경보 시각 또는 구간 중간, 그래도 없으면 구간 안 30초 표본 중 처음 든 섹터 |
| `ecm_ab`, `ecm_ba` | 첫 화면 경보 시각(없으면 `t0`) 기준 관점별 조우유형 이름 |
| `note` | 빈 문자열. 손으로 메모를 적어도 됨 |

생성 순서는 판정 구간 → 관제범위 창 필터(`n_runs_all` → `n_runs_inzone`) → `gmax ≥ 1` 입니다. 파일이 있으면 그대로 읽으므로 손으로
고쳐도 되고, 생성 로직을 바꿨으면 파일을 지우고 재기동합니다.

### 관제범위 판정 세 가지

콘솔의 "범위 안"은 서버의 세 함수가 정하며 화면 JS 의 다각형 판정과 같은 규칙(레이 캐스팅, `vts.geo.pip`)입니다.

- `zone_at` — 행(쌍, 시각)마다 그 시각(또는 `tol` 초 안 최신) 두 척 위치 중 하나라도 섹터 안. 밀도 `rows_in` 에 씀
- `zone_window` — 항목(쌍, t0~t1)마다 창 안 30초 표본 어느 틱에서든 한 척이 섹터 안. 사례 `in_zone` 과 시나리오 필터에 씀
- `zone_keys_at` — 섹터 **이름**이 필요할 때(시나리오 `zone`)

### 재기동 주의

`pgrep -f` / `pkill -f "stream_console/server.py"` 는 그 문자열이 든 자기 셸 명령까지 잡아 셸이 죽습니다(exit 144). 패턴을
`"[s]tream_console/server"` 처럼 대괄호로 끊으십시오.
