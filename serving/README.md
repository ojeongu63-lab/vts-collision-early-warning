# vts-realtime — AIS 원문 Kafka 실시간 수집·재생·검증

부산항 VTS 충돌위험 판정의 실시간판입니다. 라벨·TCN 모델·스트리밍 판정기·평가 콘솔은 옆 저장소 `vts`(vts-collision-early-warning)에 있고,
이 저장소는 데이터가 실시간으로 흘러 들어오는 길(Kafka 브로커·생산자·소비자)을 맡습니다.

기관이 원래 주기로 한 "통합물표정보" Kafka 배포 대신 **AIS 원문(NMEA `!AIVDM`)** 을 받게 되어,
원문이 Kafka 로 실시간 들어오는 환경을 이 서버 안에 직접 만들었습니다.
실시간 수신기가 없으니 저장된 원문(`test_data/*.data`)을 원래 수신 간격대로 다시 흘려 넣고,
그 길로 데이터가 바뀌거나 빠지지 않는지 원본과 한 건씩 대조합니다.

```
test_data/*.data ──▶ [3. 재생 Producer] ──▶ [1. 브로커  ┃ 2. 토픽 ais.raw ] ──▶ [4. 확인 Consumer] ──▶ 통과/실패
 (저장된 원문)        (수신기 흉내)              (메시지 보관소)                     (원본과 대조)

다음 단계에서는 4번 자리에 해독기·판정기가 붙습니다:
                                                ais.raw ──▶ 해독 Consumer ──▶ ais.position ──▶ 판정기
```

| 파일 | 하는 일 |
|---|---|
| `docker-compose.yml` | Kafka 4.3.1 브로커 1대 (KRaft, 이 서버 안에서만 접속) |
| `replay_producer.py` | 원문을 원래 수신 간격(배속 가능)대로 `ais.raw` 에 넣음 |
| `verify_consumer.py` | `ais.raw` 를 읽어 원본 파일과 한 건씩 대조 (검사 8개) |

## 실행

모든 명령은 **저장소 루트에서** 실행합니다. 처음 한 번 `uv sync` 로 가상환경(`.venv`)을 만들고,
Python 은 그 가상환경을 켠 상태(`source .venv/bin/activate`)에서 씁니다. 클라이언트는 `confluent-kafka`(librdkafka 기반)입니다.
원문은 옆 저장소의 `../vts-test/test_data/*.data`(git 제외, 6.3GB, 과제 1 저장소)를 읽고, 다른 곳에 있으면 `--data-dir` 로 지정합니다.
`docker` 가 권한 오류를 내면 사용자를 `docker` 그룹에 넣은 뒤 다시 로그인합니다(이미 열린 셸은 `newgrp docker`).

```bash
K="docker exec vts-kafka /opt/kafka/bin"     # 컨테이너 안의 Kafka CLI
B="--bootstrap-server localhost:9092"

# 1) 브로커 띄우기 / 상태 / 끄기 (끄기는 메시지를 지우지 않음 — 볼륨 kafka-data 에 남음)
docker compose up -d
docker compose ps
docker compose down        # down -v 는 쌓인 메시지(볼륨 vts-realtime_kafka-data)까지 삭제

# 2) 토픽 만들기 + 보관 규칙 (자동 생성을 꺼 두었으므로 직접 만들어야 함)
$K/kafka-topics.sh $B --create --topic ais.raw --partitions 1 --replication-factor 1
$K/kafka-configs.sh $B --alter --entity-type topics --entity-name ais.raw \
    --add-config retention.ms=-1,retention.bytes=10737418240   # 이유는 아래 '함정'
$K/kafka-topics.sh $B --describe --topic ais.raw

# 3) 재생 — 01-08 09:00 부터 10분을 10배속(약 1분)으로. --speed 1 = 실제 속도, 0 = 기다리지 않음
python replay_producer.py --start "2026-01-08 09:00" --minutes 10 --speed 10

# 4) 확인 — 토픽 전체를 원본과 대조 (매번 처음부터, 커밋 안 함)
python verify_consumer.py
python verify_consumer.py --group verify-1             # 그룹으로 읽고 끝에 커밋 → 다시 돌리면 0건

# 손으로 보기
$K/kafka-get-offsets.sh $B --topic ais.raw --time -2         # 가장 이른 오프셋 (-1 이면 끝)
$K/kafka-console-consumer.sh $B --topic ais.raw --from-beginning --max-messages 3 \
    --formatter-property print.key=true --formatter-property print.offset=true \
    --formatter-property print.timestamp=true --formatter-property print.headers=true
$K/kafka-consumer-groups.sh $B --describe --group verify-1   # CURRENT-OFFSET · LOG-END-OFFSET · LAG
```

이 버전(4.x)의 콘솔 도구는 예전 `--property` 대신 `--reader-property`(넣기)·`--formatter-property`(꺼내기)를 씁니다.

## 네 단계 — 역할·원리·왜 필요한가

### 1. 브로커 (`docker-compose.yml`)

**역할** — 메시지를 받아 디스크에 저장하고, 달라는 쪽에 꺼내 주는 서버(우체국).

**원리**
- Kafka 는 **뒤에 덧붙이기만 하는 기록장(로그)** 입니다. 들어온 순서대로 0, 1, 2… 번호(**오프셋**)를 붙여 쌓고,
  누가 읽어 가도 지우지 않습니다. 지우는 건 보관 규칙(기간·용량)뿐입니다.
- **KRaft** — 예전에는 토픽 목록 같은 관리 정보를 ZooKeeper 라는 별도 프로그램이 맡았고, 4.x 부터는 Kafka 안에 내장됐습니다.
  그래서 컨테이너 하나가 `broker,controller` 두 역할을 함께 맡습니다.
- **`ADVERTISED_LISTENERS=localhost:9092`** — 클라이언트는 처음 접속한 뒤 브로커가 알려 주는 주소로 다시 접속합니다.
  이 값이 컨테이너 내부 주소면 바깥(호스트)의 Python 이 찾아가지 못하므로 `localhost` 를 알려 줍니다.
  처음 Kafka 를 띄울 때 가장 흔히 걸리는 함정입니다.
- **볼륨 `kafka-data`** — 컨테이너를 지웠다 다시 만들어도 쌓인 메시지가 남습니다.
- **`127.0.0.1` 에만 묶음** — 공용 서버라 바깥에서 접속하지 못하게 했습니다.

**왜** — 보내는 쪽(수신기)과 받는 쪽(판정기)이 서로를 몰라도 됩니다.
판정기가 느려지거나 꺼져도 수신 데이터는 브로커에 남아 있다가 다시 켜지면 이어서 처리되고,
같은 데이터를 판정기·저장기·검사기가 **각자 따로** 읽을 수 있습니다. 기관이 Kafka 로 주겠다고 한 것도 이 성질 때문이고,
여기서는 그 브로커 자리를 직접 만든 것입니다. Docker Compose 는 설정이 파일로 남아 한 줄로 같은 환경을 다시 만들 수 있고,
서버에 Java 를 깔 필요가 없습니다.

### 2. 토픽 `ais.raw` + CLI 로 넣기·꺼내기

**역할** — AIS 원문을 담을 칸을 만들고, 코드를 짜기 전에 손으로 넣고 꺼내 Kafka 자체의 동작을 확인합니다.

**원리**
- **토픽**은 이름 붙은 기록장이고 실제로는 **파티션** 단위로 저장됩니다. Kafka 는 **한 파티션 안에서만 순서를 보장**합니다.
  지금은 파티션 1개라 전체 순서가 그대로 지켜지고, 양도 10분에 14,182건(초당 약 24건)이라 1개로 충분합니다.
- 메시지 하나는 **key / value / timestamp / headers** 네 부분입니다. **같은 key 는 항상 같은 파티션**으로 갑니다.
  key 를 수신기 주소로 정한 이유 — 2조각으로 오는 5형(정적 정보)은 같은 수신기에서 순서대로 받아야 조립할 수 있고,
  MMSI 는 해독하기 전에는 모르므로 원문 단계에서는 key 로 쓸 수 없습니다.
- 자동 토픽 생성을 꺼 두어 오타로 엉뚱한 토픽이 생기지 않습니다.

**왜** — Kafka 만 따로 먼저 확인해 두면, 문제가 생겼을 때 **Kafka 쪽인지 내 코드 쪽인지** 바로 가릴 수 있습니다.
아래 보관 규칙 함정이 실제로 그런 경우였습니다(코드는 멀쩡, 원인은 Kafka 설정).

### 3. 재생용 Producer (`replay_producer.py`)

**역할** — 저장된 원문을 **"지금 받고 있는 것처럼"** 원래 수신 간격대로 토픽에 넣습니다. 실제 수신기(또는 기관의 Kafka 배포)를 흉내 냅니다.

**원리**
1. **한 줄 → 메시지** — `[수신 시각] [수신기 주소] !AIVDM...` 를

   | 부분 | 내용 |
   |---|---|
   | key | 수신기 주소 |
   | value | NMEA 문장 그대로 — **가공하지 않음**. 해독은 뒷단계 몫이고, 기관도 원문을 줄 것이므로 형태가 같아짐 |
   | timestamp | 원래 수신 시각 (시간대 표시 없는 KST → epoch ms) — 10배속으로 재생해도 뒷단계는 "언제 받았나"를 정확히 앎 |
   | header `src` | 원본 파일:줄 번호 — 검증할 때 원문과 대조용 |

2. **시간 맞추기** — 줄마다 "재생 시작 시각 + (원래 시각 차이 ÷ 배속)" 이라는 **목표 시각**을 계산해 그때까지 기다립니다.
   줄 사이 간격만큼 매번 `sleep` 하면 작은 오차가 쌓여 점점 밀리지만, 목표 시각을 처음 기준으로 잡으면 쌓이지 않습니다.
3. **비동기 전송** — `produce()` 는 보낼 칸에 넣고 바로 돌아오고 실제 전송은 뒤에서 일어납니다.
   `poll(0)` 이 "저장됨/실패" 답장을 처리하고, 마지막 `flush()` 가 남은 전송이 다 확인될 때까지 기다립니다.
4. **설정 세 개 (실무 기본값)**

   | 설정 | 의미 |
   |---|---|
   | `acks=all` | 브로커가 저장을 확인해야 "보냈다"로 침 |
   | `enable.idempotence` | 네트워크 문제로 다시 보내도 브로커가 번호를 보고 **한 번만** 저장 |
   | `linger.ms=5` | 5ms 동안 모아 한 번에 보냄 — 실시간성은 거의 그대로, 왕복 횟수는 줄임 |

**왜** — 실시간 수신기가 없기 때문입니다. 파일을 한 번에 다 넣으면 실시간이 아니라 일괄 처리가 되어,
판정기가 3초 틱으로 따라가는지·밀리는지(LAG)를 시험할 수 없습니다. 같은 구간을 몇 번이고 똑같이 재생할 수 있어
문제를 그대로 다시 만들어 볼 수 있고, 배속으로 하루치도 빨리 시험할 수 있습니다.

### 4. 확인용 Consumer (`verify_consumer.py`)

**역할** — 토픽을 읽어 원본 파일과 한 건씩 대조해, **보내고·저장되고·읽히는 동안 아무것도 바뀌거나 빠지지 않았음**을 증명합니다.

**원리**
1. **읽기 = `poll()` 로 꺼내기** — 브로커는 읽어 간 메시지를 지우지 않고, **"어디까지 읽었나"(오프셋)는 소비자 쪽이 관리**합니다.
2. **컨슈머 그룹과 커밋** — 그룹 이름별로 "여기까지 읽음"을 Kafka 에 기록합니다. 같은 그룹은 이어 읽고, 다른 그룹은 처음부터 따로 읽습니다
   (나중에 판정기 그룹과 저장기 그룹이 서로 간섭하지 않는 이유).
   - `auto.offset.reset=earliest` — 기록이 없는 새 그룹은 맨 앞부터.
   - `enable.auto.commit=False` — **다 처리한 뒤에만 직접 커밋**. 처리 중에 죽으면 커밋 전 위치부터 다시 읽습니다(빠뜨리지 않는 쪽).
3. **끝에서 멈추기** — 원래 소비자는 새 메시지를 끝없이 기다리는 프로그램입니다. 검사용이라 시작할 때 끝 오프셋을 물어 두고
   (`get_watermark_offsets`) 거기까지만 읽습니다. 15초 동안 아무것도 안 오면 그때도 멈춥니다.
4. **검사 8개** — 시각·키·값이 원본과 같은가 / 원본 줄이 있는가 / 순서 / 오프셋 연속 / 중복 / 빠진 줄.

**왜** — 파이프라인 첫 구간이 정확하다는 게 보장돼야, 나중에 판정이 이상할 때 원인을 해독·판정 쪽으로 좁힐 수 있습니다.
그룹·커밋·LAG 도 여기서 직접 확인했고, 판정기도 정확히 이 방식으로 이어 읽게 됩니다.

**한계** — 원문 줄 해석(`parse`)은 재생기와 같은 함수를 씁니다. 이 함수가 틀리면 양쪽이 같이 틀려 검사가 잡지 못합니다.
대신 결과의 수신 시각 범위와 줄 번호가 원본 파일과 맞는 것으로 간접 확인합니다.

## 시험 결과 (2026-10-22)

01-08 09:00~09:10 을 10배속으로 재생 → 14,182건, 60.3초, 실패 0.

| 시험 | 결과 |
|---|---|
| `verify_consumer.py` | 14,182건 (09:00:00.075 ~ 09:09:59.963, `202601080900.data` 1~14,182번째 줄), 검사 8개 모두 통과 |
| `--group verify-1` 첫 실행 | 처음부터 14,182건 읽고 커밋 |
| `--group verify-1` 두 번째 | 커밋 위치(28,364)부터 → 새 메시지 없어 0건 |
| `kafka-consumer-groups --describe` | CURRENT-OFFSET 28,364 = LOG-END-OFFSET 28,364, **LAG 0** (다 읽음). `no active members` 는 지금 붙어 있는 소비자가 없다는 뜻이고, 읽은 위치는 Kafka 에 남음 |

이 시험은 브로커가 vts 저장소의 `kafka/` 폴더에 있을 때 한 것이고, 오프셋이 0 이 아니라 14,182 부터인 건
첫 재생분(0~14,181)이 아래 함정으로 지워졌기 때문입니다. 같은 날 이 저장소로 옮긴 뒤 새 브로커(볼륨 `vts-realtime_kafka-data`)에
토픽을 다시 만들고 같은 10분을 기다림 없이(`--speed 0`, 1.0초) 재생해 다시 대조했습니다 — 오프셋 0~14,181, 검사 8개 모두 통과.

## 함정 — 과거 데이터를 넣으면 바로 지워짐

`retention.ms`(기본 7일)는 브로커에 **들어온 시각이 아니라 메시지에 적힌 timestamp** 로 계산합니다.
재생기는 timestamp 에 원래 수신 시각(1월)을 넣으므로, 브로커는 "이미 7일 지났다"며 넣자마자 지웁니다
(콘솔 소비자가 `Processed a total of 0 messages` 로 끝나는 증상). 그래서 이 토픽은 시간 기준 삭제를 끄고(`retention.ms=-1`)
용량 상한(`retention.bytes` 10GB)만 둡니다. 실제 실시간 수신이라면 timestamp 가 지금 시각이라 기본값 그대로 써도 됩니다.

## 참고 — 브로커를 막 띄운 직후의 경고

`docker compose up -d` 바로 뒤에 재생하면 `Failed to acquire idempotence PID ... Coordinator load in progress: retrying` 이 한 번 나올 수 있습니다.
멱등성 생산자는 브로커에게 생산자 번호(PID)를 받아 메시지마다 순번을 붙이는데, 브로커가 아직 내부 상태를 읽는 중이라
잠시 기다렸다 다시 받는다는 뜻입니다. 저장에는 영향이 없습니다(위 재시험도 실패 0).

## 지금 구성 vs 실무 구성

| | 지금 (학습·시험용) | 실무 운영 |
|---|---|---|
| 브로커 | 1대, 복제 1 | 3대 이상, 복제 3 (한 대가 죽어도 유지) |
| 토픽 | CLI 로 손으로 생성 | 생성 스크립트·설정 파일로 관리 (누가 만들어도 같게) |
| 데이터 원천 | 재생 Producer | 기관 Kafka 또는 실제 수신기 |
| Producer 설정 | `acks=all` + 멱등성 | 같음 |
| Consumer | 수동 커밋, 그룹 | 같음 + LAG 상시 모니터링 |
