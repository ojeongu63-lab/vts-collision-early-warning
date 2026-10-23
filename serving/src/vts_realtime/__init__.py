"""vts-realtime — 해독기·판정기(엔진)와 Kafka 연결.

raw             원문 줄 해석: [수신 시각] [수신기] NMEA → (epoch ms, 수신기, 문장). 재생기·확인기·파일 해독이 같이 씀
ais             해독기: NMEA 문장 하나 → 위치 메시지 (거르기 + 학습 해상도로 정규화). 파일·Kafka 가 같이 씀
driver          틱 구동기: 메시지 시각으로 판정기의 틱을 돌림 (벽시계를 보지 않음)
engine          판정기: 위치 메시지를 하나씩 받고(push) 3초마다 판정(tick). 파일·Kafka 를 모름 — vts-test 도 같이 씀
run_file        파일 실행기: 세션 parquet 또는 원문 → 판정기 → 판정 표 (vts.stream 과 같은 형식)
compare_tables  판정 표 두 개를 행 단위로 대조
check_decode    해독기 결과를 vts-test 의 세션 parquet(옛 방식)과 대조
"""
