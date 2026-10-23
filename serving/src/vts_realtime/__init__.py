"""vts-realtime — 판정기(엔진)와 Kafka 연결.

engine          판정기: 위치 메시지를 하나씩 받고(push) 3초마다 판정(tick). 파일·Kafka 를 모름 — vts-test 도 같이 씀
run_file        파일 실행기: 6열 세션 parquet → 판정기 → 판정 표 (vts.stream 과 같은 형식)
compare_tables  판정 표 두 개를 행 단위로 대조
"""
