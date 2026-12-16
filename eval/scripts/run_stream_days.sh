#!/bin/bash
# 콘솔 판정 표 — 세션마다 연속 며칠(DAYS)을 하루 6시간 창 4개로 나눠 vts.stream 병렬 실행 (창마다 15분 선행 → 이력 완전)
# → data/_ais2026_work/stream_win/<세션>/ , 다음에 merge_stream.py 로 세션마다 하나로 합침
# 모델·학습셋 spec 은 vts 기본값(../vts 의 models/tcn_B_actual · data/dataset_actual), 세션·제원·라벨은 이 저장소
# 사용: scripts/run_stream_days.sh [동시 실행 수, 기본 6]
#   동시 실행 한계는 GPU 메모리(12G): 프로세스마다 0.5~5G(붐비는 창은 한 틱에 쌍 수천 개를 한 번에 추론) — 10-26 8개에서 11.7G 로 붐비는 창이 CUDA 메모리 부족, 6개로 마침(6일 24창 약 40분).
#   CPU 는 창 하나에 코어 하나(쌍별 입력 만들기·해안선 검사)라 여유가 있음.
#   이미 끝난 창(로그에 '판정 표 저장')과 실행 중인 창은 건너뜀 → 다시 실행하면 남은 창만 돌림.
#   실행 중인 vts.stream 이 동시 실행 수보다 적을 때만 다음 창을 띄움(다른 데서 띄운 것도 셈).
cd "$(dirname "$0")/.."  # 저장소 루트 (vts-test)
W=data/_ais2026_work  # 로그·중간 산출물 (git 제외)
OUT=$W/stream_win
MAX=${1:-6}
DAYS="session_16:2026-01-08 session_16:2026-01-09 session_16:2026-01-10
      session_17:2026-02-10 session_17:2026-02-11 session_17:2026-02-12"   # 01-08·02-10 = vts-realtime 골든 테스트 날
run() {  # 세션 날짜 시작시
  local tag=_w${2//-/}_$3
  mkdir -p $OUT/$1
  .venv/bin/python -m vts.stream --session $1 --start "$2 $3:00" --hours 6 --tick 3 --ships --tag $tag --out-dir $OUT/$1 \
    --data-dir data --specs data/static/ship_specs_aisonly.parquet --labels-dir data/labels_ais2026 > $OUT/$1$tag.log 2>&1
  local rc=$?   # echo 안의 $(date) 가 $? 를 덮어쓰므로 먼저 받아 둠
  echo "$(date +%T) $1 $2 $3시 창 종료 $rc"
}
for d in $DAYS; do
  for h in 00 06 12 18; do
    s=${d%%:*}; day=${d##*:}; tag=_w${day//-/}_$h
    if grep -q "판정 표 저장" $OUT/$s$tag.log 2>/dev/null || pgrep -f -- "--tag $tag --out-dir $OUT/$s" > /dev/null; then
      echo "$(date +%T) $s $day ${h}시 창 건너뜀 (끝났거나 실행 중)"; continue
    fi
    while [ "$(pgrep -fc 'python -m vts.stream')" -ge "$MAX" ]; do sleep 5; done
    echo "$(date +%T) $s $day ${h}시 창 시작"
    run $s $day $h &
    sleep 5   # 프로세스가 목록에 잡힐 때까지
  done
done
wait
echo "모두 끝 $(date +%T)"
