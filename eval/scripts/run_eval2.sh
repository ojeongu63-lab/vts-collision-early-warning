#!/bin/bash
# 조각 평가 표본 합치기 → 운용 모델 추론 → 기간별 평가 + 피처 분포 비교 (공식 산출물은 읽기만)
set -e
cd "$(dirname "$0")/.."  # 저장소 루트 (vts-test)
PY=.venv/bin/python
D=scripts
VTS=../vts            # 모델·코드·공식 평가 표본 (읽기만)
W=data/_ais2026_work  # 로그·중간 산출물 (git 제외)
mkdir -p $W
CH=data/_ais2026_chunks/dataset
DS=data/dataset_ais2026
P=preds/tcn_B_actual_ais2026_op
echo "───── merge $(date +%T)"
for s in session_16 session_17; do $PY -I $D/merge_chunks.py $CH $DS $s --delete; done
echo "───── predict $(date +%T)"
$PY -I $D/predict_sessions.py $VTS $DS $P session_16 session_17
echo "───── evaluate $(date +%T)"
$PY -m vts.evaluate --data-dir data --pred $P --dataset $DS --sessions session_16 > $W/eval_part1.txt 2>&1
$PY -m vts.evaluate --data-dir data --pred $P --dataset $DS --sessions session_17 > $W/eval_part2.txt 2>&1
$PY -m vts.evaluate --data-dir data --pred $P --dataset $DS --sessions session_16 session_17 > $W/eval_all.txt 2>&1
echo "───── features $(date +%T)"
$PY -I $D/compare_features.py "공식평가=$VTS/data/dataset_actual:session_4,session_7,session_11,session_15" \
    "기간1=$DS:session_16" "기간2=$DS:session_17" > $W/features.txt 2>&1
echo "───── done $(date +%T)"
