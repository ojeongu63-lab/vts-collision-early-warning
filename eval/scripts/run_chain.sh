#!/bin/bash
# 새 세션 전처리 체인 — vts.pipeline 과 같은 순서·기본값, 라벨만 별도 출력 폴더로 (따로 실행)
# vts 모듈의 기본 데이터 폴더는 ../vts/data 이므로 --data-dir data 를 꼭 붙임 (데이터·결과는 이 저장소)
set -e
cd "$(dirname "$0")/.."  # 저장소 루트 (vts-test)
PY=.venv/bin/python
for st in preprocess normalize dedup pairing sessionize; do
  echo "───── $st $(date +%T)"
  extra=""
  [[ $st == preprocess || $st == normalize ]] && extra="--threads 24"
  $PY -m vts.$st session_16 session_17 --data-dir data --memory 64GB $extra
done
echo "───── done $(date +%T)"
