#!/bin/bash
# 조각별 vts.dataset 병렬 실행 (5개 동시·16GB, 큰 조각 먼저, 이미 만든 조각은 건너뜀) → CH/dataset/<조각>
cd "$(dirname "$0")/.."  # 저장소 루트 (vts-test)
CH=data/_ais2026_chunks
W=data/_ais2026_work  # 로그·중간 산출물 (git 제외)
mkdir -p $W/dslogs
for d in $CH/labels/session_*; do n=$(basename $d); [ -f $CH/dataset/$n/meta.parquet ] && continue; echo "$(stat -c %s $d/${n}_labels.parquet) $n"; done | sort -rn | awk '{print $2}' |
  xargs -P 5 -I{} sh -c ".venv/bin/python -m vts.dataset {} --data-dir data --labels-dir $CH/labels --grid-dir $CH/grid --pairs-dir $CH/pairs --out-dir $CH/dataset --specs data/static/ship_specs_aisonly.parquet --memory 16GB > $W/dslogs/{}.log 2>&1; echo \"\$(date +%T) {} 종료 \$?\""
echo "모두 끝 $(date +%T)"
