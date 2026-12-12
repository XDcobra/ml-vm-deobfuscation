#!/usr/bin/env bash
# Capability ladder (ADR-032): T2/T3 classical models under every visibility level on the
# anchor configs. Results: ml/results/capability/<level>/<task-group>/...
# Usage: scripts/run_capability.sh <dataset_dir> [levels...]
set -euo pipefail
DS=${1:-dataset_ladder}; shift || true
LEVELS=${*:-"L0 L1 L2 L3 L3-raw L3-stackvals L3-locals"}
export OMP_NUM_THREADS=1 PYTHONPATH=.
PY=ml/.venv/bin/python
mkdir -p logs/capability
run() {  # level
  local L=$1 R=ml/results/capability/$1
  $PY -W ignore -m ml.data.warm_cache --dataset "$DS" --workers "${WORKERS:-5}" --visibility "$L" \
      > "logs/capability/warm_$L.log" 2>&1
  $PY -W ignore -m ml.tasks.t2_opcode.train_classical --dataset "$DS" --results-dir "$R/t2_classical" \
      --configs permute,full,full_extended --visibility "$L" > "logs/capability/t2_$L.log" 2>&1
  $PY -W ignore -m ml.tasks.t3_dummy.train_classical --dataset "$DS" --results-dir "$R/t3_classical" \
      --configs junk,full,full_extended --visibility "$L" > "logs/capability/t3_$L.log" 2>&1
  echo "LEVEL $L DONE $(date +%T)"
}
for L in $LEVELS; do run "$L"; done
echo "LADDER EXIT 0"
