#!/usr/bin/env bash
# E1 template hold-out (ADR-035): random forest at L0 and L3 on dataset_tmpl, then the consolidation
# of the cloud Transformer runs (scripts/vastai_e1_neural.sh -> ml/results/template_holdout/).
# Dataset: minivm datagen --configs "$(cat scripts/e1_configs.txt)" --output dataset_tmpl
set -euo pipefail
DS=${1:-dataset_tmpl}
export OMP_NUM_THREADS=1 PYTHONPATH=.
PY=ml/.venv/bin/python
mkdir -p logs/e1
for L in ${LEVELS:-L0 L3}; do
  $PY -W ignore -m ml.data.warm_cache --dataset "$DS" --workers "${WORKERS:-8}" --visibility "$L" \
      > "logs/e1/warm_$L.log" 2>&1
  $PY -W ignore -m ml.analysis.template_holdout --dataset "$DS" --visibility "$L" --jobs "${JOBS:--1}" \
      > "logs/e1/rf_$L.log" 2>&1
  echo "E1 $L DONE $(date +%T)"
done
$PY -W ignore -m ml.analysis.template_holdout_neural > logs/e1/neural.log 2>&1
echo "E1 EXIT 0"
