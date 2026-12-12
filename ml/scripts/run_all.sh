#!/usr/bin/env bash
# Train every rung of every task, then build all figures and tables.
#   ml/scripts/run_all.sh [--smoke] [--device cuda] [--dataset DIR] [--results-dir DIR] [--seeds 1,2,3]
# Extra arguments are passed to every training script. Classical and neural rungs run as
# separate processes on purpose (see ml/__init__.py on the OpenMP runtimes).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PYTHON:-ml/.venv/bin/python}"
RESULTS="results"; DATASET="dataset"; args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[$i]}" in
    --results-dir) RESULTS="${args[$((i + 1))]}" ;;
    --dataset) DATASET="${args[$((i + 1))]}" ;;
  esac
done
for mod in t2_opcode.train_classical t3_dummy.train_classical t1_trace2ir.train_classical \
           t2_opcode.train_neural t3_dummy.train_neural t1_trace2ir.train_neural gnn_cfg.train; do
  echo "=== ml.tasks.$mod ==="
  "$PY" -m "ml.tasks.$mod" "$@"
done
"$PY" -m ml.eval.run_eval --results-dir "$RESULTS" --dataset "$DATASET" \
  --output-dir "${FIGURES_DIR:-report/figures}"
