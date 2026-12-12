#!/usr/bin/env bash
# Tier-1 experiments E2-E5 (ADR-035), local CPU. Datasets: dataset_ladder, dataset_t2pass, dataset_tmpl
# (see docs/11_defender_oriented_experiments.md). Each step can be run alone: scripts/run_e2_e5.sh e3
set -euo pipefail
export OMP_NUM_THREADS=1 PYTHONPATH=.
PY=ml/.venv/bin/python
mkdir -p logs/e2 logs/e3 logs/e4 logs/e5
for step in ${*:-e2 e3 e4 e5}; do
  case $step in
    e2) $PY -W ignore -m ml.analysis.cross_build --dataset dataset_ladder --workers "${WORKERS:-8}" > logs/e2/run.log 2>&1 ;;
    e3) for L in L0 L2 L3; do
          $PY -W ignore -m ml.analysis.attack_chain --dataset dataset_ladder --visibility "$L" > "logs/e3/$L.log" 2>&1
        done ;;
    e4) $PY -W ignore -m ml.analysis.heuristics > logs/e4/run.log 2>&1 ;;
    e5) $PY -W ignore -m ml.analysis.interactions > logs/e5/run.log 2>&1 ;;
  esac
  echo "STEP $step DONE $(date +%T)"
done
echo "E2-E5 EXIT 0"
