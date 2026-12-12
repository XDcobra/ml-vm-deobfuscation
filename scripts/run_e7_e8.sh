#!/usr/bin/env bash
# Tier-2 experiments E7 (dose-response, random forest) and E8 (weaker attackers), local CPU (ADR-035).
# Dataset E7: minivm datagen --configs "$(cat scripts/e7_configs.txt)" --output dataset_dose
# E7 dose 0 of the T2 series is `permute` of dataset_ladder (same builds). At most 3 processes/threads.
set -euo pipefail
export OMP_NUM_THREADS=1 PYTHONPATH=.
PY=ml/.venv/bin/python
mkdir -p logs/e7 logs/e8
for step in ${*:-e7 e8}; do
  case $step in
    e7) for L in L0 L3; do
          $PY -W ignore -m ml.data.warm_cache --dataset dataset_dose --workers "${WORKERS:-3}" --visibility "$L" > "logs/e7/warm_$L.log" 2>&1
          $PY -W ignore -m ml.analysis.dose --dataset dataset_dose --visibility "$L" > "logs/e7/rf_$L.log" 2>&1
        done
        # Transformer arm: consolidates the cloud runs (scripts/vastai_e7_neural.sh) of ml/results/dose/
        $PY -W ignore -m ml.analysis.dose_neural > logs/e7/neural.log 2>&1 ;;
    e8) for L in L0 L3; do
          $PY -W ignore -m ml.analysis.weak_attacker --dataset dataset_ladder --visibility "$L" > "logs/e8/$L.log" 2>&1
        done ;;
  esac
  echo "STEP $step DONE $(date +%T)"
done
echo "E7-E8 EXIT 0"
