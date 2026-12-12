#!/usr/bin/env bash
# E7 dose-response (ADR-035) with the Transformer on a Vast.ai GPU: T2 on the +permute dose series,
# T3 on the junk-anchored ones (anchors included), three seeds; levels L0 and L3 as two parallel
# chains. Jobs log to /root/logs/jobs.log via vastai_job.sh.
#   setup:  scripts/vastai_e7_neural.sh setup   (after the E1 setup: venv and Go exist)
#   run:    scripts/vastai_e7_neural.sh run
set -euo pipefail
cd /root/ml-vm-deobfuscation
ALL=$(cat scripts/e7_configs.txt)
T2C=$(echo "$ALL" | tr ',' '\n' | grep 'permute' | paste -sd, -)
T3C=$(echo "$ALL" | tr ',' '\n' | grep -v 'permute' | grep -v '^plain$' | paste -sd, -)
case "${1:-run}" in
setup)
  export PATH="/usr/local/go/bin:$PATH"
  source ml/.venv/bin/activate
  (cd minivm && go run ./tools/datagen -output ../dataset_dose -clean -max-steps 1000000 -configs "$ALL")
  for L in L0 L3; do
    OMP_NUM_THREADS=1 PYTHONPATH=. python -W ignore -m ml.data.warm_cache --dataset dataset_dose \
      --workers 24 --visibility "$L"
  done
  echo "E7 SETUP COMPLETE"
  ;;
run)
  for L in L0 L3; do
    nohup scripts/vastai_e7_neural.sh chain "$L" > "/root/logs/e7_chain_$L.log" 2>&1 < /dev/null &
  done
  echo "e7 started"
  ;;
chain)
  L=$2
  ./vastai_job.sh "e7_t2n_$L" 6 ml.tasks.t2_opcode.train_neural --dataset dataset_dose --device cuda \
    --results-dir "ml/results/dose/$L/t2_neural" --archs transformer --seeds 1,2,3 --configs "$T2C" --visibility "$L"
  ./vastai_job.sh "e7_t3n_$L" 6 ml.tasks.t3_dummy.train_neural --dataset dataset_dose --device cuda \
    --results-dir "ml/results/dose/$L/t3_neural" --archs transformer --seeds 1,2,3 --configs "$T3C" --visibility "$L"
  ;;
esac
