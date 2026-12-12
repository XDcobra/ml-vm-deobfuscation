#!/usr/bin/env bash
# Neural capability ladder (ADR-032) on a Vast.ai GPU: the Transformer of T2 and T3 under levels
# L0..L3 on the anchor configs, three seeds. Two GPU chains run in parallel; each job appends
# START/EXIT lines to /root/logs/jobs.log via vastai_job.sh.
#   setup:  scripts/vastai_capability_neural.sh setup
#   run:    scripts/vastai_capability_neural.sh run
set -euo pipefail
cd /root/ml-vm-deobfuscation
case "${1:-run}" in
setup)
  mkdir -p /root/logs
  command -v /usr/bin/time >/dev/null || (apt-get update -qq && apt-get install -y -qq time wget >/dev/null)
  if ! command -v go &>/dev/null; then
    wget -q "https://go.dev/dl/go1.23.4.linux-amd64.tar.gz" -O /tmp/go.tar.gz
    rm -rf /usr/local/go && tar -C /usr/local -xzf /tmp/go.tar.gz && rm /tmp/go.tar.gz
  fi
  export PATH="/usr/local/go/bin:$PATH"
  pip install --quiet uv
  uv venv --python 3.12 ml/.venv
  source ml/.venv/bin/activate
  uv pip install --quiet -r ml/requirements.txt
  python3 -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
  (cd minivm && go run ./tools/datagen -output ../dataset_ladder -clean -max-steps 1000000 \
      -configs permute,junk,full,full_extended)
  for L in L0 L1 L2 L3; do
    OMP_NUM_THREADS=1 PYTHONPATH=. python -W ignore -m ml.data.warm_cache --dataset dataset_ladder \
      --workers 24 --visibility "$L"
  done
  echo "SETUP COMPLETE"
  ;;
run)
  for chain in "L0 L2" "L1 L3"; do
    nohup scripts/vastai_capability_neural.sh chain $chain > "/root/logs/chain_${chain// /_}.log" 2>&1 < /dev/null &
  done
  echo "started"
  ;;
chain)
  shift
  for L in "$@"; do
    ./vastai_job.sh "t2n_$L" 6 ml.tasks.t2_opcode.train_neural --dataset dataset_ladder --device cuda \
      --results-dir "ml/results/capability/$L/t2_neural" --archs transformer --seeds 1,2,3 \
      --configs permute,full,full_extended --visibility "$L"
    ./vastai_job.sh "t3n_$L" 6 ml.tasks.t3_dummy.train_neural --dataset dataset_ladder --device cuda \
      --results-dir "ml/results/capability/$L/t3_neural" --archs transformer --seeds 1,2,3 \
      --configs junk,full,full_extended --visibility "$L"
  done
  ;;
esac
