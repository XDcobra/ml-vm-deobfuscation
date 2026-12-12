#!/usr/bin/env bash
# Rerun after the full_extended label fix (ADR-042) plus E9 (docs/11, revision 4), unattended on one
# GPU instance. Every job appends START/EXIT lines to /root/logs/jobs.log via vastai_job.sh; the
# driver writes "ALL DONE" at the end and then stops the instance (if the container has an API key),
# so an idle instance does not run up cost while nobody can download the results.
#   scripts/vastai_labelfix_rerun.sh all      # setup + all streams + stop (run under nohup)
set -uo pipefail
cd /root/ml-vm-deobfuscation
LOG=/root/logs; mkdir -p "$LOG"
J=./vastai_job.sh
D="--dataset dataset_v2"
GNNC=flatten,flatten+permute,junk+flatten,junk+flatten+encode,junk+opaque+flatten,junk+opaque+flatten+encode,full,flatten@chain,full@chain,full_extended
FE=full_extended
note() { echo "$1 $(date +%H:%M:%S)" >> "$LOG/jobs.log"; }

setup() {
  command -v /usr/bin/time >/dev/null || (apt-get update -qq && apt-get install -y -qq time wget >/dev/null)
  if ! command -v go &>/dev/null; then
    wget -q "https://go.dev/dl/go1.23.4.linux-amd64.tar.gz" -O /tmp/go.tar.gz
    rm -rf /usr/local/go && tar -C /usr/local -xzf /tmp/go.tar.gz && rm /tmp/go.tar.gz
  fi
  export PATH="/usr/local/go/bin:$PATH"
  if [ ! -x ml/.venv/bin/python ]; then
    pip install --quiet uv && uv venv --python 3.12 ml/.venv \
      && (source ml/.venv/bin/activate && uv pip install --quiet -r ml/requirements.txt)
  fi
  pip install --quiet vastai 2>/dev/null || true
  (cd minivm && go test ./tools/datagen/ -run TestSubstEncodeProvenance) || { note "SETUP FAIL label test"; return 1; }
  (cd minivm && go run ./tools/datagen -output ../dataset_v2 -clean -max-steps 1000000) || { note "SETUP FAIL datagen v2"; return 1; }
  (cd minivm && go run ./tools/datagen -output ../dataset_ladder -clean -max-steps 1000000 \
      -configs permute,junk,full,full_extended) || { note "SETUP FAIL datagen ladder"; return 1; }
  ml/.venv/bin/python -c "import json; [print(d, json.load(open(d+'/manifest.json'))['content_sha256']) for d in ('dataset_v2','dataset_ladder')]" >> "$LOG/jobs.log"
  ml/.venv/bin/python -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_name(0))" >> "$LOG/jobs.log"
  note "SETUP COMPLETE"
}

gpu_stream() {
  $J gnn 6 ml.tasks.gnn_cfg.train $D --results-dir ml/results/gnn --device cuda --seeds 1,2,3 --configs $GNNC
  $J deflatten 4 ml.analysis.deflatten $D --results-dir ml/results --models graphsage_trace,gat_trace,gcn_trace
  $J t3_neural_fe 6 ml.tasks.t3_dummy.train_neural $D --results-dir ml/results/t3_neural --device cuda --seeds 1,2,3 --configs $FE
  for L in L0 L1 L2 L3; do
    $J "cap_t3n_$L" 6 ml.tasks.t3_dummy.train_neural --dataset dataset_ladder --device cuda \
      --results-dir "ml/results/capability/$L/t3_neural" --archs transformer --seeds 1,2,3 --configs $FE --visibility "$L"
  done
}

cpu_stream() {
  $J t3_classical_fe 4 ml.tasks.t3_dummy.train_classical $D --results-dir ml/results/t3_classical --configs $FE
  $J transfer_t3 4 ml.analysis.transfer $D --results-dir ml/results --task t3 --train-configs junk,full,full_extended
  for L in L0 L1 L2 L3 L3-raw L3-stackvals L3-locals; do
    $J "cap_t3_$L" 4 ml.tasks.t3_dummy.train_classical --dataset dataset_ladder \
      --results-dir "ml/results/capability/$L/t3_classical" --configs $FE --visibility "$L"
  done
  for L in L0 L2 L3; do
    $J "e3_$L" 4 ml.analysis.attack_chain --dataset dataset_ladder --visibility "$L"
  done
  $J e2 4 ml.analysis.cross_build --dataset dataset_ladder --workers 4
}

e9_stream() {
  note "JOB e9 START"
  s=$(date +%s)
  PY=ml/.venv/bin/python scripts/run_e9.sh dataset_v2 16 ml/results > "$LOG/e9.log" 2>&1
  note "JOB e9 EXIT $? $(( $(date +%s) - s ))s"
}

case "${1:-all}" in
all)
  note "DRIVER START"
  setup || { note "ALL DONE (setup failed)"; exit 1; }
  gpu_stream & g=$!
  cpu_stream & c=$!
  e9_stream & e=$!
  wait $g $c $e
  note "ALL DONE"
  sleep 600   # leave a window to inspect before stopping
  # an ssh session does not inherit the container's variables; read them from PID 1
  for v in CONTAINER_API_KEY CONTAINER_ID; do
    [ -n "${!v:-}" ] || export "$v=$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"
  done
  if [ -n "${CONTAINER_API_KEY:-}" ] && [ -n "${CONTAINER_ID:-}" ] && command -v vastai >/dev/null; then
    note "STOPPING INSTANCE"
    vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" >> "$LOG/jobs.log" 2>&1
  else
    note "NO SELF-STOP (no container API key)"
  fi
  ;;
esac
