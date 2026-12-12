#!/usr/bin/env bash
# E1 template hold-out (ADR-035) with the Transformer on a Vast.ai GPU: every training config of the
# hold-out design is trained (three seeds) and its model is also scored on the held-out test configs
# (--cross). Levels L0 and L3 run as two parallel GPU chains; jobs log to /root/logs/jobs.log.
#   setup:  scripts/vastai_e1_neural.sh setup
#   run:    scripts/vastai_e1_neural.sh run
set -euo pipefail
cd /root/ml-vm-deobfuscation
T2X="opaque+permute>opaque+permute@only0|opaque+permute@only1|opaque+permute@only2"
for k in 0 1 2; do T2X="$T2X;opaque+permute@no$k>opaque+permute@only$k"; done
T2X="$T2X;encode+permute>encode+permute@only0|encode+permute@only1"
T2X="$T2X;encode+permute@only1>encode+permute@only0;encode+permute@only0>encode+permute@only1"
T3X=""
for b in junk+opaque junk+bogus; do
  T3X="$T3X;$b>$b@only0|$b@only1|$b@only2"
  for k in 0 1 2; do T3X="$T3X;$b@no$k>$b@only$k"; done
done
T3X=${T3X#;}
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
  (cd minivm && go run ./tools/datagen -output ../dataset_tmpl -clean -max-steps 1000000 \
      -configs "$(cat ../scripts/e1_configs.txt)")
  for L in L0 L3; do
    OMP_NUM_THREADS=1 PYTHONPATH=. python -W ignore -m ml.data.warm_cache --dataset dataset_tmpl \
      --workers 24 --visibility "$L"
  done
  echo "SETUP COMPLETE"
  ;;
run)
  for L in L0 L3; do
    nohup scripts/vastai_e1_neural.sh chain "$L" > "/root/logs/chain_$L.log" 2>&1 < /dev/null &
  done
  echo "started"
  ;;
chain)
  L=$2
  ./vastai_job.sh "e1_t2n_$L" 6 ml.tasks.t2_opcode.train_neural --dataset dataset_tmpl --device cuda \
    --results-dir "ml/results/template_holdout/$L/t2_neural" --archs transformer --seeds 1,2,3 \
    --cross "$T2X" --visibility "$L"
  ./vastai_job.sh "e1_t3n_$L" 6 ml.tasks.t3_dummy.train_neural --dataset dataset_tmpl --device cuda \
    --results-dir "ml/results/template_holdout/$L/t3_neural" --archs transformer --seeds 1,2,3 \
    --cross "$T3X" --visibility "$L"
  ;;
esac
