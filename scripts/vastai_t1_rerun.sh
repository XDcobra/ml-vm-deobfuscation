#!/usr/bin/env bash
# T1 rerun after the target fix of ADR-037 (jump direction from the label position; spans collapsed),
# on dataset_v2 (all 32 configs, so the manifest hash equals the main study's). Jobs log to
# /root/logs/jobs.log via vastai_job.sh.
#   setup:              scripts/vastai_t1_rerun.sh setup
#   GPU job(s):         scripts/vastai_t1_rerun.sh neural <archs> <seeds>   (e.g. transformer 1,2,3)
#   CPU job:            scripts/vastai_t1_rerun.sh classical
set -euo pipefail
cd /root/ml-vm-deobfuscation
T1=plain,permute,junk,junk+opaque,flatten,junk+opaque+flatten,junk+opaque+flatten+encode,full,flatten@chain,full@chain
case "${1:-}" in
setup)
  mkdir -p /root/logs
  command -v /usr/bin/time >/dev/null || (apt-get update -qq && apt-get install -y -qq time wget >/dev/null)
  if ! command -v go &>/dev/null; then
    wget -q "https://go.dev/dl/go1.23.4.linux-amd64.tar.gz" -O /tmp/go.tar.gz
    rm -rf /usr/local/go && tar -C /usr/local -xzf /tmp/go.tar.gz && rm /tmp/go.tar.gz
  fi
  export PATH="/usr/local/go/bin:$PATH"
  if [ ! -x ml/.venv/bin/python ]; then
    pip install --quiet uv && uv venv --python 3.12 ml/.venv && source ml/.venv/bin/activate \
      && uv pip install --quiet -r ml/requirements.txt
  fi
  source ml/.venv/bin/activate
  (cd minivm && go run ./tools/datagen -output ../dataset_v2 -clean -max-steps 1000000)
  python3 -c "import json; print('manifest', json.load(open('dataset_v2/manifest.json'))['content_sha256'])"
  OMP_NUM_THREADS=1 PYTHONPATH=. python -W ignore -m ml.data.warm_cache --dataset dataset_v2 \
    --workers "${WORKERS:-20}" --configs "$T1"
  echo "T1 SETUP COMPLETE"
  ;;
neural)
  ./vastai_job.sh "t1n_${2//,/_}_s${3//,/}" 6 ml.tasks.t1_trace2ir.train_neural --dataset dataset_v2 \
    --results-dir ml/results/t1_neural --device cuda --archs "$2" --seeds "$3" \
    --max-windows-per-run 32 --configs "$T1"
  ;;
classical)
  ./vastai_job.sh t1_classical 4 ml.tasks.t1_trace2ir.train_classical --dataset dataset_v2 \
    --results-dir ml/results/t1_classical --max-windows-per-run 32 --configs "$T1"
  ;;
esac
