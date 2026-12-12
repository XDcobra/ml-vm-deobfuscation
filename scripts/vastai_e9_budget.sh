#!/usr/bin/env bash
# E9 revision 6 (ADR-044): repair-budget curve, unattended on one rented CPU-heavy instance.
#   scripts/vastai_e9_budget.sh [workers]     # run under setsid nohup from /root/ml-vm-deobfuscation
#   E9_MODE=verify scripts/vastai_e9_budget.sh [workers]   # revision 7 (ADR-045): verifying arm too
#   E9_MODE=dse scripts/vastai_e9_budget.sh [workers]      # revision 8 (ADR-046): + pruner stage 4
# Writes ml/results/analysis/functional_budget_L3{,_val}.json (verify: ..._L3{,_val}_verify.json; dse: ..._dse.json). Status lines in /root/logs/jobs.log:
# SETUP COMPLETE, JOB e9b START/EXIT, ALL DONE. After ALL DONE the instance waits IDLE_HOURS for the
# download, then stops itself (if the container has an API key).
set -uo pipefail
cd /root/ml-vm-deobfuscation
W=${1:-28}
IDLE_HOURS=${IDLE_HOURS:-4}
LOG=/root/logs; mkdir -p "$LOG"
EXPECTED=dc00b9d976fc9a00efe2fe5e7a41ae6914598ccaf26de94bab0fb6c931e124c0   # dataset_v2 content hash
if [ "${E9_MODE:-}" = verify ] || [ "${E9_MODE:-}" = dse ]; then
  CONFIGS=junk+opaque+flatten+encode,junk+opaque+flatten
  SEEDS="junk+opaque+flatten+encode=1,2,3;junk+opaque+flatten=1,2,3"
  EXTRA="--verify-points 400:200,1600:800,3200:1600 --verify-protos heldout --tag verify"; TAGDIR=_verify
  if [ "$E9_MODE" = dse ]; then   # revision 8 (ADR-046): pruner stage 4, dead-store elimination
    EXTRA="--verify-points 400:200,1600:800,3200:1600 --verify-protos heldout --prune-dse --tag dse"; TAGDIR=_dse
  fi
else
  CONFIGS=full_extended,full,junk+opaque+flatten+encode,junk+opaque+flatten
  SEEDS="full_extended=1;full=1;junk+opaque+flatten+encode=1,2,3;junk+opaque+flatten=1,2,3"
  EXTRA=""; TAGDIR=""
fi
NC=$(tr ',' '\n' <<< "$CONFIGS" | wc -l)
NS=20   # 20 builds per config and split: one build per shard
note() { echo "$1 $(date +%H:%M:%S)" >> "$LOG/jobs.log"; }
retry() { for i in 1 2 3 4 5; do "$@" && return 0; sleep 20; done; return 1; }

setup() {
  command -v /usr/bin/time >/dev/null || (apt-get update -qq && apt-get install -y -qq time wget >/dev/null)
  if ! command -v go &>/dev/null; then
    retry wget -q "https://go.dev/dl/go1.23.4.linux-amd64.tar.gz" -O /tmp/go.tar.gz || return 1
    rm -rf /usr/local/go && tar -C /usr/local -xzf /tmp/go.tar.gz && rm /tmp/go.tar.gz
  fi
  export PATH="/usr/local/go/bin:$PATH" UV_HTTP_TIMEOUT=300
  if [ ! -x ml/.venv/bin/python ]; then
    retry pip install --quiet uv || return 1
    uv venv --python 3.12 ml/.venv || return 1
    grep -v '^torch' ml/requirements.txt > /tmp/req_e9.txt
    retry uv pip install --quiet --python ml/.venv/bin/python -r /tmp/req_e9.txt || return 1
  fi
  pip install --quiet vastai 2>/dev/null || true
  (cd minivm && go run ./tools/datagen -output ../dataset_v2 -clean -max-steps 1000000) || { note "SETUP FAIL datagen"; return 1; }
  h=$(ml/.venv/bin/python -c "import json; print(json.load(open('dataset_v2/manifest.json'))['content_sha256'])")
  echo "dataset_v2 $h" >> "$LOG/jobs.log"
  [ "$h" = "$EXPECTED" ] || { note "SETUP FAIL dataset hash"; return 1; }
  PYTHONPATH=. ml/.venv/bin/python -m pytest -q ml/tests/test_functional.py > "$LOG/pytest.log" 2>&1 \
    || { note "SETUP FAIL tests"; return 1; }
  PYTHONPATH=. OMP_NUM_THREADS=1 ml/.venv/bin/python -W ignore -m ml.data.warm_cache --dataset dataset_v2 \
    --workers "$W" --configs "$CONFIGS" > "$LOG/warm.log" 2>&1 || { note "SETUP FAIL warm cache"; return 1; }
  note "SETUP COMPLETE"
}

run() {
  local L=logs/e9b$TAGDIR; rm -rf "$L" ml/results/analysis/functional_budget${TAGDIR}_shards; mkdir -p "$L"
  # longest first: the revision-5 per-shard times (scripts/e9_order.txt) for these configs
  # (configs sharded 20-fold there); the remaining configs follow, they are the cheap ones
  awk -v cf=",$CONFIGS," -v ns=$NS '!/^#/ && $5 == ns && index(cf, "," $3 ",") {print $2, $3, $4}' \
    scripts/e9_order.txt > "$L/order.txt"
  for c in ${CONFIGS//,/ }; do for split in test val; do for ((k = 0; k < NS; k++)); do
    grep -qx "$split $c $k" "$L/order.txt" || echo "$split $c $k" >> "$L/order.txt"
  done; done; done
  [ "$(wc -l < "$L/order.txt")" -eq $(( NC * 2 * NS )) ] || { echo "order list incomplete"; return 1; }
  export PYTHONPATH=. OMP_NUM_THREADS=1
  xargs -P "$W" -L 1 bash -c '
    ml/.venv/bin/python -W ignore -m ml.analysis.functional_budget --dataset dataset_v2 --split $0 \
      --configs $1 --seeds "'"$SEEDS"'" '"$EXTRA"' --shard $2/'"$NS"' > '"$L"'/$0_$1_$2.log 2>&1
    echo "JOB $0 $1 $2 EXIT $?"' < "$L/order.txt" | tee "$L/jobs.log"
  grep -q "EXIT [1-9]" "$L/jobs.log" && { echo "some shards failed"; return 1; }
  local spec; spec=$(for c in ${CONFIGS//,/ }; do printf '%s=%s,' "$c" "$NS"; done); spec=${spec%,}
  for split in test val; do
    ml/.venv/bin/python -W ignore -m ml.analysis.functional_budget --dataset dataset_v2 --split $split \
      --configs "$CONFIGS" --seeds "$SEEDS" $EXTRA --merge-shards "$spec" > "$L/merge_$split.log" 2>&1 \
      || { echo "merge $split failed"; return 1; }
  done
}

note "DRIVER START"
if setup; then
  note "JOB e9b START"
  s=$(date +%s)
  run > "$LOG/e9b.log" 2>&1
  note "JOB e9b EXIT $? $(( $(date +%s) - s ))s"
fi
note "ALL DONE"
sleep $(( IDLE_HOURS * 3600 ))   # download window
for v in CONTAINER_API_KEY CONTAINER_ID; do
  [ -n "${!v:-}" ] || export "$v=$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"
done
if [ -n "${CONTAINER_API_KEY:-}" ] && [ -n "${CONTAINER_ID:-}" ] && command -v vastai >/dev/null; then
  note "STOPPING INSTANCE"
  vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" >> "$LOG/jobs.log" 2>&1
else
  note "NO SELF-STOP (no container API key)"
fi
