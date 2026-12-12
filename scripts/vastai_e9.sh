#!/usr/bin/env bash
# E9 functional recovery, design revision 5 (ADR-043), unattended on one rented CPU-heavy instance.
# Rerun after the first revision-5 run turned out to have the repair's span move off (a store_true
# CLI flag overrode the module default). E9 needs no GPU and no torch.
#   scripts/vastai_e9.sh [workers]     # run under setsid nohup from /root/ml-vm-deobfuscation
# Status lines go to /root/logs/jobs.log: SETUP COMPLETE, JOB e9 START/EXIT, ALL DONE. After ALL DONE
# the instance waits IDLE_HOURS for the download, then stops itself (if the container has an API key).
set -uo pipefail
cd /root/ml-vm-deobfuscation
W=${1:-24}
IDLE_HOURS=${IDLE_HOURS:-4}
LOG=/root/logs; mkdir -p "$LOG"
EXPECTED=dc00b9d976fc9a00efe2fe5e7a41ae6914598ccaf26de94bab0fb6c931e124c0   # dataset_v2 content hash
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
  (cd minivm && go test ./tools/datagen/ -run TestSubstEncodeProvenance) || { note "SETUP FAIL label test"; return 1; }
  (cd minivm && go run ./tools/datagen -output ../dataset_v2 -clean -max-steps 1000000) || { note "SETUP FAIL datagen"; return 1; }
  h=$(ml/.venv/bin/python -c "import json; print(json.load(open('dataset_v2/manifest.json'))['content_sha256'])")
  echo "dataset_v2 $h" >> "$LOG/jobs.log"
  [ "$h" = "$EXPECTED" ] || { note "SETUP FAIL dataset hash"; return 1; }
  PYTHONPATH=. ml/.venv/bin/python -m pytest -q ml/tests/test_functional.py > "$LOG/pytest.log" 2>&1 \
    || { note "SETUP FAIL tests"; return 1; }
  note "SETUP COMPLETE"
}

note "DRIVER START"
if setup; then
  rm -rf ml/results/analysis/functional_shards logs/e9/run
  note "JOB e9 START"
  s=$(date +%s)
  E9_ORDER=scripts/e9_order.txt PY=ml/.venv/bin/python scripts/run_e9.sh dataset_v2 "$W" ml/results > "$LOG/e9.log" 2>&1
  note "JOB e9 EXIT $? $(( $(date +%s) - s ))s"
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
