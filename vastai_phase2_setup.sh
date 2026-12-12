#!/usr/bin/env bash
# Phase-2 Vast.ai setup: toolchain, tests, dataset. Training jobs are started
# separately (one nohup job per task, logs in /root/logs) so each can be
# monitored and restarted on its own.
set -euo pipefail

WORKDIR="$(cd "$(dirname "$0")" && pwd)"
cd "$WORKDIR"
mkdir -p /root/logs

t0=$(date +%s)
stamp() { echo "[$(date +%H:%M:%S) +$(( $(date +%s) - t0 ))s] $*"; }

stamp "[1/4] Go"
if ! command -v go &>/dev/null; then
    wget -q "https://go.dev/dl/go1.23.4.linux-amd64.tar.gz" -O /tmp/go.tar.gz
    rm -rf /usr/local/go && tar -C /usr/local -xzf /tmp/go.tar.gz && rm /tmp/go.tar.gz
fi
export PATH="/usr/local/go/bin:$PATH"
go version

stamp "[2/4] Python venv"
# requirements.txt pins Python 3.12 wheels; the image ships 3.11, so uv fetches 3.12.
pip install --quiet uv
uv venv --python 3.12 ml/.venv
source ml/.venv/bin/activate
uv pip install --quiet -r ml/requirements.txt
python3 -c "import torch, torch_geometric; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"

stamp "[3/4] Go tests"
(cd minivm && go test ./... -count=1 -timeout=300s)

stamp "[4/4] Dataset (all configs)"
(cd minivm && go run ./tools/datagen -output "$WORKDIR/dataset" -clean -max-steps 1000000)
du -sh "$WORKDIR/dataset"
python3 -c "import json; m=json.load(open('$WORKDIR/dataset/manifest.json')); print('content_sha256', m.get('content_sha256')); print('counts', m.get('counts'))"

stamp "SETUP COMPLETE"
