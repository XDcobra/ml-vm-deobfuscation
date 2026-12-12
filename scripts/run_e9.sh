#!/usr/bin/env bash
# E9 functional recovery (docs/11, E9, design revision 5): every config, test and validation
# programs, L3, random forests seeds 1-3. Builds are split into shards that run in parallel
# processes; the merge step writes the same JSON as one unsharded run (checked: identical).
#
#   scripts/run_e9.sh <dataset> [workers] [results-dir]
#     <dataset>      dataset directory relative to the repo root holding all nine configs: dataset_v2
#                    from (cd minivm && go run ./tools/datagen -output ../dataset_v2 -clean -max-steps 1000000)
#     [workers]      parallel processes (default: number of cores)
#     [results-dir]  default ml/results -> ml/results/analysis/functional_L3.json, functional_L3_val.json
#
# Shard files (raw accumulators, pickle) go to <results-dir>/analysis/functional_shards/; logs to
# logs/e9/run/. Requires bash >= 4 (associative arrays).
set -u
cd "$(dirname "$0")/.."
DS=${1:?usage: scripts/run_e9.sh <dataset> [workers] [results-dir]}
W=${2:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}
R=${3:-ml/results}
L=logs/e9/run
PY=${PY:-ml/.venv/bin/python}
mkdir -p "$L"
export PYTHONPATH=. OMP_NUM_THREADS=1
CONFIGS=full_extended,full,junk+opaque+flatten+encode,junk+opaque+flatten,flatten,junk+opaque,junk,permute,plain
# shards per config (heavy first): 20 builds per split, so 20 shards = 1 build per process
declare -A NS=([full_extended]=20 [full]=20 [junk+opaque+flatten+encode]=20 [junk+opaque+flatten]=10
               [flatten]=5 [junk+opaque]=4 [junk]=2 [permute]=2 [plain]=1)
SPEC=$(for c in ${CONFIGS//,/ }; do printf '%s=%s,' "$c" "${NS[$c]}"; done); SPEC=${SPEC%,}

# 1. behaviour cache of every build (atomic writes; shards would otherwise build it concurrently)
$PY -W ignore -m ml.data.warm_cache --dataset "$DS" --workers "$W" --configs "$CONFIGS" > "$L/warm.log" 2>&1 \
  || { echo "warm_cache failed, see $L/warm.log"; exit 1; }

# 2. sharded collect, heaviest jobs first
jobs=()
for c in ${CONFIGS//,/ }; do for split in test val; do
  for ((k = 0; k < ${NS[$c]}; k++)); do jobs+=("$split $c $k ${NS[$c]}"); done
done; done
# optional scheduling hint (results do not depend on the order): E9_ORDER=<file> with lines
# "<seconds> <split> <config> <k> <n>" from an earlier run, longest first (scripts/e9_order.txt);
# it must name exactly the same shards
if [ -n "${E9_ORDER:-}" ]; then
  ordered=$(awk '!/^#/ {print $2, $3, $4, $5}' "$E9_ORDER")
  if [ "$(sort <<< "$ordered")" != "$(printf '%s\n' "${jobs[@]}" | sort)" ]; then
    echo "E9_ORDER $E9_ORDER does not match the shard list"; exit 1
  fi
  mapfile -t jobs <<< "$ordered"
fi
printf '%s\n' "${jobs[@]}" | xargs -P "$W" -L 1 bash -c '
  '"$PY"' -W ignore -m ml.analysis.functional --visibility L3 --jobs 1 --dataset '"$DS"' \
    --split $0 --configs $1 --shard $2/$3 --results-dir '"$R"' > '"$L"'/$0_$1_$2of$3.log 2>&1
  echo "JOB $0 $1 $2/$3 EXIT $?"' | tee "$L/jobs.log"
if grep -q "EXIT [1-9]" "$L/jobs.log"; then echo "some shards failed, see $L/jobs.log"; exit 1; fi

# 3. merge per split into the result JSONs
for split in test val; do
  $PY -W ignore -m ml.analysis.functional --visibility L3 --dataset "$DS" --split $split \
    --configs "$CONFIGS" --merge-shards "$SPEC" --results-dir "$R" > "$L/merge_$split.log" 2>&1 \
    || { echo "merge $split failed, see $L/merge_$split.log"; exit 1; }
done
echo "E9 DONE: $R/analysis/functional_L3.json $R/analysis/functional_L3_val.json"
