#!/usr/bin/env bash
set -euo pipefail

no_llm=false
force=false
for arg in "$@"; do
    case "$arg" in
        --no-llm) no_llm=true ;;
        --force) force=true ;;
        *) echo "Usage: $0 [--no-llm] [--force]" >&2; exit 2 ;;
    esac
done

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(dirname -- "$scripts")
python="$repo/ml/.venv/bin/python"
dataset=${DATASET:-$repo/dataset_ladder}
results=${RESULTS_ROOT:-$scripts/results}
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

if ! $no_llm; then
    savant=${SAVANT:?set SAVANT to the path of the Savant client script (savant.py)}
    stage_root=${E12_STAGE:-${TMPDIR:-/tmp}/e12-stage}
fi

status=0
for program in fib_rec mulmod_peasant bit_reverse8 crc8_arith; do
    for config in full full_extended; do
        out="$results/${program}__${config}"
        "$python" "$scripts/pack_traces.py" --dataset "$dataset" --program "$program" \
            --config "$config" --seed 1 --out "$out" || { status=1; continue; }
        "$python" "$scripts/make_prompt.py" --pack "$out" --config "$config" || { status=1; continue; }
        if ! $no_llm && { $force || [[ ! -f "$out/answer.md" ]]; }; then
            "$python" "$scripts/stage.py" --pack "$out" --stage-root "$stage_root" \
                --savant "$savant" || status=1
        fi
        if [[ -f "$out/answer.md" ]]; then
            "$python" "$scripts/score.py" --pack "$out" --answer "$out/answer.md" \
                --dataset "$dataset" --out "$out/score.json" || status=1
        fi
    done
done
"$python" "$scripts/aggregate.py" --results-root "$results"
exit "$status"
