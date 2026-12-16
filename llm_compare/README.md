# E12 · Long-context LLM comparison

E12 follows [ADR-048](../docs/09_decisions.md#adr-048--e12-a-long-context-llm-as-a-comparison-attacker-refines-adr-010).
An untrained LLM examines attacker-visible traces from one protected build of the toy
minivm and proposes opcode names, inserted instructions, and function pseudocode.
E12 is a comparison only, outside the report. Check claimed trace evidence before citing it.

Run from the repository root with the existing `ml/.venv`.

```sh
DATASET=/path/to/dataset_ladder RESULTS_ROOT=/path/to/results bash llm_compare/run_all.sh --no-llm
PYTHONPATH=. ml/.venv/bin/python -m pytest -q llm_compare/tests -p no:cacheprovider
```

The driver covers seed 1 of the four test programs on `full` and `full_extended`.
`--no-llm` packs and prompts all builds and scores any existing `answer.md`. Omit
it to use the external Savant client script given in `SAVANT` (required). `DATASET`
defaults to `dataset_ladder/` in the repository root. `RESULTS_ROOT` defaults to
`llm_compare/results`. Existing answers are reused unless `--force` is set.
The driver attempts every build and aggregates at the end even if a call fails.

Savant includes the context filename in the model input. The driver copies both
inputs to `${E12_STAGE:-$TMPDIR/e12-stage}/b<first 12 hex of trace SHA-256>/`
and passes only the staged paths. Use a neutral staging root. The prompt describes
the active passes from `allConfigs` in `minivm/tools/datagen/backend.go`. The pass
configuration is known to the model, as in per-configuration T2, and the program
identity is withheld.

Each `<program>__<config>/` contains `traces.txt` and `pack.json` from `pack_traces.py`,
`prompt.md` from `make_prompt.py` and `prompt_template.md`, `savant.log` from the
external call, the returned `answer.md`, and `score.json` from `score.py`.
`answer.meta.json` records the staged input hashes, Savant arguments, timestamps,
and exit code. The scorer rejects answers with mismatched hashes when that sidecar
is present. Answers supplied manually without a sidecar can be scored without a
provenance check. `aggregate.py` writes `summary.json` and `summary.md` at the
results root. The token estimate includes the trace header
and uses `ceil(bytes / 1.55)` (calibrated on a real run). The packer adds runs by packed block size, breaking
ties by input index. If no whole run fits, it keeps as many complete events as
possible from the smallest run. Step coverage divides packed steps by the total
steps in the selected runs and in all input runs, respectively.

Opcode scores count each packed byte once and record coverage against all executed
bytes in the build. Macro-F1 averages over semantic classes present in the ground
truth. The four-build pool compares with the T2 headline. Individual build scores
compare with T2 per-program scores, and the unweighted mean gives each program
equal weight. Missing bytes and non-object predictions count as `UNKNOWN` without
a confidence bucket. A prediction object with missing or invalid confidence counts
as `low` and increments the invalid-confidence count.

The optional inserted-address score joins unique executed `(fid, ip)` pairs to
`(func_id, byte_offset)`. It reports prevalence, precision, recall, and F1 for
`is_dummy == true` (the prompt's target and T3 label) and `origin != "orig"`.
It also reports the same prediction metrics for an all-executed-sites baseline
and counts predicted sites by origin. Predictions outside the packed execution
are ignored. Metrics with a zero denominator are zero. The pseudocode is qualitative.
