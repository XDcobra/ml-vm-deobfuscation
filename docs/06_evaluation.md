# 06 — Phase 5: Evaluation & visualization

> **Prerequisites:** Phase 4 in progress or complete ([05_ml-attacks.md](05_ml-attacks.md) — models
> trained, metrics available).
> **Next phase:** [07_report.md](07_report.md) (the LaTeX report consumes these figures).

All numbers and figures are produced by `ml/eval/` from a single entry point, deterministically, and
written as files that `report/` includes directly. No hand-edited results.

## Metrics per task

| Task | Primary metrics | Notes |
|------|-----------------|-------|
| T1 Trace→IR | exact-match, token edit distance, BLEU-for-code, sequence accuracy | report per-length buckets |
| T2 Opcode meaning | accuracy, precision, recall, **F1**, confusion matrix | macro-F1 over semantic-op classes |
| T3 Dummy detection | precision, recall, **F1**, PR-AUC on the dummy class | class-imbalanced — PR over accuracy |
| GNN / CFG | node accuracy, graph accuracy, graph-edit similarity | plus the two-source ablation gap |

Always include **baselines** (majority-class, random, and for T1 a copy/identity baseline) so a score is
interpretable. Report calibration where it matters.

### Metric definitions (so numbers are unambiguous)

| Metric | Definition |
|--------|------------|
| **T2 macro-F1** *(headline)* | unweighted mean of per-class F1 over the semantic ops that have ≥ 1 sample in the evaluated split; unit = `(build, byte)` |
| T2 execution-weighted accuracy | accuracy with each `(build, byte)` weighted by its share of executed steps |
| T2 build-level exact recovery | fraction of builds for which **every** used byte is classified correctly |
| **T3 F1 (dummy class)** *(headline)* | F1 of the positive class at the threshold that maximizes F1 on **val**; unit = executed instruction site |
| T3 PR-AUC | average precision over sites; the chance level equals the dummy prevalence and is drawn in every PR plot |
| **T1 normalized edit similarity** *(headline)* | `1 − Levenshtein(pred, ref) / max(len(pred), len(ref))` over target tokens, averaged over windows **with a non-empty target** (ADR-026); across configs compared only on windows with 1–16 original steps (ADR-030), since fixed windows hold long targets on `plain` and short ones under obfuscation |
| T1 exact match | fraction of windows whose predicted token sequence equals the reference |
| T1 instruction accuracy ("sequence accuracy") | fraction of reference instructions (mnemonic + operands) reproduced at the aligned position |
| T1 BLEU-for-code | corpus BLEU-4 over target tokens, reported for comparability with the NMT literature |
| GNN G1 role macro-F1 *(implemented headline)* | per **executed instruction**: each instruction takes its block's prediction and is compared with the role of its true (labels) block (ADR-029); node-level accuracy / macro-F1 kept in the run files but not comparable across CFG sources |
| GNN G2 edge F1 *(headline of G2, ADR-031)* | F1 over predicted vs. true `cfg_true` edges among body blocks |
| GNN G2 graph accuracy | fraction of functions whose recovered CFG equals `cfg_true` exactly |
| GNN G2 graph-edit similarity | `1 − GED / (n_blocks + n_true_edges)`, with GED = number of edge insertions + deletions (node set is given) |

Per-length buckets for T1: source windows are bucketed by the number of **non-noise** steps they contain
(0–16, 17–32, 33–48, 49–64), which separates "mostly dispatcher" windows from dense ones.

### Baselines per task

| Task | Trivial baselines | Non-ML analyst baseline (must also be beaten) |
|------|-------------------|-----------------------------------------------|
| T2 | majority class, uniform random | frequency-rank matching |
| T3 | all-negative, prevalence-rate random | dataflow rule (dead store / push consumed by pop-only) |
| T1 | identity/copy | classical T3 → classical T2 pipeline |
| GNN G2 | no-edge, complete graph | observed dynamic succession between body blocks |

## Pre-registered targets (ADR-018)

These thresholds are fixed **before** any model is trained. They are expectations to test, not results;
they are stated so that "the attack works" has a meaning decided in advance. Missing a target is a finding
(the pass stack resists that attack) and goes into the report as such.

| Task | Headline metric | Config `P` / `J` alone (easy end) | Config `full` (hard end) | Additional requirement |
|------|-----------------|-----------------------------------|--------------------------|------------------------|
| T2 | macro-F1, test programs | ≥ 0.90 (on `P`) | ≥ 0.75 | ≥ 0.15 absolute above frequency-rank matching |
| T3 | F1 dummy class, test programs | ≥ 0.85 (on `J`) | ≥ 0.70 | PR-AUC ≥ 2 × prevalence; ≥ 0.10 F1 above the dataflow rule **or** an explicit statement that learning adds nothing over analysis |
| T1 | normalized edit similarity, test programs | ≥ 0.80 (on `P`) | ≥ 0.55 | above the T2+T3 pipeline baseline on `full` |
| GNN G1 | block-role macro-F1 | — | ≥ 0.85 (label CFG), ≥ 0.75 (trace CFG) | gap between CFG sources reported |
| GNN G2 | edge F1 on flattened functions | ≥ 0.70 on `F` (label CFG) | ≥ 0.50 on `full` (trace CFG) | compared against dynamic succession — *added in phase 2, see ADR-031* |

How the targets were set: the easy-end values assume that a single pass leaves strong behavioral
signatures (an opcode's stack effect does not change when its byte is renamed); the hard-end values allow
roughly a 15–25 point degradation from the combined passes. They are deliberately moderate — the point of
the project is the *ranking of passes by damage done*, not a leaderboard number.

**Project-level success criteria** (what makes the project defensible irrespective of the numbers):

1. T2 and T3 each have a classical and a sequence model evaluated on unseen programs with all baselines.
2. The pass-ablation figure exists and shows, with seed variation, an ordering of the passes.
3. Every number in the report regenerates from one command.
4. At least one concrete, evidence-backed recommendation for the follow-up defence work follows from the ablation
   ("pass X costs the attacker N points on task Y; pass Z costs nothing").

## Statistical protocol

- **Seeds:** neural models are trained with 3 seeds; tables show mean ± standard deviation. Classical
  models use 3 seeds for RF/XGBoost bootstrap randomness.
- **Per-program reporting:** with 4 test programs, every headline table has a companion table (appendix)
  listing the metric per test program. A headline number never hides one failing program.
- **Uncertainty over data:** 95 % bootstrap confidence intervals (1,000 resamples) computed by resampling
  **builds within each test program**, never individual samples across programs.
- **LOFO:** mean ± std over the 8 leave-one-family-out folds for the classical models and the best
  sequence model per task ([04](04_trace-and-dataset.md)).
- **Claims of difference** between two models or two configs are made only when the intervals do not
  overlap or a paired test over builds (Wilcoxon signed-rank on per-build scores) gives p < 0.05; otherwise
  the report says "no detectable difference".
- **Train/val/test gap** is reported for every model as a memorization check.

## The comparisons that make the paper

1. **Model-ladder comparison** — classical vs. sequence vs. graph, per task. Shows what structure each
   model class buys.
2. **Per-obfuscation-pass ablation** — attack success at T1 (plain VM) vs T2, and T2 pass-by-pass (junk
   only, +opaque, +flatten, +encode, +permute, +encrypt). This is the **headline result and the direct
   bridge to the follow-up defence work**: it ranks the passes by how much each degrades the attacker.
3. **Generalization** — because splits are by function, test scores already measure generalization to
   unseen programs; report train/test gaps.
4. **Cross-VM (optional / stretch — Phase 7)** — if time permits, apply the same models to the earlier SVM study's
   SVM traces and report transfer. See [08_roadmap.md](08_roadmap.md) for Phase 7 scope.

5. **Attacker capabilities (step 1 of the attack)** — the main results assume the full VM-level view
   (attacker model A1). The *capability ladder* (ADR-032) retrains the classical T2/T3 models under
   restricted views (L0 opcode byte + ip, L1 + operand bytes, L2 + stack depth, L3 = A1, and L3 minus
   one component) on `permute`/`junk`, `full`, `full_extended`; results in
   `ml/results/capability/<level>/`, table `tab_capability.tex`. The *native-trace pilot* (ADR-033)
   measures how much of that view a DBI trace of the stripped binary yields without symbols
   (segmentation, opcode byte and ip, operand bytes, handler classes); script
   `native_pilot/run_pilot.sh`, analysis `ml.analysis.native_pilot`, table `tab_native_pilot.tex`.
   Together they say which part of step 1 the follow-up defence work has to defend.

### How the ablation is laid out (which configs feed which curve)

A task only exists on configs that contain "its" pass (no permutation ⇒ nothing to recover for T2; no junk
⇒ nothing to detect for T3). The config grid in [04](04_trace-and-dataset.md) is built around that:

| Curve / table | x-axis (configs) | y-axis |
|---------------|------------------|--------|
| **Cumulative chain** (centerpiece) | `plain` → `J` → `J+O` → `J+O+F` → `J+O+F+E` → `full` | T1 edit similarity; GNN G2 edge F1 (from `J+O+F` on); T3 F1 (from `J` on) |
| **T2 anchored** | `P`, `P+J`, `P+O`, `P+F`, `P+E`, `full` | T2 macro-F1, per model class |
| **T3 anchored** | `J`, `J+O`, `J+F`, `J+E`, `P+J`, `full` | T3 F1 (dummy) and F1 (noise) |
| **Pass-damage ranking** | one bar per pass X | score on anchor alone − score on anchor+X (T2: anchor `P`; T3: anchor `J`), with CI |
| *Optional:* leave-one-out | `full` vs. `full−X` | marginal damage of each pass inside the full stack |
| Feature-group ablation | G1…G5 (T2), D1…D4 (T3), each removed in turn | drop in headline metric — shows what hand analysis contributes |

Because each pass uses its own RNG stream ([03](03_obfuscation-layer.md)), two configs with the same seed
index differ *only* in the added pass, so per-build paired differences are meaningful.

## Figures (auto-generated into `report/figures/`)

- Per-task metric bars across the model ladder.
- Confusion matrices (T2) and PR curves (T3).
- The pass-ablation curve (x = passes enabled, y = attack success) — the centerpiece.
- CFG-source ablation bars (GNN supervised vs. trace-recovered).
- Dataset descriptives (trace lengths, dummy ratios, opcode distributions per tier).

Planned files (stable names so `report/*.tex` can reference them before they exist):

| File | Content |
|------|---------|
| `fig_dataset_trace_lengths.pdf` | trace-length distributions per config (log scale) |
| `fig_dataset_op_support.pdf` | semantic-op frequencies, T1 vs. `full` |
| `fig_ladder_t2.pdf`, `fig_ladder_t3.pdf`, `fig_ladder_t1.pdf` | model-ladder bars with baselines and ± std |
| `fig_t2_confusion.pdf` | confusion matrix of the best T2 model on `full` |
| `fig_t3_pr.pdf` | PR curves on `J` and `full`, prevalence line drawn |
| `fig_ablation_chain.pdf` | the cumulative-chain curve (centerpiece) |
| `fig_ablation_t2_anchored.pdf`, `fig_ablation_t3_anchored.pdf` | anchored ablations |
| `fig_pass_damage.pdf` | pass-damage ranking bars with CIs |
| `fig_feature_groups.pdf` | feature-group ablation |
| `fig_gnn_cfg_source.pdf` | label-CFG vs. trace-CFG |
| `fig_lofo.pdf` | LOFO fold scores per task |
| `tab_*.tex` | every table as a `\input`-able LaTeX fragment; `results.json` with every quoted number |

Numbers quoted in running text are emitted as LaTeX macros (`results_macros.tex`, e.g.
`\newcommand{\TtwoFullMacroF}{0.81}`) so prose can never drift from the result files.

## Reproducibility contract

- One command regenerates every figure from `dataset/` (which itself regenerates from seeds).
- Each run logs: git sha, seeds, dataset manifest hash, model config, environment.
- Numbers quoted in the report are pulled from the generated result files, never transcribed by hand.

Entry points (as implemented): `python -m ml.eval.run_eval --results-dir ml/results` rebuilds every
table, figure and macro from the stored results, and `python -m ml.eval.check_complete` refuses partial
result sets; `ml/scripts/run_all.sh [--smoke] [--device cuda] [--configs ...]` retrains every rung of
every task first and then calls `run_eval` (GPU recommended for the neural rungs, see the compute budget
in [05](05_ml-attacks.md)); `--smoke` runs the whole chain on tiny budgets on a CPU. The planned
`ml.eval.run_all` module was not created; the root `README.md` gives the reproduction order and
points to the exact commands per experiment in `docs/11`.

Determinism scope: figures and tables are bit-identical when rebuilt from the same `runs/`. Retraining is
bit-reproducible for classical models and for CPU runs on the same platform; GPU training may differ in
the last digits across hardware, which is why results carry seed variance and the environment is logged.
Across CPU platforms retraining is *not* bit-identical (found 2026-12-09): a local arm64 rerun of E9
(`J+O+F+E`, seed 1) had identical outcomes for 114/160 and 105/160 records of the x86 cloud run, with
different repair paths in most records and aggregate values within 0.025 (same pinned packages;
floating-point differences in feature computation or forest training, not isolated; docs/11, E9).
Reproduce a stored result on the same CPU type and instruction-set features; cloud logs should record
the CPU model and flags (they did not so far).

Capability ladder: `scripts/run_capability.sh dataset_ladder` (after `datagen` for the four anchor
configs into `dataset_ladder/`; same master seed, so the builds equal those of the full dataset).
Native pilot: build `native_pilot/qemu/Dockerfile` as `minivm-qemu-plugin`, then
`native_pilot/run_pilot.sh` and `python -m ml.analysis.native_pilot`. Both feed `ml.eval.run_eval`.

## Done when

1. `ml/eval/` has a single entry point that produces every figure and metric table from `dataset/`.
2. Every figure listed above exists in `report/figures/` after one run.
3. All baselines (majority-class, random, copy/identity for T1) are included alongside model results.
4. The per-pass ablation curve is generated.
5. Re-running the entry point with the same seeds produces identical output.
6. The pre-registered targets table is rendered with achieved values next to the targets.
7. Per-program companion tables and LOFO results are generated for every headline number.

Estimated effort: about 1 working week, most of it overlapping with late Phase 4 (the eval entry point is
started with the first classical model, not after the last neural one).
