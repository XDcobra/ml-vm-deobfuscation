# 05 — Phase 4: ML attacks

> **Prerequisites:** Phase 3 complete ([04_trace-and-dataset.md](04_trace-and-dataset.md) — dataset
> builds from seed, splits verified).
> **Next phase:** [06_evaluation.md](06_evaluation.md) (metrics, comparisons, figures).
> **Hard rule:** No raw-LLM deobfuscation (see `09_decisions.md`, ADR-010).

The attacker (`ml/`). Three tasks + a graph model, each climbing a **classical → sequence → graph** ladder.
Input is the dataset from [04](04_trace-and-dataset.md); supervision is the labels from
[03](03_obfuscation-layer.md). **No chat-LLM attack** — trained models only.

## The model ladder (applies per task)

1. **Classical** — Random Forest / XGBoost / Logistic Regression on hand-made features: opcode
   histograms, opcode n-grams, stack/local-effect summaries, operand statistics, CFG stats. Fast, strong
   baselines, interpretable feature importance.
2. **Sequence** — 1D-CNN, LSTM/GRU, Transformer encoder; seq2seq (Transformer / BiLSTM+attention) for T1.
   Models the trace as an ordered event stream.
3. **Graph** — GCN / GraphSAGE / GAT over the CFG. Structure-aware; see the GNN section.

## Task summary

| Task | Unit of prediction (one sample) | Input (attacker-visible only) | Label (from `labels.json`) | Configs used |
|------|---------------------------------|-------------------------------|----------------------------|--------------|
| **T2** | one `(build, physical opcode byte)` | all executions of that byte in the build's 12 traces | `semantic_op` (≤ 25 observed classes) | those containing `P` |
| **T3** | one executed instruction site `(build, func_id, byte_offset)` | its executions + surrounding steps | `is_dummy` (primary), `is_noise` (secondary) | those containing `J` |
| **T1** | one trace window (64 steps) | the window's steps | the de-obfuscated IR of that window | all |
| **GNN** | one `(build, function)` graph | CFG recovered from traces (or from labels, as upper bound) | block role; true-CFG edges | all, emphasis on `F` |

A *build* is one `(program, config, seed)` compile; all 12 input runs of a build share the same bytecode
and the same opcode permutation, so they are pooled when describing a byte or an instruction site.

### The behavior vector (shared step representation)

Because the permutation is redrawn per build, **the numeric value of `phys_op` carries no information
across builds**. Every model therefore sees a step through what the instruction *did*, computed from two
consecutive `step` records of the same frame (the tracer is pre-execution, so the effect of step *i* is
the difference to the next record at the same depth):

| Group | Features per executed step |
|-------|----------------------------|
| Shape | instruction length (1–4, from `raw`); raw operand as unsigned and as signed-16 integer |
| Stack | `Δsp`; number of values popped / pushed; kind of pushed value (int/bool/none) |
| Locals | number of locals changed (0/1); index of the changed local; "new local value == old top of stack" |
| Value relations | "pushed value == some local" (and which); "pushed value == popped value(s)" |
| Control | fall-through vs. taken (`next ip ≠ ip + length`); signed jump distance; depth change (+1 / 0 / −1) |
| Arithmetic probes | for a 2-pop/1-push step with operands `a, b` and result `r`: indicator for each of `r == a+b`, `a−b`, `a·b`, `a/b`, `a%b`, the six comparisons, and (bool operands) `a&&b`, `a\|\|b`; for 1-pop/1-push: `r == −a`, `r == !a` |
| Identity (within a build only) | relative id of the byte = order of first appearance in the trace (0, 1, 2, …) — lets a sequence model see "same opcode as three steps ago" without seeing the byte |

The *arithmetic probes* are deliberately a separate feature group: they are hypothesis tests an analyst
would run, and they make arithmetic ops nearly separable by construction. Every T2 result is reported
**with and without** this group, so the report can distinguish "the model learned it" from "the feature
engineer handed it over".

## T1 — Trace → IR (`ml/tasks/t1_trace2ir/`)

Neural machine translation: source = trace events, target = normalized IR (e.g. permuted `call_*` → `CALL`
+ arity; encoded immediates → their recovered constant). Hardest task, highest risk. Models: seq2seq
Transformer, BiLSTM+attention; pointer/copy mechanism to preserve operands. Metrics: exact-match, token
edit distance, BLEU-for-code, sequence accuracy.

**Concrete formulation.** T1 is *dynamic IR recovery*: translate a window of the obfuscated trace into the
instruction sequence the **unobfuscated** program executed over the same stretch.

- **Source:** a window of 64 consecutive `step` records (stride 32), each embedded from its behavior
  vector. Function entry/exit lines become `<call>` / `<ret>` marker tokens.
- **Target:** walk the window's steps, map each to its instruction via `(func_id, ip)`, drop steps with
  `origin_uid == null` (junk, opaque guards, dispatcher), collapse each constant-decode span into the one
  original `VM_IMM`, and emit the `ir_true` entry of every remaining `origin_uid` in execution order.
  At config `plain` the target is the window itself in semantic form — a sanity check, not a result.
- **Target vocabulary (≈ 330 tokens):** the 27 mnemonics; local slots `L0`…`L15`; small constants
  `−16…255` as literal tokens; `<copy:i>` pointer tokens that copy a value seen on the source stack
  (for large constants); `<big>` fallback; jump operands reduced to direction `<fwd>` / `<back>`;
  function ids `F0`…`F3`; arity tokens `A0`…`A4`; `<bos> <eos>`. One instruction = mnemonic + 0–2 operand
  tokens, so a 64-step window yields at most ≈ 160 target tokens.
- **Why windows and not whole traces:** flattened traces reach thousands of steps; windows keep attention
  cost bounded, multiply the number of training pairs, and make the mapping local enough to generalize to
  an unseen program.
- **Models:** (a) Transformer encoder–decoder with a copy head; (b) BiLSTM encoder + attention LSTM
  decoder (pointer-generator). Greedy decoding for validation, beam 4 for test.
- **Baselines:** *identity/copy* (emit one `<unk-op>` per source step — measures how much is noise);
  *T2+T3 pipeline* (classical T3 to delete dummies, classical T2 to rename opcodes, no learning of
  encode/flatten) — the strongest non-neural baseline and the bridge between the tasks.

## T2 — Opcode / handler meaning (`ml/tasks/t2_opcode/`)

Classify each permuted opcode (physical byte) to its **semantic** operation from behavioral signatures —
stack/local effects, operand patterns, neighbor context, state transitions. This directly undoes the
opcode-remap + handler-duplication pass. Models: Random Forest / SVM → sequence → GNN. Metrics:
accuracy/precision/recall/F1 + confusion matrix over semantic-op classes.

**Classical features** — one vector per `(build, byte)`, ≈ 90 dimensions, aggregated over all executions
of the byte in the build:

| Feature group | Concretely |
|---------------|------------|
| **G1 frequency / position** | share of all executed steps; share of distinct instruction sites; mean and std of relative position inside the function body; fraction of executions at depth > 0 |
| **G2 stack/local-effect summary** | mean, min, max of `Δsp`; histogram of (pops, pushes) pairs; fraction of executions that change exactly one local; fraction where the pushed value equals a local; fraction pushing a bool |
| **G3 operand statistics** | instruction length; number of distinct raw operands; min / max / mean / std of the raw operand; fraction of executions with taken control transfer; mean absolute jump distance; fraction with depth change |
| **G4 neighbor context (n-grams)** | the byte's predecessor and successor steps are mapped to 8 coarse behavior classes (push, pop, binary-op, unary-op, store, branch-taken, branch-fallthrough, call/ret); features = the 8 + 8 unigram shares and the 20 most frequent (pred, succ) bigram shares |
| **G5 arithmetic probes** | per probe, the fraction of executions for which it holds (13 binary + 2 unary indicators) |

"Opcode histogram" here means the histogram over *behavior classes*, never over raw byte values (which are
meaningless across builds). Feature importances (RF/XGBoost gain, plus permutation importance on val) are
reported per group.

**Sequence models.** For each `(build, byte)` sample up to 32 occurrences uniformly at random; for each
take the ±8-step context (17 steps); embed each step from its behavior vector plus an "is the target byte"
flag; encode (1D-CNN / BiGRU / Transformer); pool the target positions; average the logits over the 32
contexts.

**Baselines:** majority class; uniform random; **frequency-rank matching** (the classic
substitution-cipher attack: sort the build's bytes by execution frequency and assign the semantic ops in
the order of their training-set frequency) — the baseline a non-ML attacker would try first.

**Reported granularity:** per-byte macro-F1 (primary), execution-weighted accuracy (how much of the
*trace* is correctly renamed), and **build-level exact recovery** (fraction of builds whose entire decode
table is correct).

## T3 — Dummy-code detection (`ml/tasks/t3_dummy/`)

Per-instruction binary classification: real vs. dummy (labels = `is_dummy` from the junk pass). Undoes the
dummy/junk pass and feeds trace denoising. Models: Random Forest / Isolation Forest → BiLSTM-CRF /
Transformer (context-aware sequence labeling). Metrics: precision/recall/F1 on the dummy class
(class-imbalanced — report PR, not just accuracy).

**Scope.** T3 is evaluated on **executed** instruction sites. `dead_block` junk and the bogus blocks of
opaque predicates never execute, so they never appear in a trace; "never executed in 12 runs" is reported
as a separate coverage statistic, not counted as a model success. Two label variants are reported:
`is_dummy` (junk pass only — primary) and `is_noise` (`origin_uid == null`: junk + opaque guards +
dispatcher — the label a trace denoiser actually needs).

**Classical features** — one vector per instruction site, ≈ 60 dimensions:

| Feature group | Concretely |
|---------------|------------|
| **D1 own behavior** | the site's mean behavior vector; execution count relative to its function's most-executed site |
| **D2 local context** | behavior-class unigrams at offsets −3…+3 (7 × 8 one-hot shares); "next step pops exactly what this step pushed"; "previous step pushed exactly what this step pops" |
| **D3 dataflow summaries** | for a store: fraction of later steps in the same frame that read the written local before it is overwritten (0 ⇒ dead store); for a push: whether the value is consumed by a pop-only instruction; for any site: whether removing its `Δsp` contribution leaves the block stack-balanced |
| **D4 constants** | whether the raw operand also occurs at non-adjacent sites; z-score of the pushed value against the function's other pushed values |

D3 is hand-written program analysis; as with the arithmetic probes, results are reported with and without
it. Isolation Forest is the unsupervised reference (no labels used).

**Sequence models.** Sequence labeling over trace windows of 128 steps (stride 64): BiLSTM-CRF and a
Transformer encoder with a per-step sigmoid head. Step predictions are averaged per instruction site
before scoring, so sites are not weighted by how often they execute.

**Baselines:** all-negative; prevalence-rate random; a **rule baseline** using only D3 ("flag a site if it
is a dead store or a push consumed by a pop-only instruction") — what a classic liveness analysis achieves
without any learning.

## GNN on CFG (`ml/tasks/gnn_cfg/`)

Graph models over the control-flow graph for structure-aware versions of T2/T3 and for **CFG recovery /
deflattening** (recover `cfg_true` from `cfg_observed`). Nodes = basic blocks or instructions, edges =
control flow; node/graph features from the trace. Models: GCN / GraphSAGE / GAT.

**Ablation baked in — two CFG sources:**
- **Supervised upper bound** — CFG taken from the labels sidecar (`cfg_observed`).
- **Attacker-realistic** — CFG reconstructed from the trace alone (observed jumps/targets).

Run both and report the gap; it quantifies how much the attacker loses without oracle structure.

**Concrete formulation.** One graph per `(build, function)`.

- **Trace-recovered CFG:** take the union of the build's 12 traces; block leaders = function entry, every
  observed jump target, every instruction following a control transfer; edges = observed transitions with
  their counts. Only executed code is covered — this is exactly the attacker's handicap.
- **Node features (per block, ≈ 30 dims):** behavior-class histogram of its instructions; block length;
  execution count (log); in/out degree; number of distinct predecessors/successors; mean `Δsp`; whether
  the block ends in a conditional transfer; self-loop flag.
- **Edge features:** transition count (log), forward/backward flag.
- **Task G1 — block role (node classification):** `body` / `dispatcher` / `noise-only` (blocks consisting
  solely of `origin_uid == null` instructions). Labels from `cfg_observed.role` and instruction origins.
- **Task G2 — deflattening (link prediction):** for every ordered pair of `body` blocks `(u, v)` of a
  flattened function, predict whether `cfg_true` has an edge `src_block(u) → src_block(v)`. Decoder: MLP
  over `[h_u, h_v, h_u ⊙ h_v]`. The predicted edge set is the recovered CFG.
- **Structure-aware T2/T3:** the same encoder on an instruction-level graph (nodes = instruction sites,
  edges = observed succession + def-use via stack/locals), with the T2/T3 heads on the nodes. This is the
  graph rung of the ladder for those tasks; it is the lowest-priority item of Phase 4.
- **Baseline for G2:** "observed dynamic succession" — connect `u → v` iff a `body` block `v` is the next
  `body` block executed after `u` in some trace (skipping dispatcher blocks). A dynamic analyst gets this
  without learning; the GNN must beat it on *unexecuted-in-training-inputs* edges to be interesting, and
  the report says so plainly if it does not.

## Hyperparameters and training protocol (ADR-017)

Defaults are starting points sized for this dataset (10⁴–10⁵ samples, 16 training programs); ranges are
the search space. All values live in `ml/configs/*.yaml`, never in code.

### Classical

| Model | Default | Search space |
|-------|---------|--------------|
| Logistic Regression | standardized features, L2, `C=1.0`, `class_weight="balanced"`, `max_iter=2000` | `C ∈ {0.01, 0.1, 1, 10}` |
| Random Forest | `n_estimators=300`, `max_depth=None`, `min_samples_leaf=2`, `max_features="sqrt"`, `class_weight="balanced_subsample"` | `n_estimators ∈ {100, 300, 500}`, `max_depth ∈ {8, 16, None}`, `min_samples_leaf ∈ {1, 2, 5}` |
| XGBoost | `n_estimators=1000` with early stopping (50 rounds, val), `learning_rate=0.05`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`; T3: `scale_pos_weight = neg/pos` | `learning_rate ∈ {0.03, 0.05, 0.1}`, `max_depth ∈ {4, 6, 8}`, `min_child_weight ∈ {1, 5}` |
| Isolation Forest (T3) | `n_estimators=200`, `contamination` = training dummy rate | — |

Selection: full grid on the validation programs (never k-fold over samples); the chosen setting is refit
on train only and evaluated once on test.

### Sequence (T2, T3)

| Item | Default | Search space |
|------|---------|--------------|
| Step embedding | behavior vector → Linear → `d_model` | — |
| `d_model` | 128 | {64, 128, 256} |
| 1D-CNN | 3 conv blocks, kernels 3/5/7, 128 channels, ReLU, global max-pool | 2–4 blocks |
| BiGRU / BiLSTM | 2 layers, hidden 128 per direction, dropout 0.2 | hidden {64, 128, 256} |
| Transformer encoder | 4 layers, 4 heads, FFN 512, dropout 0.1, learned positions | layers {2, 4, 6} |
| Window | T2: 17 steps × 32 contexts; T3: 128 steps, stride 64 | T3 window {64, 128, 256} |
| Optimizer | AdamW, lr 3e-4, weight decay 0.01, gradient clip 1.0 | lr {1e-4, 3e-4, 1e-3} |
| Schedule | linear warmup 500 steps, then cosine decay | — |
| Batch size | 64 | {32, 64, 128} |
| Epochs | ≤ 50, early stopping patience 5 on val (T2: macro-F1; T3: PR-AUC) | — |
| Loss | T2: cross-entropy with inverse-frequency class weights; T3: BCE with `pos_weight = neg/pos` | T3 focal loss γ=2 as alternative |

Approximate sizes: 0.3–1.5 M parameters.

### Seq2seq (T1)

| Item | Default | Search space |
|------|---------|--------------|
| Transformer | 3 encoder + 3 decoder layers, `d_model` 256, 4 heads, FFN 1024, dropout 0.1 | layers {2, 3, 4}; `d_model` {128, 256} |
| BiLSTM + attention | embedding 128, 2-layer BiLSTM encoder (256/direction), 2-layer LSTM decoder (512), Bahdanau attention, copy head | hidden {128, 256} |
| Source / target length | 64 steps / ≤ 160 tokens | source {32, 64, 128} |
| Optimizer | AdamW, lr 5e-4, weight decay 0.01, warmup 2000 steps, inverse-sqrt decay, clip 1.0 | lr {3e-4, 5e-4, 1e-3} |
| Regularization | label smoothing 0.1 | {0, 0.1} |
| Batch size | 32 windows | {16, 32, 64} |
| Epochs | ≤ 60, early stopping patience 6 on val token edit distance | — |
| Decoding | greedy (val), beam 4 (test), max length 1.5 × source steps | beam {1, 4} |

Approximate sizes: 6–8 M parameters (Transformer), 5 M (BiLSTM).

### GNN

| Item | Default | Search space |
|------|---------|--------------|
| Architecture | GraphSAGE (mean), 3 layers, hidden 64, ReLU, dropout 0.3, residual connections | GCN / GAT (4 heads); layers {2, 3, 4}; hidden {32, 64, 128} |
| Readout (graph-level) | mean ‖ max pooling | — |
| Optimizer | Adam, lr 1e-3, weight decay 5e-4 | lr {5e-4, 1e-3, 5e-3} |
| Batch size | 32 graphs | — |
| Epochs | ≤ 200, early stopping patience 20 on val (G1: macro-F1; G2: edge F1) | — |
| Link-prediction negatives (G2) | all non-edges among `body` blocks (graphs are small) | — |

### Protocol common to all neural models

- **Seeds:** every configuration is trained with 3 seeds (0, 1, 2); the report gives mean ± std.
  Python, NumPy and PyTorch seeds are set; `torch.use_deterministic_algorithms(True)` on CPU runs.
- **Search budget:** at most 20 random-search trials per (task, architecture), run **once on the `full`
  config** using val; the selected hyperparameters are then frozen and reused for every other config and
  for LOFO. This keeps the ablation from being confounded by per-config tuning.
- **Test discipline:** test programs are scored exactly once per frozen configuration; no decision is ever
  made on test numbers.
- **Normalization:** feature scalers and vocabularies are fit on train programs only.
- **Two training regimes for the ablation:** *matched* (train and test on the same config — measures the
  intrinsic difficulty of a pass combination) for classical models and the best T2/T3 sequence model;
  *generalist* (one model trained on all configs, evaluated per config — the attacker does not know the
  config) for T1 and the GNN, where per-config training would multiply the cost by 16.

### Compute budget (planning estimates, to be replaced by measured wall-clock in the report)

| Workload | Runs | Hardware | Estimate |
|----------|------|----------|----------|
| Feature extraction over the full dataset | 1 (cached to Parquet) | laptop CPU | 10–20 min |
| Classical models, all tasks × configs + LOFO | hundreds of fits | laptop CPU | < 1 h total |
| T2/T3 sequence models (3 archs × 3 seeds on `full`; best arch × matched configs × 3 seeds; LOFO) | ≈ 80 | one 16 GB GPU (T4 class) | ≈ 10 min each → ≈ 13 GPU-h |
| T1 seq2seq (2 archs × 3 seeds + search) | ≈ 10–12 | one 16 GB GPU | 1–2 h each → ≈ 12–20 GPU-h |
| GNN (G1, G2 × 2 CFG sources × 3 seeds) | ≈ 12–24 | CPU or GPU | minutes each → < 2 h |
| **Total** | | | **≈ 30–40 GPU-hours**, 8 GB RAM for data loading |

This fits a free-tier notebook GPU quota or a few evenings on a university GPU; nothing requires more
than one GPU. Smoke runs of every model finish on a laptop CPU in under two minutes each.

## Shared infrastructure (`ml/models/`, `ml/` loaders)

- A trace/label loader that enforces the by-function splits (asserts no function crosses splits) and the
  `VISIBLE_FIELDS` whitelist from [04](04_trace-and-dataset.md).
- A behavior-vector module (the table above) with an on-disk cache keyed by the manifest's
  `content_sha256`, shared by all models.
- A feature module (G1–G5, D1–D4, CFG stats) shared by the classical models.
- Tokenization + vocab for the T1 target side (mnemonics, operand tokens, structural tokens).
- A graph builder (trace/labels → PyG `Data`) for the GNN, with a `--cfg-source {labels,trace}` switch.
- `--device` flag (CPU default; GPU for heavy models); fixed seeds; config-logged runs.
- Every run writes `runs/<task>/<model>/<config>/<seed>/{config.yaml, metrics.json, predictions.parquet}`;
  `ml/eval/` builds every table and figure from these files only.

## Why these models

They follow the earlier SVM study's catalogue of AI touchpoints, narrowed to what this VM and these passes make
answerable with ground truth: opcode mapping (T2), trace denoising (T3), trace→IR translation (T1), and
CFG reconstruction (GNN). The classical rung gives honest baselines; the ladder shows what extra structure
each model class buys — which is exactly the evidence the follow-up defence work will try to erase.

## Done when

Per task (see [08_roadmap.md](08_roadmap.md) Phase 4 gate for the build order):

1. The classical baseline runs on the smoke subset, beats majority-class/random baselines, and reports the
   metrics listed in [06_evaluation.md](06_evaluation.md).
2. At least one sequence model runs on the full dataset and reports the same metrics.
3. For T2 and T3: the per-pass ablation (T1 vs. T2, pass-by-pass) is runnable.
4. For the GNN: both CFG sources (labels sidecar and trace-recovered) are implemented and the gap is
   reported.
5. All models respect the by-function splits (assert at load time). Seeds are fixed and logged.
6. Each task's non-ML baselines (frequency-rank for T2, the dataflow rule for T3, the T2+T3 pipeline for
   T1, dynamic succession for G2) are implemented and reported next to the models.
7. Results are compared against the pre-registered targets in [06_evaluation.md](06_evaluation.md) and
   any shortfall is discussed rather than tuned away on test data.
