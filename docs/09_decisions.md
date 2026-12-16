# 09 — Decision log (ADR-style)

Every material decision: date, choice, rationale, alternatives. **Append** new entries; do not rewrite
history. When plan and code diverge, record the reason here.

**Template for new entries:**
```
### ADR-NNN — <short title>
**Date:** YYYY-MM-DD · **Status:** accepted | superseded | deferred
**Decision:** <what was decided>
**Rationale:** <why>
**Alternatives:** <what was considered and rejected>
```

---

### ADR-001 — Slim-VM basis: a compact, self-contained VM
**Date:** 2026-11-15 · **Status:** accepted (user-chosen)
**Decision:** Build `minivm` as a small int/bool/control-flow/call VM with its own encoding, opcode
numbering, and dispatch, in its own Go module. It reuses parts of the author's earlier, private VM code
base (not part of this repository); it is self-contained and shares no encoding with it.
**Rationale:** Small, fully controllable, and every pass is labellable.
**Alternatives:** (a) a general-purpose VM — too large; (b) an independent rewrite from scratch — slower.
Rejected.

### ADR-002 — VM scope: int/bool + control flow + calls
**Date:** 2026-11-15 · **Status:** accepted (user-chosen)
**Decision:** Support int, bool, arithmetic, comparisons, not/and/or, locals, if/else, loops, calls+return.
No slices/maps/structs/float/string.
**Rationale:** A 27-operation core, fully controllable, yet rich enough for real algorithms (gcd,
CRC, PRNG, FSMs). The lowering `validateParamType` enforces the gate by construction.
**Alternatives:** +integer arrays (richer targets, more opcodes) — deferred; integer-only without
loops/calls — too small for meaningful ML. Rejected.

### ADR-003 — ML scope: all 3 tasks + GNN on CFG
**Date:** 2026-11-15 · **Status:** accepted (user-chosen)
**Decision:** Trace→IR (T1), opcode/handler meaning (T2), dummy detection (T3), plus a GNN on the CFG;
classical → sequence → graph ladder per task.
**Rationale:** The most ambitious scope the user chose; sequenced (see `08_roadmap.md`) so partial
completion is still defensible.
**Alternatives:** classification-only (T2+T3) lower risk — rejected in favor of the fuller study.

### ADR-004 — Report: English, LaTeX (latexmk + BibTeX)
**Date:** 2026-11-15 · **Status:** accepted (user-chosen)
**Decision:** English LaTeX report, structure echoing the earlier SVM study.
**Rationale:** Consistency with the earlier SVM study; appropriate for a research audience.

### ADR-005 — First deliverable: structured docs + project rules
**Date:** 2026-11-15 · **Status:** accepted (user-chosen)
**Decision:** Before any code, persist the plan as `docs/00–09` + project rules for each sub-project.
**Rationale:** Makes the repo self-describing for readers and future contributors, and encodes the guardrails
(self-contained VM, no-raw-LLM, leakage-safe, reproducibility) as enforced project rules.

---

## Resolved open questions (settled by the recommended option, per the user's instruction)

### ADR-006 — GNN CFG source: run both as an ablation
**Date:** 2026-11-15 · **Status:** accepted (recommended)
**Decision:** Evaluate the GNN with CFG from the labels sidecar (supervised upper bound) **and** CFG
recovered from the trace alone (attacker-realistic); report the gap.
**Rationale:** The gap is itself a result — it quantifies how much oracle structure is worth — and it costs
little once both paths exist.

### ADR-007 — Compute: local-CPU-first with a GPU escape hatch
**Date:** 2026-11-15 · **Status:** accepted (recommended)
**Decision:** Core path CPU-runnable (classical + smoke tests on a laptop); heavy sequence/seq2seq/GNN
training selects a GPU (Colab / university cluster) via a `--device` flag. No hard GPU dependency.
**Rationale:** Keeps the project runnable anywhere and reproducible; defers the compute-budget question
without blocking progress. **Open:** confirm a reachable GPU before committing to the heaviest models.

### ADR-008 — ML stack: Python 3.11+, scikit-learn/XGBoost, PyTorch, PyTorch Geometric
**Date:** 2026-11-15 · **Status:** accepted (recommended)
**Decision:** scikit-learn + XGBoost (classical), PyTorch (sequence/seq2seq), PyTorch Geometric (GNN);
matplotlib for figures; Go stays the VM/trace language.
**Rationale:** Standard, well-supported, CPU-and-GPU capable; PyG is the natural fit for the CFG GNN.

### ADR-009 — Bytecode-encryption pass: optional / stretch
**Date:** 2026-11-15 · **Status:** accepted (recommended)
**Decision:** Keep the blob-encryption pass optional; the other passes already yield rich T2 labels.
**Rationale:** Its main value is the SVM comparison (rolling-XOR analogue); not needed for the core study.

### ADR-010 — Hard guardrail: no raw-LLM deobfuscation
**Date:** 2026-11-15 · **Status:** accepted (recommended)
**Decision:** The attack is trained ML models over traces/labels; pasting traces into a chat LLM is not a
method here (only, at most, related-work discussion).
**Rationale:** It is the scientific core of the project and keeps results measurable and reproducible.
Recorded as a hard rule of the ML project.

---

## Second review pass — corrections and resolved open questions

Entries ADR-011 to ADR-020 were added in the detailed documentation review (before any code). They
correct one factual error, pin details the earlier entries left open, and resolve the remaining open
questions. None of them changes ADR-001 to ADR-010.

### ADR-011 — Withdrawn
**Date:** 2026-11-15 · **Status:** withdrawn
**Decision:** Concerned private code outside this repository; superseded by ADR-012.

### ADR-012 — ISA pinned: 27 mnemonics, canonical bytes, constant pool, module blob
**Date:** 2026-11-15 · **Status:** accepted (recommended)
**Decision:** The 27 semantic ops, their `VM_*` mnemonics, operand layouts and canonical (T1) wire bytes
are fixed as tabulated in `02_minivm-core.md`. Constants stay in a per-function **constant pool**;
`VM_IMM` carries a **U24 pool index**, not an inline value. The module is one self-describing blob
(magic `"MV1\0"`, version, flags, ISA hash, 256-byte decode table, function table, constant pool, optional
encryption block, code) as specified in `01_architecture.md`. The decode table is present in every build,
including T1. Byte offsets in labels and traces are function-relative.
**Rationale:** "~27" and "e.g. `VM_IMM, VM_LDL, …`" were not implementable as written. Keeping the pool is
required because `int64` constants (LCG multipliers) do not fit an inline operand; the previous wording
"U24 immediates" mislabelled what is an index operand. A mandatory decode table gives the runtime a single code path and makes T1
and T2 builds structurally identical. Canonical bytes are non-sequential, start at `0x52`, and leave gaps,
satisfying the IP rule.
**Alternatives:** Inline 64-bit immediates (simpler traces, but a new encoding path and 9-byte
instructions); decode table only when `permute` is on (two runtime paths to test). Rejected.

### ADR-013 — Tracer semantics: pre-execution snapshot, every instruction, function-relative `ip`
**Date:** 2026-11-15 · **Status:** accepted (recommended)
**Decision:** `minivm` calls `OnStep` **before** executing an instruction, for every instruction including
`VM_BACK`/`VM_STOP`. Trace records carry attacker-visible fields (`ip`, `phys_op`, raw operand bytes,
`sp`, `stack`, `locals`, `depth`) and clearly separated label fields (`sem_op`, decoded `args`, `imm`,
`fn`). Values are plain JSON numbers/booleans. Files are gzip-compressed JSONL. `--max-steps` (50,000) is
a hard generation error, never a truncation.
**Rationale:** A post-execution hook that skips `Ret`/`Halt` and emits callee steps before
the caller's `Call` step would be acceptable for debugging but wrong for sequence models (events out of
order, instructions missing). Pre-execution records make an instruction's effect a simple difference between
consecutive records. Separating visible from label fields is what keeps the attacker model honest; raw
operand bytes are exposed instead of decoded operands because decoding presupposes knowing the ISA.
**Alternatives:** A post-execution hook with `Ret` patched in afterwards (keeps post-order call nesting);
emit two files (inputs / labels) per run (cleaner separation, doubles file count — the whitelist + test
achieves the same). Rejected.

### ADR-014 — Corpus: 24 programs in 8 behavior families
**Date:** 2026-11-15 · **Status:** accepted (recommended)
**Decision:** The corpus is 24 programs, 3 in each of 8 families (recursion, convergence loops, modular
arithmetic, decimal digits, binary digits, divisor search, mixing/checksum, state machines/branch chains),
listed with their purpose in `04_trace-and-dataset.md`. All 12 originally planned functions are kept
(`factorial` → `factorial_rec`, `crc8-ish` → `crc8_arith`); 12 are added. Each program has exactly 12
fixed input vectors. Corpus language rules (no bitwise ops, no `switch`, eager `&&`/`||`, no shared or
duplicated helpers across programs, ≤ 1,500 T1 steps per input) are part of the decision.
**Rationale:** Twelve programs with by-function splits leave two test programs, so any headline number is
decided by one program. Twenty-four programs cost a few hundred lines of simple Go, stay hand-auditable,
allow a 16/4/4 split and an 8-fold leave-one-family-out protocol. Families make the corpus's coverage
explicit and give the split something principled to stratify on. Nothing was removed: each original
function exercises a distinct pattern.
**Alternatives:** Keep 12 (less work, statistically fragile); a random program generator producing
hundreds of programs (best statistics, but a substantial new component whose output distribution would
itself need justification — noted as future work for the follow-up defence work); adding integer arrays to enable sorting
/ sieve programs (changes ADR-002, rejected).

### ADR-015 — Fixed split assignment (16/4/4) plus leave-one-family-out
**Date:** 2026-11-15 · **Status:** accepted (recommended)
**Decision:** Train = `factorial_rec, ackermann, fib_iter, collatz_len, gcd, pow_by_squaring, sum_digits,
reverse_digits, popcount, bit_length, is_prime, count_divisors, lcg_prng, fletcher16, traffic_fsm,
tri_classify`. Val = `isqrt_newton, digital_root, largest_prime_factor, seq_detect_fsm`. Test = `fib_rec,
mulmod_peasant, bit_reverse8, crc8_arith`. The split unit is the program (entry function + private
helpers). In addition, classical models and the best sequence model per task are evaluated with 8-fold
leave-one-family-out cross-validation.
**Rationale:** Stratified by family (2 train + 1 held-out each), with the held-out member being the
structurally newest of its family, so the test score is neither flattered by near-clones nor dominated by
one behavior. A fixed, documented list is more reproducible and more defensible than a seeded shuffle of
24 items, where an unlucky draw could put all recursion in test. LOFO supplies the variance estimate that
four test programs cannot.
**Alternatives:** Seeded random 16/4/4 (reproducible but arbitrary); k-fold over programs only, no fixed
test set (no single headline number; expensive for neural models); 18/3/3. Rejected.

### ADR-016 — Dataset grid, seed derivation, and manifest schema
**Date:** 2026-11-15 · **Status:** accepted (recommended)
**Decision:** Core grid = `plain` + 15 obfuscated configs (5 singles, the 4-step cumulative chain, 4
`P`-anchored pairs, 2 further `J`-anchored pairs); 5 seed indices per obfuscated config; 12 inputs per
program → 1,824 builds, 21,888 traces. `master_seed = 20261115`; `build_seed` derives from (master seed,
program, seed index) and **not** from the config; each pass draws from its own RNG stream derived from
(build seed, pass name). Default pass parameters are those in `03_obfuscation-layer.md`.
`dataset/manifest.json` follows schema `minivm-dataset/1` in `04_trace-and-dataset.md`: generator
identity, seeds, corpus, configs with parameters, splits, measured counts/statistics, an equivalence
record, and a `content_sha256`; it contains no timestamps or host paths. Labels and the module blob are
stored once per build, traces once per run.
**Rationale:** T2 is only defined with `permute` on and T3 only with `junk` on, so a single cumulative
chain cannot ablate them; anchored pairs can. Config-independent seeds plus per-pass streams make two
configs with the same seed index differ only by the added pass, turning the ablation into a paired
comparison. A timestamp-free manifest makes "byte-for-byte reproducible" checkable with one hash.
**Alternatives:** Full 2^5 power set of passes (32 configs — more data than questions); leave-one-out
configs in the core grid (kept optional); more seeds from the start (kept as a documented knob).

### ADR-017 — Model hyperparameter defaults and training protocol
**Date:** 2026-11-15 · **Status:** accepted (recommended)
**Decision:** Defaults and search spaces as tabulated in `05_ml-attacks.md` (e.g. RF 300 trees; XGBoost
lr 0.05 / depth 6 with early stopping; sequence encoders `d_model` 128, AdamW 3e-4, batch 64, ≤ 50
epochs with patience 5; seq2seq 3+3 layers `d_model` 256, lr 5e-4, label smoothing 0.1; GraphSAGE 3×64,
Adam 1e-3). Protocol: 3 training seeds; ≤ 20 random-search trials per (task, architecture), tuned once on
config `full` using val and then frozen for all configs and LOFO; scalers/vocabularies fit on train only;
test scored once. Matched per-config training for classical and the best T2/T3 sequence model; one
generalist model across configs for T1 and the GNN. All models consume a shared, permutation-invariant
*behavior vector* per step instead of raw opcode bytes.
**Rationale:** Small models suit a dataset of 10⁴–10⁵ samples from 16 training programs and keep the total
at ≈ 30–40 GPU-hours. Freezing hyperparameters across configs prevents the ablation from measuring tuning
effort instead of pass strength. Raw byte values are meaningless across builds because the permutation is
redrawn per build, so a behavior-based representation is a correctness requirement, not an optimization.
**Alternatives:** Per-config tuning (confounds the ablation, 16× cost); large pretrained code models
(out of scale for the data, and close to the excluded LLM route); byte-identity embeddings (cannot
generalize across builds).

### ADR-018 — Pre-registered success targets and statistical protocol
**Date:** 2026-11-15 · **Status:** accepted (recommended)
**Decision:** The targets in `06_evaluation.md` are fixed before training (T2 macro-F1 ≥ 0.90 on `P` and
≥ 0.75 on `full`; T3 dummy-F1 ≥ 0.85 on `J` and ≥ 0.70 on `full`; T1 edit similarity ≥ 0.80 / ≥ 0.55;
GNN block-role macro-F1 ≥ 0.85 / 0.75 and deflattening edge-F1 ≥ 0.70 / 0.50), each with a non-ML analyst
baseline that must also be beaten. Reporting uses mean ± std over 3 seeds, bootstrap CIs over builds
within test programs, per-program companion tables, and LOFO.
**Rationale:** "Beats majority class" is not a success criterion a reader can evaluate. Stating
moderate thresholds in advance, plus analyst baselines (frequency-rank matching, a liveness rule, dynamic
succession), separates "ML adds something" from "the task was easy". Because the project's purpose is to
rank passes for the follow-up defence work, a missed target is a reportable result rather than a failure.
**Alternatives:** No numeric targets (unfalsifiable); aggressive targets (invite tuning on test).

### ADR-019 — Phase 7 has no separate document until it starts
**Date:** 2026-11-15 · **Status:** accepted (recommended)
**Decision:** Phase 7 (SVM cross-VM control) is specified in `08_roadmap.md` only: T2 only, same pipeline
retrained on SVM data, entry criteria, a one-week time box, and its deliverable. A dedicated
`docs/10_cross-vm-svm.md` is created only if the phase is actually started.
**Rationale:** The phase is optional and its design depends on Phase 4 outcomes; a detailed document now
would be speculative and would have to be rewritten. Fixing scope and entry criteria is enough to prevent
it from expanding or from being started too early.
**Alternatives:** Write the full phase doc now (speculative); drop Phase 7 entirely (loses the one
experiment that addresses the single-VM threat to validity).

### ADR-020 — Label provenance fields and task units
**Date:** 2026-11-15 · **Status:** accepted (recommended)
**Decision:** Every instruction in `labels.json` carries `origin` (`orig|junk|opaque|flatten|encode`) and
`origin_uid`; each function carries `ir_true` (the unobfuscated instruction list). Derived labels:
`is_noise = (origin_uid == null)`; the T1 target of a trace window is the `ir_true` sequence of its
non-noise steps. Task units: T2 = `(build, physical byte)`; T3 = executed instruction site, with
`is_dummy` primary and `is_noise` secondary; T1 = 64-step trace window; GNN = `(build, function)` graph.
Never-executed dead code is excluded from T3 and reported as coverage. Junk may only use ops that the
original code of the module also uses.
**Rationale:** The earlier schema could say *that* an instruction was dummy but not *what an obfuscated
instruction corresponds to*, which T1 and trace denoising need. Explicit units remove ambiguity about what
"accuracy" counts. The op-identity rule closes a leak found during review (`VM_COPY`/`VM_STOP` are never
emitted by the lowering, so junk using them would be detectable for free).
**Alternatives:** Whole-trace T1 targets (sequences of thousands of tokens, too few training pairs);
counting never-executed junk as detected (inflates T3).

### ADR-021 — Trace field names follow the Go tracer (`type`/`op`), not the planned `ev`/`phys_op`
**Date:** 2026-11-15 · **Status:** accepted
**Decision:** The on-disk trace format is whatever `minivm/runtime/jsontrace.go` emits: event kind in
`type` (`step|call|return|error`), physical opcode byte in `op`, scalar `result`, no `t` counter, no
`end` line, and `sp` only in lite mode (untruncated stack depth). The ML loader (`ml/data/loader.py`)
parses this format and keeps the same key names in parsed events; a missing `sp` is `len(stack)`. The
mock generator (`ml/tests/mockgen.py`) emits the same format. The planned spelling in
[04](04_trace-and-dataset.md) (`ev`, `phys_op`, `ret`, `t`, `end`) is superseded; the loader still
accepts `ev`/`phys_op`/`ret` on read. Visibility is unchanged: `fn` and step-level decoded `args` are
labels and are dropped by the `VISIBLE_FIELDS` whitelist; `sem_op`/`imm` are no longer in the trace at
all (they live in `labels.json`, joined by `(fid, ip)`).
**Rationale:** The tracer was implemented before the loader met real data, and the two disagreed. Aligning
the reader and the mock to the writer is the smaller change, keeps the generated dataset valid, and makes
the tests exercise the real format.
**Alternatives:** Rename the Go fields to match the plan (regenerates the dataset, changes
`content_sha256`); keep an alias layer with the old names as canonical (tests would keep exercising a
format nothing emits).

### ADR-022 — Junk pass minimum-groups fallback for small functions
**Date:** 2026-11-16 · **Status:** accepted
**Decision:** After the density-driven junk insertion loop, if fewer than `minGroupsPerFunction` (2) dummy
groups were produced and the original code uses both `VM_IMM` and `VM_STL`, the junk pass force-inserts
`dead_store` groups at random positions until the minimum is reached. The op-identity constraint is still
respected: `VM_IMM` and `VM_STL` are only used when they appear in the original code. Functions whose
original code lacks these ops (extremely rare for int-computing functions) are left without junk rather
than introducing ops that would be trivially detectable.
**Rationale:** Very small or short-looping functions (e.g., the former `abs_diff`) can go through the
entire instruction list with no insertion at density 0.30, leaving T3 with zero positive samples for those
functions. The fallback guarantees every function contributes to the T3 task without weakening the
op-identity constraint.
**Alternatives:** (a) Raise the density globally — inflates code for larger functions and changes the
obfuscation profile; (b) per-function density scaling — complex and still probabilistic; (c) accept zero
junk for some functions — makes T3 evaluation on those functions vacuous.

### ADR-023 — Six additional obfuscation passes (L, S, H-enhancement, N, T, B)
**Date:** 2026-11-19 · **Status:** accepted
**Decision:** Extend the obfuscation layer from 5 passes to 11 by adding: Local-Slot Shuffle (L) —
permutes non-parameter local slot indices; Instruction Substitution (S) — replaces arithmetic/comparison
ops with equivalent multi-instruction sequences; Handler Duplication enhancement (H on P) — adds
context-sensitive aliasing and configurable dup params; Stack Noise / Spill-Fill (N) — inserts genuine
spill-fill pairs that create short-range liveness; Code Transposition (T) — shuffles basic block order
while preserving control flow; Bogus Loop Injection (B) — inserts executing loops with 3–6 iterations.
Pipeline order: L → J → B → N → O → S → T → F → E → P. All new passes respect the op-identity
constraint (only use opcodes present in original code) and emit ground-truth labels.
**Rationale:** The original 5 passes covered IR-level and encoding-level obfuscation but lacked
data-flow noise (N), structural reordering (T, L), semantic substitution (S), and control-flow
obfuscation beyond flattening (B). These are well-established techniques in the VM obfuscation
literature and directly expand the attack surface the ML models must handle.
**Alternatives:** (a) MBA (Mixed Boolean-Arithmetic) — requires bitwise ops not in the ISA, deferred;
(b) Dynamic Dispatch Rotation — too complex, requires runtime changes; (c) Correlated Opaque Predicates
— only if needed, not pursued; (d) Self-Modifying Bytecode — deferred to future work, explicitly noted.

### ADR-024 — Config grid expansion from 16 to 28 configs
**Date:** 2026-11-19 · **Status:** accepted
**Decision:** Expand the dataset grid from 16 configs (plain + 15 obfuscated) to 28 configs
(plain + 27 obfuscated): add 5 new singles, 3 P-anchored pairs for T2, 3 J-anchored pairs for T3
(including bogus and noise combinations), and `full_extended` (all 10 passes). Raise max-steps from
50k to 1M to accommodate recursive functions under heavy obfuscation (fib_rec/full_extended needs ~724k
steps).
**Rationale:** The new passes need ablation data. T2 needs P-anchored pairs with the new passes to
measure their interference with opcode-meaning classification. T3 needs J-anchored pairs with bogus and
noise to measure how different dummy instruction types affect detection difficulty.
`full_extended` is the maximal-obfuscation config for hardness ceiling measurement.
**Alternatives:** Keep 16 configs and only add new singles — misses cross-pass interaction effects.

### ADR-025 — Self-Modifying Bytecode deferred to future work
**Date:** 2026-11-19 · **Status:** deferred
**Decision:** Self-modifying bytecode (runtime instruction rewriting, encrypted code regions decrypted
on demand) is explicitly deferred. It is scientifically interesting but requires substantial runtime
changes (writable code pages, decryption hooks in the dispatch loop) that are out of scope for the
current set of experiments.
**Rationale:** User request to keep this on the roadmap but implement later. All other candidate
techniques either implemented or ruled out (see ADR-023).
**Alternatives:** Implement now — rejected due to scope and time constraints.

### ADR-026 — T1 headline scored on windows that contain original code
**Date:** 2026-12-05 · **Status:** accepted
**Decision:** The T1 headline (edit similarity) is computed only on windows whose target is non-empty.
Metrics over all windows, the share of empty-target windows, and the accuracy on empty windows are
reported alongside, with a separate `0-0` length bucket. Capped windows (`--max-windows-per-run`) are
sampled evenly over each run instead of taking the first k.
**Rationale:** Under opaque predicates and flattening nearly every 64-step window contains no original
instruction (100 % of the test windows of `junk+opaque+flatten` had ≤ 16 signal steps). An empty
prediction scores 1.0 against an empty target, so a model that emits nothing would look strongest on the
hardest configs. Taking the first k windows covered only program prologues.
**Alternatives:** (a) Longer windows for obfuscated configs — cost grows quadratically with attention;
(b) cut windows at signal boundaries — uses label information to place the input window.

### ADR-027 — Binary-search flattening dispatcher; if-chain kept as a measured variant
**Date:** 2026-12-05 · **Status:** accepted
**Decision:** The flattening dispatcher is a binary search over the sorted state IDs
(`LDL state; IMM pivot; TLT; BRF right`, leaves `GOTO block`). The former if-chain remains available via
the config parameter `dispatch_chain` and is evaluated in `flatten@chain` and `full@chain`. A `@variant`
suffix names a parameter variant and leaves the pass set unchanged (`ml.utils.config.config_passes`).
**Rationale:** The if-chain costs O(blocks) per state transition. With the many small blocks opaque
predicates create, `full` traces were ~186× longer than `plain` (median; up to ~790×), which no deployed
protector would accept and which filled T1 windows with dispatcher steps. Binary search, the shape
compilers emit for sparse switches (the ISA has no indirect jump for a jump table), reduces `full` to
~53×. The chain variant is kept because a protector may accept the runtime when it buys protection; the
pair measures that trade-off.
**Alternatives:** (a) Jump table — needs an indirect-jump opcode; (b) keep the chain and document it —
leaves T1 and the GNN, the baselines against flattening, on an unrealistic dispatcher.

### ADR-028 — Grid of 32 configs; full_extended generated without skips
**Date:** 2026-12-05 · **Status:** accepted
**Decision:** Add `junk+opaque+encode` and `junk+flatten+encode` (attribute the constant-encoding
interaction on T3), `flatten@chain` and `full@chain` (ADR-027). `full_extended` keeps the five original
passes at the strength of `full` and lowers bogus (0.08 → 0.02) and noise (0.2 → 0.1). A completeness
gate (`ml.eval.check_complete`) derives every expected (task, model, config, seed) result from the grid.
**Rationale:** At full strength `full_extended` functions exceeded the REL16 jump range and long runs
exceeded the step limit; 311 runs and 18 builds were skipped, concentrated in test programs
(`bit_reverse8`, `crc8_arith`) and with no build at all for `seq_detect_fsm` and `traffic_fsm`. Results on
it compared `full` against a set missing exactly the longest runs. Keeping the original passes at the
strength of `full` keeps the comparison `full` vs `full_extended` about the added passes. Build seeds
do not depend on the config, so adding configs leaves existing builds unchanged.
**Alternatives:** (a) Raise the step limit and add branch islands to the assembler — keeps all densities
but changes the encoding and inflates the data several-fold; (b) lower every density — `full_extended`
would then contain less of the original passes than `full`.

### ADR-029 — GNN block roles scored per executed instruction
**Date:** 2026-12-05 · **Status:** accepted
**Decision:** The GNN headline is the role macro-F1 over executed instructions: each instruction takes
the prediction of the node that contains it and is compared with the role of the true (labels) block it
belongs to. Node-level metrics stay in the run files.
**Rationale:** The two CFG sources cut the same code into different blocks (on `full`, 1,816 label
blocks versus 4,964 trace blocks for the same 20 functions: the trace splits the dispatcher into one
block per search-tree node). Node-level macro-F1 therefore scored different populations, and the
"attacker-realistic" trace CFG (0.93) appeared to beat its own "upper bound" (0.76). Scoring the same
executed instructions against the same truth makes the two comparable.
**Alternatives:** Map trace blocks onto label blocks by overlap — needs a matching rule for partial
overlaps and still weights blocks rather than code.

### ADR-030 — T1 compared across configs only on length-matched windows
**Date:** 2026-12-05 · **Status:** accepted
**Decision:** Across configurations, T1 is compared only on windows with 1–16 original steps
(`<model>@len1-16` entries in the evaluation, at least 100 windows per config). Whole-config T1 scores
are still reported, but only to compare models on the same windows.
**Rationale:** A 64-step window under obfuscation contains few original instructions: 92 % of the
`plain` test windows have 49–64 original steps, while 99–100 % of the windows of `junk+opaque` and every
config with opaque and flatten have 1–16. Whole-config scores therefore compare long targets on `plain`
with short ones on obfuscated configs, and made T1 look easier the more passes were enabled.
**Alternatives:** (a) Windows covering a fixed number of original instructions — the window boundaries
would be placed with label information; (b) longer windows on obfuscated configs — up to ~50× the
length, beyond the attention budget.

### ADR-031 — GNN task G2 (deflattening) by dynamic succession over predicted roles
**Date:** 2026-12-05 · **Status:** accepted
**Decision:** G2 recovers the original CFG edges of flattened functions from the trace CFG of the test
programs: consecutive entries of original-code blocks within one frame form an edge if a dispatcher
block was entered in between. Block roles come from (a) the labels (upper bound), (b) a trained G1 model
(the GNN saves its test predictions), or (c) a non-ML frequency heuristic (blocks entered at least half
as often as the most frequent one are dispatcher). Edges are mapped to original blocks through the
labels for scoring only and compared with `cfg_true` among executed blocks (edge F1, exact recovery).
**Rationale:** Under flattening every original block still executes in its true order, so a dynamic
analyst who knows the block roles reads the original edges off the trace; G2 therefore measures how far
flattening protects once G1 has succeeded, which is what the defender needs to know. A learned
link-prediction head would not see more than the succession it would be trained on.
**Alternatives:** (a) Link prediction with a GNN edge head — planned in docs/05, but the dynamic
succession already carries the full signal; (b) no-role succession — never yields a valid edge, since a
dispatcher block always lies between two original blocks.

### ADR-032 — Attacker capability ladder (step 1 of the attack, Stufe A)
**Date:** 2026-12-06 · **Status:** accepted
**Decision:** Every main result assumes attacker model A1 (the analyst observes ip, opcode byte, operand
bytes, operand stack and locals per VM step). To measure what each part of this view is worth, T2 and T3
are retrained under restricted views (`ml/data/visibility.py`, flag `--visibility`): `L0` handler
sequence (opcode byte + ip), `L1` + operand bytes, `L2` + stack depth, `L3` + stack values and locals
(= A1), and the leave-one-component-out variants `L3-raw`, `L3-stackvals`, `L3-locals`. The mask is
applied to the events before any feature is computed (hidden values become a placeholder that equals only
itself; operand *length* stays visible because it follows from ip deltas). Anchor configs: `permute`,
`full`, `full_extended` (T2) and `junk`, `full`, `full_extended` (T3). The ladder is computed on one
machine with a dataset regenerated for the anchor configs (`dataset_ladder`, same master seed, so the
builds are identical to `dataset_v2`); L3 is recomputed there rather than taken from the main runs,
because XGBoost and float summation differ slightly between the x86 cloud and the ARM workstation
(T2 RF `permute`: 0.904 ± 0.003 locally against 0.907 ± 0.004, within the seed spread).
Results go to `ml/results/capability/<level>/` and are excluded from the main aggregate.
**Addendum (2026-12-06):** the cumulative levels L0–L3 were repeated with the Transformer of T2 and T3
(`scripts/vastai_capability_neural.sh`, one RTX 4090, 72 runs). At L3 they equal the main runs on
`full`/`full_extended`. The Transformer detects dummy code from opcode bytes alone far better than the
random forest (`full`: 0.56 against 0.19), so conclusions about step 1 are drawn against the stronger
of the two models per cell.
**Rationale:** The follow-up defence work has to know which sub-capability of step 1 (recovering the VM-level view from a
native binary) carries the attacks, so it can defend where the value is high and the cost of obtaining it
is low. Leave-one-out complements the cumulative ladder because components can substitute for each other.
**Alternatives:** (a) Mask only feature groups after extraction — would leave derived features (classes,
dataflow) computed from hidden fields; (b) evaluate on the native binary directly — that is Stufe B, the
native pilot, which measures how hard each level is to obtain rather than what it is worth.

### ADR-033 — Native-trace pilot (step 1 of the attack, Stufe B)
**Date:** 2026-12-06 · **Status:** accepted
**Decision:** A pilot measures how much of the VM-level view an analyst recovers from a native
execution trace. `datagen export` writes the module blob, entry and inputs of dataset builds;
`minivm/cmd/nativerun` loads such a build and runs it with the production no-op tracer. The binary is
built for linux/arm64 with `-ldflags="-s -w"` and traced under QEMU user mode (10.0.3, built with
`--enable-plugins`, `native_pilot/qemu/Dockerfile`) with a plugin that records executed translation
blocks and all loads of 1, 2 or 4 bytes (`native_pilot/qemu/vmtrace.c`). The analysis
(`ml/analysis/native_pilot.py`) uses no symbols and no VM knowledge: S1 finds the opcode fetch as the
load site whose byte indexes a table at a constant base and whose addresses advance like an
instruction stream, and segments the trace at its executions; S2 groups opcode bytes by the native
blocks their steps always execute (handler classes); S3 reads ip and opcode byte from the fetch (L0)
and operand bytes from the loads behind it (L1). The VM-level trace of the same run and the labels are
used for scoring only. Scope: the four test programs under `plain`, `permute`, `full`, `full_extended`,
seed 0, inputs 0, 4, 8; `GOMAXPROCS=1`.
**Rationale:** Stufe A says what each part of the view is worth; the pilot says how hard the cheapest
levels are to obtain from the binary, which is where the follow-up defence work has to decide whether to defend step 1.
Recovering the stack (L2/L3) natively is not attempted: values are 8-byte loads and stores inside
16-byte value structs, which needs a data-flow model of the interpreter and belongs to the follow-up defence work.
**Alternatives:** (a) Intel Pin or DynamoRIO — x86 only or heavier to set up on an arm64 workstation;
(b) symbol-assisted analysis — trivial for Go, since even the stripped binary keeps
`minivm/runtime.run` and `(*frame).push/pop/readU24` in its pclntab; it is reported as a fact, not
measured.

### ADR-034 — Mechanism of T2 at capability level L0
**Date:** 2026-12-06 · **Status:** accepted
**Decision:** The observation that T2 reaches 0.93 at L0 on `full` (0.53 on `permute`) is tested as a
hypothesis -- the inserted code, not the original program, makes the operations recognisable -- by
(1) L0 runs on every single pass + `permute` (dataset `dataset_t2pass`, same master seed), (2) the F1
per operation from the saved L0 predictions, and (3) a counterfactual in `ml/analysis/t2_mechanism.py`:
the per-byte features are aggregated over all executions, over executions of original-code
instructions only (label origin `orig`), or over executions of inserted instructions only
(`t2_build_table(..., step_mask=...)`), with a feature-group ablation over three seeds. Labels only
define the experiment; neighbours stay those of the full trace, so the original-only arm is an upper
bound of what remains.
**Result:** opaque predicates (+0.23), flattening (+0.12) and constant encoding (+0.07) carry the
effect; without inserted executions the score falls to the `permute` level (0.50, 0.40 on the common
bytes), inserted executions alone give 0.98; frequency and position (G1) carry most of it (0.30),
neighbour context less (0.11).
**Rationale:** A defender needs the cause, not the correlation: the follow-up defence work can target the frequency
and role signature of the inserted code (randomised templates and proportions) and verify the effect
with the same counterfactual.
**Alternatives:** Filtering inserted steps out of the trace before computing behaviour -- would create
artificial jumps between the remaining steps and change the features of original code as well.

### ADR-035 — Defender-oriented attacker experiments (E1–E8)
**Date:** 2026-12-06 · **Status:** accepted
**Decision:** Eight further attacker experiments, each chosen for the defence question it settles
(plan and results in `docs/11_defender_oriented_experiments.md`): E1 template hold-out (new pass
parameters `opaque_families`, `junk_kinds`, `encode_schemes`, `bogus_templates`; absent = current
behaviour, byte-identical builds), E2 cross-build alignment of k builds, E3 attack chain with
oracle/predicted stage swaps, E4 non-ML analyst heuristics, E5 pass interactions from the existing
32-config results; tier 2: E6 native stack recovery, E7 dose–response of insertion intensity, E8 weaker
attackers (no labels, fewer programs, less trace). E1–E5 go into the report; E6–E8 are measured and
documented, report inclusion is decided afterwards because E6 partly fixes the follow-up threat model.
Each experiment is reviewed by an independent agent before the next starts.
**Rationale:** The existing study answers whether the attacks work. The follow-up defence work needs to know which
lever breaks which link and at what cost: whether template polymorphism helps (E1), whether per-build
diversity backfires (E2), which stage to target (E3), which signals are exploitable without ML (E4),
which pass combinations are counterproductive (E5), whether hiding the stack is meaningful natively
(E6), how protection scales with overhead (E7), and how much rests on the attacker's labelled builds
(E8).
**Alternatives:** More model architectures or seeds — the seed spread is already small and the
model ladder is complete; they would not change a defence decision.

### ADR-036 — E6 feasibility: the operand stack is recoverable natively
**Date:** 2026-12-06 · **Status:** accepted
**Decision:** The QEMU plugin gets two optional arguments, `wide=1` (8-byte loads) and `stores=1`
(stores); the default output is unchanged. `ml/analysis/native_stack.py` recovers, without symbols,
per VM step the stack depth (L2), the typed stack contents, the locals, the call depth and the
call/return events (L3), anchored at the memory cell that holds the VM instruction pointer and robust
to Go stack relocation. Details, numbers and commands: `docs/11_e6_native_stack.md`.
**Result:** exact on 34 runs (16 pilot builds, seed 0, plus `fib_rec/plain`, each on the pilot binary
and on a binary whose per-step tracer copy is removed via `go build -overlay`; 207,390 VM steps):
every recovered field at 1.000, and on the 24 runs that also exist in `dataset_ladder` the recovered
events equal the dataset trace after the loader's visible-field filter. Correction to ADR-033: a VM
value occupies a 24-byte slot (tag word, int word, bool byte), not 16 bytes.
**Rationale:** E6 asks whether "hide the stack from the tracer" is a meaningful defence. It is not on
this VM design: L2/L3 are as cheap to obtain as L0/L1, also after the debug copy is removed, and layout
randomisation would not help because every offset and the slot size are learned per run. The follow-up defence work
has to change the memory representation of the VM state (keyed value masking, encoded stack pointer,
re-encoding on moves between stack and locals); the procedure stays as a regression attack.
**Alternatives:** Treat the capability levels as a property of the tracer only (ADR-032 as is) -- would
overstate the protection that hiding the tracer fields gives.

### ADR-037 — T1 target: jump direction from the label position, spans collapsed
**Date:** 2026-12-06 · **Status:** accepted
**Decision:** The T1 reference IR (`ml/data/windows.py` `t1_target`) is corrected in two places.
(1) Jump targets in `ir_true` are label ids (operand of a `VM_IDLE` marker entry), not signed offsets;
`ir_instr_tokens` read `target >= 0` and therefore emitted `<fwd>` for every jump, including loop back
edges (about a fifth of the static jumps). The direction is now resolved from the label position
(`FuncLabels.jump_forward`). (2) A run of consecutive steps of one original instruction is emitted
once, for substitution spans as already for constant-decode spans (docs/03 target); no T1 config of
the main study contains `subst`, so (2) changes no main result. All T1 results (template pipeline,
Transformer, LSTM, all T1 configs, three seeds) are recomputed on `dataset_v2` with
`scripts/vastai_t1_rerun.sh`; the previous numbers are superseded.
**Found by:** the independent review of E3 (ADR-035), whose all-oracle chain did not reach 1.0.
**Rationale:** With every target jump `<fwd>`, models could score by always emitting `<fwd>` and the
template pipeline, which reads the true direction off the trace, was penalised on every back edge.
The predictions of the earlier runs were not stored, so re-scoring was impossible; the user approved
the cloud rerun (≈ 8–11 $).
**Alternatives:** Re-score with direction tokens merged -- impossible without stored predictions;
keep the old numbers with a caveat -- would leave a known target error in the baseline of the follow-up defence work.
**Outcome (2026-12-07):** Rerun complete (110 runs, `check_complete` green; ≈ 6.5 $ on two RTX 4090
instances; logs in `logs/t1_rerun/`, test predictions of the `all` group stored). Scores moved by at
most about two points (pipeline on `plain` 0.79 → 0.80, Transformer on `full` 0.69 → 0.67, BiLSTM on
`J+O+F+E` 0.75 → 0.76); every qualitative T1 statement of the report and every target verdict stays
unchanged. Flattened configurations are hardly affected because their original jumps are replaced by
the dispatcher.

### ADR-038 — Report frames E6–E8 as an attacker hierarchy; the follow-up defence work defends against all points
**Date:** 2026-12-07 · **Status:** accepted
**Decision:** E6–E8 (native recovery of the VM state, weaker attackers, insertion intensity) enter the
this project's report. The report does not fix a single threat model. It defines an attacker hierarchy
with four axes -- observation (L0–L3; E6 checks that L3 is obtainable natively), knowledge (labelled
builds of the target configuration, A2/A4; weaker: another configuration, unseen templates (E1), no
labels), data (training programs, builds of the target), access to the target (inputs, share of each
run) -- states that the main results are the strongest point of every axis except one (they analyse
each target build alone; E2 and the E8 clustering use several), and measures weaker points one axis at a time (ch4 "The Attacker Hierarchy", ch6 "Attackers Along the
Hierarchy"). Insertion intensity (E7) is reported as the defender's axis (cost vs. protection), not
an attacker axis. ch7 relates defence directions to the axes (matrix, with "targets" for directions
whose weakness is located but not measured) and fixes the evaluation plan of the follow-up defence work: every
defence is measured against the same 3–4 representative analysts (strongest; no labels; scarce data;
L0 only), and a claim of protection holds for the strongest analyst against whom the defence still
works. Tables and macros come from `ml/eval/defender.py` (`e6`, `e7`, `e8`); `check_complete` checks
the E6–E8 result files.
**Rationale:** The user wants the defender preparation of all three experiments in the baseline and
does not want to commit to one threat model yet. A hierarchy keeps every measured point usable: E6
shows that the view of the strongest analyst is obtainable natively (L2/L3 exact on this VM), E8 shows
where weaker ones lose (labels, corpus without inserted code, coverage) and where they do not, and defences that only stop weaker analysts (e.g. a closed protector) can be reported as
such instead of being over- or under-claimed.
**Alternatives:** (a) One fixed threat model (the strongest analyst) with E6–E8 as appendix -- would
discard the information on which defence acts on which capability. (b) Keep E6–E8 out of the report
until the follow-up defence work -- would leave the report's main assumption (A1/L3 from a native binary) unbacked.

### ADR-039 — T2 assumes a hidden decode table (static shortcut stated, not closed)
**Date:** 2026-12-07 · **Status:** accepted
**Decision:** The report states explicitly that every `minivm` module carries its 256-byte decode table
in plain form (ADR-012) — `decode[b]` is the semantic-op index of byte b, every alias of a duplicated op
maps to the same index, and the index order is the same in every build — so an analyst who holds the
protector (assumption A2) reads the opcode assignment, including every alias, from it without a trace. T2 results are scoped to a protected or absent table (ch4 attacker
model, ch7 scope of the ranking, defender implications, threats to validity). The table is not
removed or encrypted in this project.
**Rationale:** The dynamic attacker model excluded static analysis only in general terms; this concrete
shortcut would void every opcode-level result for a static analyst and a reader of ch3 could
find it. Closing it is a defence (key-derived table, threaded handlers without a central table,
encrypted header), i.e. follow-up defence work; changing the module format now would invalidate the dataset hash
and every result for no gain in what T2 measures.
**Alternatives:** Encrypt the header now (ADR-009 stretch pass) -- changes all builds and results;
leave the scope implicit -- misstates what remapping protects against.

### ADR-040 — Uncertainty over programs and builds (E10) and the four reference analysts (E11)
**Date:** 2026-12-07 · **Status:** accepted
**Decision:** (1) Every configuration gets an exact bootstrap interval over its test programs from the
stored per-program values, and the anchor configurations a hierarchical bootstrap over programs and
builds (refit on `dataset_ladder`, predictions kept); pass contrasts are paired. A contrast is claimed
as an effect only when its program interval excludes zero and every program with a defined value
moves the same way. T3 programs without dummy code are dropped, not scored 0. (2) The four analysts
of the follow-up defence work plan are fixed and measured as combinations: R1 strongest (L3, labels, 16 programs,
complete traces), R2 no labels (clustering / label-free rules), R3 scarce data (4 training programs,
one target build on 3 inputs cut to 30 %), R4 L0. Their values on the current protection are the
"before" values of every follow-up defence (docs/11 E10, E11).
**Rationale:** Seed std understates the uncertainty by an order of magnitude where one program carries
the errors; with four programs only a consistent direction is defensible evidence. The follow-up defence work needs
fixed analysts, measured jointly, to compare defences against; the ch7 definitions were not precise
enough to measure ("few programs", "partly observed").
**Alternatives:** Parametric intervals over programs (n = 4 too small); a bootstrap over sites or
bytes (ignores the clustering by program and build); refitting every configuration (needs
`dataset_v2`, not local; the stored per-program values cover the program level).

### ADR-041 — No second VM in this project; SVM deferred to the follow-up defence work
**Date:** 2026-12-07 · **Status:** accepted
**Decision:** Phase 7 (SVM cross-VM control) is not run in this project. The feasibility study
(`docs/12_second_vm_feasibility.md`, prototypes in `svm_spike/`) is kept as the starting point of the
the follow-up defence work, which decides there between a 3-day SVM spike with a hard gate and a second, independently
designed VM. The report corrects the premise of the earlier study (SVM does not permute opcodes per build) and
lists the repairs SVM needs under future work. This project stays Go-only. Outlook (user, 2026-12-07): run the
attack suite against other VM protectors, each with and without the defences developed in the follow-up defence work, to
test whether the defences transfer beyond `minivm`.
**Rationale:** SVM as shipped is not a usable control: unseeded and non-reproducible builds, 30 of 80
obfuscated builds wrong, no per-build opcode permutation, and almost none of the passes studied here;
estimated 10–26 person-days before a baseline exists. A second VM serves the defender question of the
the follow-up defence work (do defences transfer?), so its baseline is built together with the defences.
**Alternatives:** 3-day spike now and a T2(+T3) baseline in this project -- proposed, not chosen by the
user; second Go VM with a register design now -- same cost class, isolates design from language but has
the same author.

### ADR-042 — Label fix: encoded constants inside a substitution keep their provenance
**Date:** 2026-12-07 · **Status:** accepted
**Decision:** The label writer (`minivm/tools/datagen/backend_minivm.go`) gives a decode span that
replaces a constant inserted by the substitution pass the provenance of the instruction that
substitution replaced (`origin_uid`, `src_block`, `subst_id`), and substitution spans list the decode
span instead of the vanished constant. Pinned by `TestSubstEncodeProvenance`. Only labels of configs
with both `subst` and `encode` change (`full_extended`); bytecode, traces and all other labels are
byte-identical (checked on `full` and `full_extended`, 3 programs × 2 seeds). Everything that reads
`is_noise`/`origin_uid` on `full_extended` is recomputed on regenerated datasets (cloud,
`scripts/vastai_labelfix_rerun.sh`): T3 classical and neural, the GNN (generalist, roles use
`is_noise`), deflattening, capability T3 on `full_extended`, transfer T3, E2, E3, E4 and E9. The
regenerated `dataset_v2` has a new manifest hash; runs on other configs keep the old hash, which is
valid because their files are unchanged.
**Found by:** the E9 implementation and its independent review (ADR-035 workflow); effect before the
fix: `ml/results/analysis/label_subst_encode.json`.
**Rationale:** The follow-up defence work builds on these labels; a known label error in the baseline is not acceptable
even though the measured effect is small (original-class F1 on `full_extended` 0.588 → 0.605, ranking
unchanged). The user chose fix-and-rerun over fix-and-document.
**Alternatives:** document only (option B) -- leaves wrong labels in the follow-up defence work baseline.
**Addendum (2026-12-08):** the E3 results committed before this rerun predated ADR-037. They were
written two minutes before the T1 jump-direction fix, and E3 imports the T1 tokenisation. The rerun
therefore also moves E3 on configs without `full_extended`, for example `junk` L3 all-predicted
0.910 → 0.913, and target similarity on `full_extended` goes from 0.973 to 1.000. The sensitivity
run `attack_chain_L3_w128` was not rerun and is marked as pre-fix. Deflattening was rerun with all
three trace GNNs (ADR-043). The GNN and deflattening results are identical to the pre-fix run, apart
from timing and the dataset hash: block roles do not depend on the corrected decode-span
provenance, and training is deterministic. E4 changes in six fields of one rule (`pops`, L2,
`full_extended`; for example flagged-site precision 0.9977 → 0.9974).


### ADR-043 — E9 revision 5: a stronger label-free attacker before the functional-recovery claim
**Date:** 2026-12-08 · **Status:** accepted
**Decision:** E9 is rerun with a strengthened attacker before any result is reported. Five changes,
all label-free:
- removal decided per recognised decode span;
- span repair move on;
- a repair change is accepted only if no observation run diverges earlier than before;
- repair runs to a fixpoint (cap 400 rebuilds), and its rebuild count is reported as attacker cost;
- one budget per pruner stage;
- the repair may also drop the diverging step itself. This was found in a one-build smoke run before
  the full run.
Two cleanliness measures are added: purity (inserted share of the kept sites) and a step-weighted
share. A decision rule for "denies a clean function" vs "raises the cost of separation" is fixed
before the run (docs/11, E9, revision 5). Both the repair arm and the verifying arm are reported.
In addition, `check_complete` now requires all three trace GNNs in `deflatten.json`. The ADR-042
cloud script had used the default `--models graphsage_trace` and dropped GAT/GCN; deflattening was
rerun with all three.
**Found by:** independent review of the revision-4 results (ADR-035 workflow). Clean-correct equalled
the share of builds whose 40-trial repair verified; the pruner never reached its dispatcher stage;
the span move existed but was off.
**Rationale:** The revision-4 headline ("constant encoding denies a clean function") measured a
budget-limited local search, not the protection. The follow-up defence work needs the strongest attacker that is
cheap to build, so that a defence claim is not an artefact of a weak attacker.
**Alternatives:**
- Report revision 4 with every sentence naming its weak attacker. Honest, but it would leave a known
  cheap improvement out of the follow-up defence work baseline.
- Attacker-side constant folding by symbolic evaluation of decode spans. The span decisions are the
  cheap label-free part of that; full folding is left to the follow-up defence work.
**Addendum (2026-12-08, first revision-5 run discarded):** the first full revision-5 run (vast.ai,
168 shards, EXIT 0) ran with the span repair move (b) *off*: `--repair-spans` was a `store_true` flag
whose absent value (False) overwrote the module default `REPAIR_SPANS = True`, and
`scripts/run_e9.sh` does not pass it. `check_complete` caught it (`repair.spans` false in both JSONs).
Change (b) is part of the pre-registered attacker and targets exactly the encode question of the
decision rule, so the run was discarded before analysis (only the last merge-log lines for `junk`, `permute` and `plain` were seen; no result of it is quoted) and E9 is rerun in full:
the flag is now `--repair-spans/--no-repair-spans` with the module default, with a regression test
(`test_cli_keeps_revision5_defaults`). The rerun uses `scripts/vastai_e9.sh` (CPU only, dataset hash
checked) and an optional longest-first shard order (`scripts/e9_order.txt`, scheduling only).

### ADR-044 — E9 revision 6: a repair-budget curve instead of a single cap
**Date:** 2026-12-08 · **Status:** accepted
**Decision:** E9's defence claims are decided on a budget curve of the revision-5 repair arm (caps
400, 800, 1600, 3200 from one run per reconstruction, `ml/analysis/functional_budget.py`), with a
revised decision rule fixed before that run (docs/11, E9, revision 6): "denies up to C" needs at most
half of the base at C = 3200 plus a flat curve; "raises the cost" needs the gap to close with budget;
otherwise "partial, unresolved up to C". Heldout is the headline protocol; degenerate bases (0
rebuilds, clean-correct below 0.10) make the affected clause undefined. Configurations `J+O+F`,
`J+O+F+E` (seeds 1–3; the 400 point must reproduce revision 5 exactly) and `full`, `full_extended`
(seed 1). Every reconstruction is stored. The verifying arm is not rerun and keep-all fallbacks are
not counted as an attacker strength.
**Found by:** independent review of the revision-5 run (ADR-035 workflow), confirmed on the JSONs:
the verifying attacker's clean share equals the verified-repair share on every configuration with
inserted code, and 81–100 % of encode reconstructions either verified or hit the 400 cap.
**Rationale:** With a single cap, "the pass raises the cost" and "the pass denies a clean function"
produce the same symptom (a drop in clean-correct). Only the dependence on the budget separates
them, and the follow-up defence work needs to know which one it is defending with.
**Alternatives:** separate runs per cap (identical results, about four times the compute); a larger
single cap (moves the problem); a stronger pruner for keep-all fallbacks (a different attacker; left
to the follow-up defence work, the fallback result is reported as is).

### ADR-045 — E9 revision 7: the verifying attacker on the budget curve; decision rule tightened
**Date:** 2026-12-08 · **Status:** accepted
**Decision:** The verifying arm is run on a budget curve (repair cap : pruner budget per stage =
400:200, 1600:800, 3200:1600) for `J+O+F` and `J+O+F+E`, seeds 1–3, heldout. The decision rule is
revised (docs/11, E9, revision 7): verdicts per arm and per cleanliness measure; "no effect" is
separated from "partial"; "undefined" when the base is below 0.10 on either split; "denies" also
requires at most 0.10 still cut off at C; per measure the stronger attacker decides.
**Found by:** independent review of revision 6: revision 6 dropped the verifying arm with an
argument that holds for the site share only; by purity the verifying arm is the stronger attacker
and its pruner was cut off on about half the encode reconstructions.
**Rationale:** A defence claim has to hold against the strongest attacker for the measure it is
made on, and must not be a budget artefact. The rule was written with revisions 5 and 6 known; this
is disclosed in docs/11.
**Alternatives:** report the verifying arm's purity at 400 with a budget caveat (leaves the same
question open that revision 6 closed for the repair); give up the purity measure (it is the measure
that does not reward a pass for inserting more code).
**Outcome** (2026-12-09, vast.ai, 80 shards, EXIT 0; the 400:200 point reproduces the revision-5
verifying arm and the repair curve reproduces revision 6 exactly): encode is *measure-dependent*.
By site share the repair arm is the stronger attacker and encode is *partial* (0.610 vs 0.814 test,
0.667 vs 0.912 validation at 3200, nothing cut off). By purity the verifying arm is the stronger
attacker and encode *denies a pure function up to 3200:1600* -- one with at most 5 % inserted code
among the kept sites (0.199 vs 0.567, 0.035 vs 0.711, lower on every program, flat, cut off 0.04 /
0.00). The larger pruner budget removes most cut-offs without changing purity; no keep-all fallback
is cleaned at any budget tried (10 of 101 test fallbacks of `J+O+F+E` still cut off at 3200:1600).
The purity verdict is superseded by revision 8 (ADR-046 outcome): it came from a blind spot of the
pruner. Secondary pairs (repair arm, seed 1):
`full` vs `J+O+F+E` partial (validation only), `full_extended` vs `full` partial, unresolved.

### ADR-046 — E9 revision 8: dead-store elimination as stage 4 of the verifying pruner
**Date:** 2026-12-09 · **Status:** accepted
**Decision:** The verifying attacker gets a fourth, label-free pruner stage: dead stores (a `VM_STL`
to a slot no kept load reads) and dropped values (`VM_DROP`) are removed with the kept steps that
compute the discarded value, found by walking back along the kept steps of the reconstruction, and
accepted only under lockstep (`functional.prune_dead`). It runs after stages 1–3 in the same run
(`functional_budget.py --prune-dse`), so the revision-7 arm is reproduced as an integrity check and
the strengthened arm `verify_dse` decides. Revision-7 rule unchanged, with two clarifications (an
undefined arm cannot be the stronger attacker; "cut off" includes every pruner stage). Purity at
1 % / 10 % and the repair arm counted on verified reconstructions only are reported as sensitivity.
**Found by:** independent review of revision 7 (ADR-035 workflow): the revision-7 "denies" verdict
of encode by purity came from junk statements split by flattening that the trace-based units of the
pruner cannot remove; a label-free dead-store pass removed them in the reviewer's counterfactual.
**Rationale:** Dead-store elimination is a standard compiler clean-up that any analyst applies; a
defence claim that a standard clean-up removes is not a defence claim. Running both arms in one run
keeps the comparison exact.
**Alternatives:** building all pruner units on the reconstruction instead of the trace (the
reviewer's plain variant was mixed: better on `bit_reverse8`, worse on `crc8_arith`); reporting the
revision-7 verdict with a caveat (it would stand on a known attacker weakness).
**Outcome** (2026-12-09, vast.ai, 80 shards, EXIT 0, about 1.00 $; `repair` and `verify` records
identical to revision 7): stage 4 never reached its budget, changes no site-share value, and raises
purity clean-correct at 3200:1600 (`J+O+F` 0.567 → 0.767 test, 0.711 validation unchanged;
`J+O+F+E` 0.199 → 0.461 test, 0.035 → 0.219 validation). `verify_dse` is the stronger attacker by
purity (B(C) 0.739 vs 0.639). Encode is *partial on both measures*: by purity 0.461 vs 0.767 (ratio
0.60) and 0.219 vs 0.711 (0.31), lower on every program, not budget-limited, but above one half on
the test programs; partial also at 1 % and 10 %; by site share unchanged (repair arm, 0.610 vs 0.814,
0.667 vs 0.912; partial also when only verified reconstructions are counted). The revision-7
"denies" is withdrawn. Keep-all fallbacks are still never cleaned. *Correction after the run*
(independent review of revision 8, disclosed in docs/11): selecting the attacker by B(C) can hand
the verdict to the arm that is weaker on X (at 1 % site share the repair arm gives "denies",
`verify_dse` partial); the verdict is now the least favourable to the defender over the defined
arms. At 5 % nothing changes; under the correction encode is partial at 1 %, 5 % and 10 % on both
measures, and none of the three judged pairs denies. A negative unit test for stage 4 was added.
Exploratory diagnostic (seed 1, labels for scoring): after stage 4, the residue of impure verified
encode repairs is mostly decoded control constants (flattening state, opaque operands), read by
inserted control code. Rerun on arm64 it had identical outcomes for 114/160 and 105/160 cloud records
(aggregates within 0.025): retraining is bit-identical only on the same platform (docs/06).


### ADR-047 — Baseline and decision rules left to the follow-up defence work; consistency pass over the report
**Date:** 2026-12-09 · **Status:** accepted
**Decision:** The follow-up defence work evaluates every defence against a fixed baseline: the reference analysts R1–R4
of E11, the two functional attackers of E9 (both cleanliness measures), and the per-pass scores of the
main study. A defence effect counts only under the E10 rule (interval over programs excludes zero and
every program moves the same way); for whole programs the E9 rule in its corrected form applies. Both
rules and the attacker definitions are frozen before the first defence is evaluated. A larger, possibly
generated corpus is the first step of the follow-up defence work, since with four test programs no contrast can be
significant in a sign test and only large, uniform effects pass the E10 rule. The report was checked for consistency with these rules: statements that claimed an
effect of opaque predicates on T2 (one program) were reworded; the pre-registered additional
requirements of the targets (docs/06) are now checked in `tab_targets` (T1 on `full` misses its
requirement: the T2+T3 pipeline scores higher); E10/E11 enter abstract, contributions and summary; the
overhead is labelled as executed VM steps, a proxy for run time. A root `README.md` documents
reproduction and the path for evaluating a new pass; `ml.analysis.reference_analysts` takes the
configurations and the output name as arguments.
**Found by:** independent independent review of the whole line (2026-12-09).
**Rationale:** The follow-up defence work inherits these numbers as its "before" values; they must be stated under the
same rule the follow-up defence work will use, and the reuse path must not depend on knowledge outside the repository.
**Alternatives:** leave the evaluation protocol to the follow-up defence work (risks rules chosen after results, the
problem E9 had to disclose); a single `eval_defence.sh` entry point now (deferred: first tooling task of
the follow-up defence work).

### ADR-048 — E12: a long-context LLM as a comparison attacker (refines ADR-010)
**Date:** 2026-12-16 · **Status:** accepted (user-chosen)
**Decision:** ADR-010 stays for the method of this project: the attacks are trained models. As a single,
clearly labelled exception, experiment E12 (`llm_compare/`, `docs/13_llm_comparison.md`) gives an
untrained long-context LLM (SubQ Savant, up to 4M tokens) the visible fields of execution traces and asks
it to name the opcode bytes, the inserted code and the function. Its answers are scored only against
`labels.json` (T2-style per-byte accuracy and macro-F1 on the four test programs, configurations `full`
and `full_extended`); its stated evidence is never quoted unchecked (the pilot invented evidence once).
E12 is not part of the report and not compared as a method, only as information on what a generally
accessible model achieves. It can be removed as a whole by deleting `llm_compare/` and its doc.
**Rationale:** LLMs are easy to reach for anyone, so a defence has to know how one performs on these
traces; a multi-million-token context lets one request hold several complete traces.
**Alternatives:** keep ADR-010 strict (no measurement of the most accessible attacker); add the LLM as a
method of the study (results not reproducible bit for bit, model not under our control).
