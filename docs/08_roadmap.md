# 08 — Roadmap

Ambition is high (all 3 ML tasks + GNN). The work is sequenced so that at every milestone there is a
**coherent, defensible result** — if time runs out, the project still tells a complete story up to the
last finished milestone.

## Phase sequence

| Phase | Doc | Deliverable | Gate to pass before moving on |
|-------|-----|-------------|-------------------------------|
| **0 — Scaffolding** | *(this file)* | `git init`; `.gitignore`; Go module `minivm`, Python `ml`, LaTeX `report` skeletons; `go.work` | all three build/lint green empty |
| **1 — Slim VM** | [02](02_minivm-core.md) | `isa` + `ir` + assembler + runtime + lowering + stubgen + `minivmc` | `minivmc` compiles the corpus; VM output == native (T1); disasm round-trip ok |
| **2 — Obfuscation** | [03](03_obfuscation-layer.md) | the passes, built one at a time: junk → opaque → flatten → encode → permute → encrypt(opt) | each pass: `T1 == T2`; labels validated |
| **3 — Trace & dataset** | [04](04_trace-and-dataset.md) | JSONL tracer, corpus, `datagen`, by-function splits | dataset builds from a seed; splits verified disjoint |
| **4 — ML attacks** | [05](05_ml-attacks.md) | T2 & T3 (classical+sequence) → T1 (seq2seq) → GNN | each: smoke subset, then full; beats baselines |
| **5 — Evaluation** | [06](06_evaluation.md) | metrics + figures from one entry point | figures regenerate from scratch |
| **6 — Report** | [07](07_report.md) | English LaTeX | `latexmk` clean, all figures present |
| **7 — SVM control (optional)** | *(this file, below)* | same models on the earlier study's SVM traces | not run; deferred to the follow-up defence work (ADR-041, docs/12) |

## Phase 0 checklist (scaffolding)

1. `git init`; `.gitignore` with `dataset/`, `ml/runs/`, `ml/.venv/`, LaTeX build products, `*.bin`.
2. `minivm/go.mod` (`module minivm`, Go ≥ 1.22), empty packages for the layout in
   [01](01_architecture.md), `go vet` + `staticcheck` clean; a CI-style script `scripts/check.sh` that runs
   `go test ./...`.
3. `go.work` at the root including `./minivm`.
4. `ml/pyproject.toml` or `requirements.txt` with **pinned** versions (Python 3.11+, numpy, pandas,
   pyarrow, scikit-learn, xgboost, torch, torch-geometric, matplotlib, pyyaml, pytest); `ruff` + `pytest`
   green on an empty test.
5. `report/main.tex` skeleton with the chapter files of [07](07_report.md); `latexmk` builds an empty PDF.
6. Root `README.md` with the three reproduction commands (build dataset, run eval, build report), even if
   they are stubs.
7. Update the status section of the root `README.md`.

## Time plan (estimates)

The estimates are effort in **working weeks for one full-time person** and are meant for sequencing and
for deciding where to cut; they are not commitments. They sum to ≈ 16 weeks for everything and ≈ 12 weeks
for the must-have path. If the available time is shorter, cut from the bottom of the "then add" list
below — never shorten the gates.

| Phase | Effort | Cumulative | Milestone reached at the end (what can be shown) |
|-------|--------|------------|-------------------------------------------------------------------|
| 0 Scaffolding | 0.5 wk | 0.5 | repo builds green, empty |
| 1 Slim VM | 2 wk | 2.5 | **M1:** the first 12 corpus programs run in the VM with native-identical results; new wire format proven by round-trip |
| 2 Obfuscation | 3 wk | 5.5 | **M2:** five passes, each semantics-preserving, each with validated labels; before/after disassembly for the report |
| 3 Trace & dataset | 1.5 wk | 7 | **M3:** 24-program dataset rebuilds from one seed; descriptive statistics figure |
| 4a T2 + T3 classical | 1 wk | 8 | **M4:** first attack numbers on unseen programs incl. the anchored ablations |
| 4b T2 + T3 sequence | 1.5 wk | 9.5 | **M5:** model ladder (2 rungs) for two tasks — *the must-have ML result* |
| 5 Evaluation (core) | 0.5 wk | 10 | figures regenerate from one command (grows with every later model) |
| 6 Report (core) | 2 wk | 12 | **M6:** complete, defensible report on Phases 0–3 + T2/T3 + ablation |
| 4c T1 seq2seq | 1.5 wk | 13.5 | **M7:** trace→IR results; cumulative-chain curve complete |
| 4d GNN on CFG | 1.5 wk | 15 | **M8:** block roles, deflattening, CFG-source gap |
| 7 SVM control | 1 wk (time-boxed) | 16 | **M9:** cross-VM section |

Notes:

- Report writing is not left to the end: the system chapters (3, 4) are drafted right after M2/M3 while
  the design is fresh; the 2 weeks listed are net writing effort spread over the project.
- The corpus is built in two steps: the 12 originally planned programs during Phase 1 (they are the
  differential-test fixtures), the remaining 12 during Phase 3.
- Review points fit naturally at M2, M3, M5, and M6.

## Resources

| Resource | Need | Status |
|----------|------|--------|
| Development machine | any laptop with Go ≥ 1.22 and Python 3.11+; ≈ 5 GB free disk for the dataset + runs | available |
| CPU compute | Phases 0–3, all classical models, all smoke runs, the GNN | laptop is sufficient |
| GPU compute | ≈ 30–40 GPU-hours on one 16 GB GPU for the sequence and seq2seq models (breakdown in [05](05_ml-attacks.md)) | **to be confirmed** — free-tier notebook GPU or a university GPU both suffice |
| Software | open-source only (Go toolchain, PyTorch, PyG, scikit-learn, XGBoost, TeX Live) | no licences needed |
| Data | none external; the dataset is generated. Phase 7 additionally needs the earlier SVM study's SVM builds + Jalangi2 tracer | available in `vm-obfuscation-ai-hardening/` |

## Must-have vs. stretch

- **Core must-have (a defensible study on its own):** Phases 0–3 + **T2 and T3** with classical and
  sequence models + the per-pass ablation + the report. This already answers "can ML undo opcode
  remapping and dummy insertion, and which passes resist?"
- **Then add, in order:** **T1 (Trace→IR, seq2seq)** — the hardest, highest-risk task; **GNN on CFG** —
  structure-aware models + CFG recovery; **Phase 7 (SVM cross-VM)** — the generalization story.

Within Phase 4, the build order for each task is fixed: loader + behavior vectors → trivial and analyst
baselines → classical model on the smoke subset → classical on the full dataset → sequence model on smoke
→ sequence on full → ablation configs. A later step never starts while an earlier one is red.

## Phase 7 — SVM cross-VM control (optional, time-boxed)

**Why there is no separate doc (ADR-019).** Phase 7 is a stretch goal whose design depends on results that
do not exist yet (which task and which model are worth transferring). A full phase document now would be
speculation. Its scope, entry criteria and deliverable are fixed here; **if and when the phase is started,
create `docs/10_cross-vm-svm.md`** with the adapter design and log an ADR.

- **Question:** do the attack *methods* that work on `minivm` also work on an independent, third-party
  VM-obfuscator (SVM, the subject of the earlier SVM study)? This addresses the main threat to validity — that the
  attacker and the target VM were written by the same person.
- **Scope: T2 only** (opcode/handler meaning). SVM has per-build handler permutation and a plain build
  that provides ground truth, so T2 has labels there without new tooling. T1, T3 and the GNN are out of
  scope for Phase 7.
- **Protocol:** *same pipeline, retrained on SVM data* (same behavior-vector idea, same model classes,
  same metrics). Zero-shot transfer of trained weights is reported as a secondary experiment at most —
  SVM's ISA and machine model differ from `minivm`'s, so weights are not expected to transfer and that is
  not the claim under test.
- **Work items:** (1) an adapter from the Jalangi2 `svmTracer` output to the `minivm-trace/1` step schema
  (visible fields only; SVM register/variable state mapped onto the `locals` field); (2) a labels shim
  giving `semantic_op` per physical handler from the plain build; (3) a small SVM corpus — the existing
  `svm/examples/*.js` plus ports of ≈ 8 corpus programs; (4) by-program splits, same rules.
- **Entry criteria:** M6 reached (core report complete) **and** at least 1.5 weeks remain **and** T2 on
  `minivm` met its target. Otherwise Phase 7 is skipped and listed under future work.
- **Time box:** 1 week. If the adapter is not producing joined trace+label samples after 3 days, stop and
  document what blocked it.
- **Deliverable:** one results table (T2 macro-F1 on SVM, classical + best sequence model, with the same
  baselines) and one subsection in the report's results chapter.

## Build discipline (applies throughout)

- Each obfuscation pass and each VM feature ships with its semantics-preservation test before the next
  starts. A red differential test blocks progress.
- Keep `docs/` in sync with design changes; log every decision in `09_decisions.md`.
- Deterministic seeds; reproducible dataset and figures; no hand-edited numbers.

## Known risks (watch early)

1. **`resolveExprType` on user calls** (Phase 1) — the #1 correctness cut-line; test with recursive corpus
   functions first.
2. **Jump re-encoding (REL16)** (Phase 1) — pin with the disasm round-trip test immediately.
3. **ML ambition vs. time** — the sequencing above is the mitigation; stop at a milestone, never
   mid-task.
4. **Compute for seq2seq/GNN** — CPU-first design with a `--device` GPU escape hatch; confirm a GPU is
   reachable before committing to the heaviest models.

Additional risks identified in the detailed review:

| # | Risk | Phase | Likelihood / impact | Mitigation |
|---|------|-------|---------------------|------------|
| 5 | **Small corpus** — 24 programs, 4 in test; results may not generalize | 3–5 | high / high | by-program splits, LOFO cross-validation, per-program tables, bootstrap CIs; stated as a threat to validity; seed count is a cheap knob for more builds (not more programs) |
| 6 | **Tasks too easy** — behavior signatures make T2 trivially solvable, so the ablation shows a flat line at ≈ 1.0 | 4 | medium / medium | report with and without the arithmetic-probe features; execution-weighted and build-exact metrics are stricter; a flat line is itself a clear message to the follow-up defence work ("renaming alone is worthless") |
| 7 | **Label leakage into inputs** (`sem_op`, function names, uids in the trace) | 3–4 | medium / high | `VISIBLE_FIELDS` whitelist + unit test; junk must not use ops the lowering never emits |
| 8 | **Flattening blows up trace length** (if-chain dispatcher, 3–10× expected; **realized: ×186 median on `full`**, quadratic with opaque predicates — resolved by the binary-search dispatcher, ADR-027) | 2–3 | high / low | `--max-steps` as a hard error, inputs capped at 1,500 T1 steps, gzip, windows for sequence models |
| 9 | **T1 does not learn** (seq2seq on 16 training programs) | 4c | medium / low | it is outside the must-have; windowed formulation; the T2+T3 pipeline baseline still yields a T1 number |
| 10 | **Eager `&&`/`\|\|` or wraparound mismatch** between VM and native Go | 1 | low / medium | corpus language rules + differential test over all inputs |
| 11 | **Non-determinism in `datagen`** (map iteration order, timestamps) | 3 | medium / medium | per-pass RNG streams, sorted iteration, no timestamps in the manifest, double-run hash check as a gate |
