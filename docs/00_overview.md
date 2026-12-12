# 00 — Overview

## Research line: attack first, then harden

This project is the middle step of a three-part arc.

1. **Earlier SVM study** (repo `vm-obfuscation-ai-hardening/`, done). Reverse-engineered the open-source
   JavaScript VM-obfuscator **SVM** (Scope VM): documented its bytecode format, decryption (rolling XOR
   over 40-byte blocks), register/variable state, and per-build handler permutation. Built a **Jalangi2**
   dynamic tracer and a **plain vs. obfuscated** build pair so the plain build serves as labeled ground
   truth. Produced a LaTeX report cataloguing **8 "AI touchpoints"** — proposals of ML techniques per
   sub-problem (bytecode decryption, opcode mapping, state reconstruction, CFG recovery, constant
   recovery, trace→IR, trace denoising, forecasting). **No ML code was written yet**; the earlier SVM study is
   infrastructure + task definition. Its own prioritization: Trace→IR, opcode/handler mapping, state
   forecasting.

2. **This project — the attacker.** Take VM-obfuscated programs, capture traces, and
   actually **build the ML models** that recover meaning. Do it on our own, controlled VM so we
   have exact ground truth and can toggle obfuscation on and off. Document scientifically in English/LaTeX.

3. **Follow-up defence work (future) — the defender.** Extend the VM obfuscation to defeat precisely the attacks
   that succeed here, re-testing with the same metrics. The attacker/defender pair forms one loop.

## The gap and why we build a compact VM

A study of AI-based reverse engineering needs a VM that is **small**, fully controllable, and instrumented
for exact ground truth; a general-purpose VM would bloat the project and make every pass harder to label.

So This project builds **`minivm`**: a compact VM with its own encoding (27 opcodes: arithmetic /
control-flow / call core), a **new obfuscation layer** and **ML-ready tracing**. It is a self-contained
research artifact. It reuses parts of the author's earlier, private VM code base (not part of this
repository); it is self-contained and shares no encoding with it.
See [01_architecture.md](01_architecture.md) for the encoding properties.

## Goals / deliverables at the end of this project

1. `minivm/` — a small, self-contained VM-obfuscator with a toggleable obfuscation layer and a
   JSONL tracer, plus a dataset-generation harness.
2. `ml/` — ML attack code and experiments across **three tasks** (Trace→IR, opcode/handler meaning,
   dummy-code detection) **plus a GNN on the CFG**, using a classical → sequence → graph model ladder.
3. Reproducible datasets, metrics, and visualized results (figures auto-generated).
4. An English LaTeX report (`report/`) at research-report quality.

## The four locked decisions

| # | Decision | Choice | Why |
|---|----------|--------|-----|
| 1 | Slim-VM basis | **Compact, self-contained VM** (arith/CF/call core); own module `minivm` with its own encoding | Small, fully controllable, every pass labellable |
| 2 | VM scope | **int/bool only**: arithmetic, comparisons, not/and/or, locals, if/else, loops, calls+return | Small enough to control fully; rich enough for real algorithms (gcd, CRC, PRNG, FSMs) |
| 3 | ML scope | **All 3 tasks + GNN on CFG**: classical → sequence → graph | Ambitious but sequenced so partial completion is still defensible (see roadmap) |
| 4 | Report | **English, LaTeX** (latexmk + BibTeX), structure echoing the earlier SVM study | Consistency with the earlier SVM study |

See [09_decisions.md](09_decisions.md) for the full rationale and the resolved open questions (GNN CFG
source, compute, ML stack, encryption pass, the no-raw-LLM guardrail), and for the detail decisions of the
second review pass (ADR-011 to ADR-020: opcode-count correction, pinned ISA and wire format, tracer
semantics, the 24-program corpus and its fixed split, the dataset grid and manifest, hyperparameters,
pre-registered targets, Phase 7 scope, label provenance).

## Research questions

The deliverables above exist to answer four questions; the report's results chapter is organized by them.

- **RQ1 — Opcode recovery.** Given only execution traces of an unseen program, how accurately can a
  trained model map per-build permuted opcode bytes back to their semantic operation (T2)?
- **RQ2 — Denoising.** How accurately can inserted dummy code be separated from real code (T3), and how
  much does learning add over a classic liveness-style analysis?
- **RQ3 — Structure and meaning.** Can the original instruction sequence (T1) and the original control
  flow (GNN) be recovered from an obfuscated trace?
- **RQ4 — Which defenses matter.** How much does each obfuscation pass, alone and in combination, degrade
  each attack? This ranking is the input to the follow-up defence work.

"The attack works" is defined in advance by the pre-registered targets in
[06_evaluation.md](06_evaluation.md).

## Scale at a glance

24 corpus programs (16 train / 4 val / 4 test, split by program) × 16 pass configurations × 5 seeds × 12
inputs ≈ 21,900 traces, ≈ 20–25 million trace steps; about 12 working weeks for the must-have path and
≈ 30–40 GPU-hours for the neural models (all estimates at planning time; see [08_roadmap.md](08_roadmap.md)).
As built, the main dataset has 32 configurations and 44,928 traces (report macros `\ResDatasetConfigs`,
`\ResDatasetTraces`).

## Non-goals

- No support for slices/maps/structs/float/string in the VM (scope gate is enforced in lowering).
- No chat-LLM "paste the trace in and ask" attack — the contribution is trained ML models.
- No defensive/hardening work — that is the follow-up defence work; here we only note implications.
- No claim about real-world, large programs: the corpus is 24 small integer algorithms. Scaling the corpus
  (e.g. with a program generator) and richer types are future work.
- No static-only attack on encrypted bytecode: the attacker model is dynamic (trace-based).

## See also

- [01_architecture.md](01_architecture.md) — technical design of `minivm`.
- [08_roadmap.md](08_roadmap.md) — phase sequencing, milestones, and must-have vs. stretch.
- [09_decisions.md](09_decisions.md) — ADR log with full rationale for all decisions above.
