# Documentation

Structured, self-describing documentation of this project: **ML-based deobfuscation of VM-protected code
(the attacker side)**. Written for readers and future contributors.

## How to read these docs

Read `00_overview.md` first for the research context and locked decisions. Then `01_architecture.md` for
the technical design. The remaining docs (02–07) each describe one implementation phase; read them in
order or jump to the phase you are working on. `08_roadmap.md` ties the phases together with sequencing,
gates, and risk notes. `09_decisions.md` is the append-only decision log.

| Doc | Contents | Phase |
|-----|----------|-------|
| [00_overview.md](00_overview.md) | Research line, goals, context, the four locked decisions | — |
| [01_architecture.md](01_architecture.md) | `minivm` module layout, `isa`, encoding properties, wire format | — |
| [02_minivm-core.md](02_minivm-core.md) | The 27-operation ISA table, typeinfo, tracer hook, risks, Phase 1 tests | Phase 1 |
| [03_obfuscation-layer.md](03_obfuscation-layer.md) | The obfuscation passes, their parameters, the labels sidecar schema | Phase 2 |
| [04_trace-and-dataset.md](04_trace-and-dataset.md) | Trace schema, the 24-program corpus, config grid, manifest schema, splits | Phase 3 |
| [05_ml-attacks.md](05_ml-attacks.md) | The 3 ML tasks + GNN, features, model ladder, hyperparameters, compute budget | Phase 4 |
| [06_evaluation.md](06_evaluation.md) | Metric definitions, pre-registered targets, statistics, ablation layout, figures | Phase 5 |
| [07_report.md](07_report.md) | English LaTeX report structure and mechanics | Phase 6 |
| [08_roadmap.md](08_roadmap.md) | Phase sequencing (0–7), time plan, resources, Phase 0 checklist, Phase 7 scope, risks | — |
| [09_decisions.md](09_decisions.md) | ADR-style log of every decision + resolved open question | — |
| [11_defender_oriented_experiments.md](11_defender_oriented_experiments.md) | Defender-oriented attacker experiments E1–E11: plan and results (ADR-035–046) | — |
| [11_e6_native_stack.md](11_e6_native_stack.md) | E6 detail: native recovery of the VM stack from the stripped binary | — |
| [12_second_vm_feasibility.md](12_second_vm_feasibility.md) | Feasibility of SVM as a second VM (cross-VM control for future defence work); prototypes in `svm_spike/` | — |
| [13_llm_comparison.md](13_llm_comparison.md) | E12: an untrained long-context LLM (SubQ Savant) as a comparison attacker (ADR-048); tooling in `llm_compare/` | — |

**Note:** Phase 0 (scaffolding: `git init`, module skeletons, linting) is documented only in the roadmap
(`08_roadmap.md`), not in its own file. Phase 7 (optional SVM cross-VM control experiment) is likewise
described in the roadmap only, since it is a stretch goal. A dedicated `10_cross-vm-svm.md` is created only if
Phase 7 is actually started (ADR-019).

## Key numbers at a glance

| What | Value | Defined in |
|------|-------|------------|
| Opcodes | 27 | [02](02_minivm-core.md) |
| Corpus | 24 programs, 8 families × 3, 12 inputs each | [04](04_trace-and-dataset.md), ADR-014 |
| Split (by program) | 16 train / 4 val / 4 test + leave-one-family-out | [04](04_trace-and-dataset.md), ADR-015 |
| Config grid | 32 configs (`plain` + 31 obfuscated) × 5 seeds → 3,744 builds, 44,928 traces | [04](04_trace-and-dataset.md), ADR-016/024/028 |
| Dataset size (measured) | 156 M trace steps, 36 GB uncompressed, 0 skipped runs | [04](04_trace-and-dataset.md) |
| Compute (estimate) | laptop CPU for everything except ≈ 30–40 GPU-hours of sequence/seq2seq training | [05](05_ml-attacks.md) |
| Effort (estimate) | ≈ 12 working weeks must-have path, ≈ 16 with all stretch items | [08](08_roadmap.md) |
| Headline targets | T2 macro-F1 ≥ 0.90 / 0.75, T3 F1 ≥ 0.85 / 0.70 (single pass / full stack) | [06](06_evaluation.md), ADR-018 |

## One-paragraph summary

`minivm/` is a compact, self-contained VM with its own encoding: an int/bool arithmetic + control-flow +
calls core (27 opcodes), extended with a **new toggleable
obfuscation layer** that emits **ground-truth labels** and an **ML-ready tracer**. A Go harness generates
a reproducible `(trace, labels)` dataset in three tiers (T0 native · T1 plain VM · T2 obfuscated VM). The
Python project `ml/` then attacks that data with a classical→sequence→graph model ladder across three
tasks (Trace→IR, opcode/handler meaning, dummy-code detection) plus a GNN on the CFG, measured with F1 /
edit-distance / graph metrics and a per-obfuscation-pass ablation. Results are written up in an English
LaTeX report under `report/`. Findings transfer to the follow-up defence work afterward.
