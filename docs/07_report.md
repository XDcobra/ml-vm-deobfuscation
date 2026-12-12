# 07 — Phase 6: LaTeX report

> **Prerequisites:** Phase 5 at least partially complete ([06_evaluation.md](06_evaluation.md) — figures
> and metrics available). The report can be drafted in parallel with late Phase 4/5 work.
> **Figures source:** `ml/eval/` → `report/figures/` (see [06_evaluation.md](06_evaluation.md)).

This file describes the structure of the accompanying write-up (English, LaTeX, built with `latexmk` + BibTeX
in `report/`); the write-up itself is not included in this repository. Its structure echoes the earlier SVM study's report so
the two read as one research line. Figures and tables come from `ml/eval/` (never hand-made).

## Chapter structure

1. **Introduction & motivation** — AI-assisted reverse engineering as the threat; VM-obfuscation as the
   state-of-the-art defense; the attacker-then-defender research line; contributions of this project.
   *(Source: [00_overview.md](00_overview.md))*
2. **Background & related work** — VM-based obfuscation; the earlier SVM analysis and its 8 AI
   touchpoints; ML for code/trace analysis (classical, sequence, graph). Cite the sources of the earlier SVM study.
3. **System: the slim VM and its obfuscation layer** — `minivm` design, its
   encoding, the ISA, the toggleable passes, and the ground-truth labelling (what makes supervised
   study possible). This is the engineering contribution.
   *(Source: [01](01_architecture.md), [02](02_minivm-core.md), [03](03_obfuscation-layer.md))*
4. **Methodology: traces and dataset** — the JSONL tracer, the corpus, tiers T0/T1/T2, the generation
   harness, and the leakage-safe by-function splits.
   *(Source: [04_trace-and-dataset.md](04_trace-and-dataset.md))*
5. **ML attack design** — the three tasks + GNN, the model ladder, features, and training setup.
   *(Source: [05_ml-attacks.md](05_ml-attacks.md))*
6. **Results** — model-ladder comparison, the per-pass ablation (centerpiece), generalization, optional
   cross-VM (Phase 7, stretch). Auto-generated figures.
   *(Source: [06_evaluation.md](06_evaluation.md))*
7. **Discussion** — what the attacker recovers and where it fails; which passes resist best; **implications
   for the defender** (explicit hand-off to the follow-up defence work); threats to validity (corpus size, single VM).
8. **Conclusion & outlook** — summary; the defence plan (harden against the passes that fell easiest).

### Length budget and required content per chapter

Target ≈ 40–50 pages of main text (the earlier SVM study's report is the reference for depth), plus appendices.

| Ch. | Pages | Must contain |
|-----|-------|--------------|
| 1 | 3–4 | the four research questions from [00](00_overview.md); contribution list; one-paragraph result summary |
| 2 | 6–8 | VM obfuscation primer; recap of the earlier SVM study; related work on ML for deobfuscation / binary and trace analysis (classical, sequence, graph); positioning against chat-LLM approaches (related work only) |
| 3 | 8–10 | the 27-op ISA table; wire format figure; encoding-properties table (describe `minivm` only, as in [01](01_architecture.md)); one pass = one subsection with a before/after disassembly listing and its label fields |
| 4 | 5–6 | attacker model (visible vs. label fields); trace record example; corpus table with families and splits; config grid; dataset statistics figure; reproducibility statement (manifest hash) |
| 5 | 6–8 | task units and label definitions; the behavior vector; feature groups; architectures with the hyperparameter tables; training protocol; baselines incl. the analyst baselines |
| 6 | 8–10 | per research question: ladder figure, ablation figure, table with mean ± std and CIs; targets-vs-achieved table; LOFO results; per-program tables in the appendix |
| 7 | 3–4 | pass ranking and its meaning for the defender; failure analysis; threats to validity |
| 8 | 1–2 | summary; defence plan |
| App. | — | full hyperparameters, per-program results, corpus source listing, reproduction commands, ADR summary |

**Threats to validity to discuss explicitly** (chapter 7): small hand-written corpus (24 programs, 4 in
test); a single VM designed by the attacker's author (addressed by Phase 7 if run); dynamic coverage — only
executed code is observed; obfuscation passes are textbook variants, not a commercial protector's;
int/bool-only programs; hyperparameters tuned on one config.

## Mechanics

- `report/main.tex` + per-chapter `.tex` files; `report/refs.bib`; `report/figures/` populated by
  `ml/eval/`.
- Reuse the earlier SVM study's framing and citation keys where apt (`[@protryon_svm]`, `[@samsung_jalangi2]`,
  `[@doom2020]`); source chapters are in `vm-obfuscation-ai-hardening/svm/docs/*.tex`.
- Plain title page (title, author placeholder, date); no institutional framing.
- Figures are referenced by the stable file names listed in [06_evaluation.md](06_evaluation.md); every
  number in running text is a macro from the generated `results_macros.tex`, never typed by hand.
- Listings (disassembly before/after each pass, a trace excerpt, a labels excerpt) are generated by
  `minivmc`/`datagen` into `report/listings/` so they cannot go stale. *As implemented (2026-12-09):*
  `scripts/gen_listings.py` renders them from `datagen` labels (address, byte, operation, operands, label
  fields), because `minivmc -obf` does not apply passes (the pipeline keeps the flag "for future use").
  The appendix keeps per-program results, program intervals and a short reproduction note pointing to the
  repository; the decision log and the corpus sources stay in `docs/09_decisions.md` and `minivm/corpus/`.
- **Done when** `latexmk` builds the PDF clean with every referenced figure present and all citations
  resolved. Additionally: no `??` references, no number typed by hand in the results
  chapter, and the targets-vs-achieved table is present.

## Audience

Readers with a research background. Favor precise method description, honest baselines, and the ablation story over
breadth. The report must stand on its own: a reader who never sees the code should understand the VM, the
obfuscation, the data, and why the results mean what they claim.
