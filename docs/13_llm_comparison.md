# 13 · E12: an untrained long-context LLM as a comparison attacker

E12 asks how far a generally accessible large language model gets on the same traces the trained attacks
use, without any training. It is a comparison, not a method of this project (ADR-048), and it is scored
only against the labels. Tooling, prompts, raw answers and scores are in `llm_compare/`.

## Design

- **Model:** SubQ Savant (`subq-savant-latest`, effort high), one request per build. Its context of up to 4M tokens holds one or more complete execution traces in one prompt.
- **Builds:** the four test programs (`fib_rec`, `mulmod_peasant`, `bit_reverse8`, `crc8_arith`) under
  `full` (J+O+F+E+P) and `full_extended` (all ten passes), build seed index 1 of `dataset_ladder`.
- **Input:** only the attacker-visible trace fields (`ml/data/loader.py` `VISIBLE_FIELDS`), in a compact
  text format; whole runs in ascending size until about 3.4M estimated tokens, then a prefix of the next run (real
  prompts: 2.86M to 3.92M tokens). Program
  names never reach the model (inputs are staged under neutral hash paths). The prompt lists the 27
  semantic operations of the ISA (no byte values) and the passes enabled in the configuration, which is
  treated as known to the attacker, as for the per-configuration T2 models.
- **Tasks:** name every opcode byte (or `UNKNOWN`), list dummy-code addresses, summarise the function.
- **Scoring:** opcode naming against `opcode_permutation` of the build's labels, per build and pooled over
  (build, byte) rows like T2's headline, `UNKNOWN` counted as wrong; dummy code against `is_dummy` with an
  all-sites baseline. Parsing rules were fixed before the first answer.

## Results

| Program | Config | Runs in context | Step coverage | Prompt tokens | Correct / bytes | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| bit_reverse8 | full | 10/12 | 80 % | 3.34M | 24/26 (1 UNKNOWN) | 0.92 | 0.87 |
| crc8_arith | full | 5/12 | 26 % | 3.84M | 7/26 (18 UNKNOWN) | 0.27 | 0.30 |
| fib_rec | full | 11/12 | 43 % | 3.35M | 19/21 | 0.90 | 0.90 |
| mulmod_peasant | full | 12/12 | 100 % | 2.86M | 18/24 (4 UNKNOWN) | 0.75 | 0.72 |
| bit_reverse8 | full_extended | 2/12 | 14 % | 3.64M | 25/27 | 0.93 | 0.90 |
| crc8_arith | full_extended | 2/12 | 8 % | 3.92M | 20/27 (3 UNKNOWN) | 0.74 | 0.66 |
| fib_rec | full_extended | 10/12 | 35 % | 3.34M | 20/21 | 0.95 | 0.93 |
| mulmod_peasant | full_extended | 7/12 | 23 % | 3.60M | 22/24 | 0.92 | 0.83 |

Pooled over the four test programs, opcode naming reaches accuracy 0.70 and macro-F1 0.74 on `full`, and
accuracy 0.88 and macro-F1 0.83 on `full_extended`.

| Attacker (opcode naming, test programs) | `full` | `full_extended` |
|---|---:|---:|
| Random forest, trained per configuration (T2 headline) | 1.00 | 1.00 |
| Transformer, trained per configuration | 0.99 | 0.99 |
| R3: 4 training programs, 3 inputs, 30 % of each trace (on what it sees; coverage-adjusted 0.82 / 0.87) | 0.94 | 0.94 |
| R4: opcode bytes and addresses only (L0) | 0.93 | 0.93 |
| R2: no labels, naming by inspection (upper bound) | 0.83 | 0.87 |
| **SubQ Savant, untrained, one build per program** | **0.74** | **0.83** |

- **Confidence is informative.** Bytes the model marked `high` are right in 111 of 117 cases, `medium` in
  39 of 45, `low` in 5 of 34.
- **The function** is named correctly in 3 of 8 builds (`fib_rec` under both configurations,
  `bit_reverse8` under `full`); the summaries for `crc8_arith` and `mulmod_peasant` are wrong or vague.
- **Dummy code is not found.** The model lists 0 to 66 addresses per build (0 to 65 of them executed);
  almost all belong to the flattening dispatcher, opaque predicates or decoded constants (precision 0.96 to 1
  against "not original code"), but they cover at most 7 % of the inserted sites, and none of them is dummy
  code (`is_dummy`; `fib_rec/full` contains no dummy code).

## Reading the numbers

An untrained model with nothing but the ISA description and the traces names most opcode bytes correctly and
comes close to the label-free reference analyst R2 on `full_extended` (0.83 against 0.87). It stays clearly
below every trained attacker, and it abstains where it finds no clean arithmetic check (`crc8_arith` under `full`: 18 of 26 bytes `UNKNOWN`). For a defender, the
practical message is that a model anyone can call already recovers most of the instruction encoding from a
few traces; dummy code survives it in this setting.

## Caveats

- One build per program and configuration, one request each; the model is not under our control and the
  answers are not reproducible bit for bit. Stored answers and their input hashes are in `llm_compare/results/`.
- The context holds 8–100 % of a build's steps; the trained attackers use all twelve inputs of five builds.
  In `crc8_arith/full` one executed opcode byte is not in the packed runs.
- The model is told the ISA mnemonics and the enabled passes; the trained models know the label set and are
  trained per configuration. `UNKNOWN` and invalid answers count as wrong.
- The model's stated evidence is not checked line by line and is not quoted; in a pilot it cited a
  non-existent trace line for a wrong answer.
- E12 is not part of the written report.
