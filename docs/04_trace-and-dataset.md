# 04 — Phase 3: Trace → ML dataset bridge

> **Prerequisites:** Phase 2 complete ([03_obfuscation-layer.md](03_obfuscation-layer.md) — passes emit
> labels, T1==T2 holds).
> **Next phase:** [05_ml-attacks.md](05_ml-attacks.md) (ML models consume this dataset).
> **Labels schema:** defined in [03_obfuscation-layer.md](03_obfuscation-layer.md) (sidecar format + join keys).

Turn VM executions into a reproducible, leakage-safe `(trace, labels)` dataset.

## Attacker model (what the trace is allowed to contain)

The attacker is a dynamic analyst who has instrumented the interpreter loop — the same vantage point as
the Jalangi2 tracer in the earlier SVM study. Per executed instruction they observe: the instruction pointer, the
raw opcode byte, the raw operand bytes, the operand stack, the locals, and the call depth. They do **not**
observe the semantic op, the pass provenance, the source, or the labels file. Every trace field below is
tagged *visible* (may be used as a model input) or *label* (supervision / join key only).

## JSONL tracer (`minivm/runtime/jsontrace.go`)

A `JSONLTracer` satisfying the `Tracer` interface (`OnStep/OnCall/OnReturn/OnError`). One JSON object per
line. In `minivm`, `OnStep` fires **before** the instruction executes and for **every** instruction
(including `VM_BACK`), so lines are in true execution order and each `step` shows the state the
instruction is about to consume (ADR-013; see [02](02_minivm-core.md)).

> **Field names (ADR-021):** the implemented tracer writes `type` (not `ev`), `op` (not `phys_op`),
> `return` (not `ret`), a scalar `result`, no `t`, no `end` line, no `sem_op`/`imm`, and `sp` only in
> lite mode. The example and table below show the originally planned spelling; meanings and visibility
> are unchanged.

Example — the first lines of `gcd(48, 36)` at T1 (canonical opcode bytes):

```json
{"ev":"call","t":0,"fid":0,"fn":"gcd","depth":0,"args":[48,36]}
{"ev":"step","t":1,"fid":0,"depth":0,"ip":0,"phys_op":211,"raw":"","sp":0,"stack":[],"locals":[48,36,0],"sem_op":"VM_IDLE","args":[]}
{"ev":"step","t":2,"fid":0,"depth":0,"ip":1,"phys_op":87,"raw":"000001","sp":0,"stack":[],"locals":[48,36,0],"sem_op":"VM_LDL","args":[1]}
{"ev":"step","t":3,"fid":0,"depth":0,"ip":5,"phys_op":82,"raw":"000000","sp":1,"stack":[36],"locals":[48,36,0],"sem_op":"VM_IMM","args":[0],"imm":0}
{"ev":"step","t":4,"fid":0,"depth":0,"ip":9,"phys_op":148,"raw":"","sp":2,"stack":[36,0],"locals":[48,36,0],"sem_op":"VM_TNE","args":[]}
{"ev":"step","t":5,"fid":0,"depth":0,"ip":10,"phys_op":205,"raw":"0019","sp":1,"stack":[true],"locals":[48,36,0],"sem_op":"VM_BRF","args":[25]}
```

and the last lines:

```json
{"ev":"step","t":61,"fid":0,"depth":0,"ip":42,"phys_op":231,"raw":"01","sp":1,"stack":[12],"locals":[12,0,0],"sem_op":"VM_BACK","args":[1]}
{"ev":"ret","t":62,"fid":0,"fn":"gcd","depth":0,"result":[12]}
{"ev":"end","t":63,"n_steps":61,"result":[12]}
```

| Field | Events | Visibility | Meaning |
|-------|--------|------------|---------|
| `ev` | all | visible | `step` \| `call` \| `ret` \| `err` \| `end` |
| `t` | all | visible | 0-based line counter (monotonic) |
| `fid` | step/call/ret | visible | function id inside the module (an address-like identifier) |
| `fn` | call/ret | **label** | function name; never a model input |
| `depth` | step/call/ret | visible | call depth; the entry call is depth 0 |
| `ip` | step | visible | **function-relative** byte offset of the opcode — the join key to `labels.instructions[].byte_offset` |
| `phys_op` | step | visible | the raw opcode byte |
| `raw` | step | visible | operand bytes as lowercase hex (`""` if none); length = instruction length − 1 |
| `sp` | step | visible | operand-stack depth before the instruction |
| `stack` | step | visible | operand stack before the instruction, bottom first |
| `locals` | step | visible | locals before the instruction (params first) |
| `sem_op` | step | **label** | semantic op via the module's decode table — what T2 must learn |
| `args` | step | **label** | operands decoded with the ISA layout (the attacker only has `raw`) |
| `imm` | step (`VM_IMM`) | **label** | resolved constant (the attacker sees it on the stack one step later) |
| `args` / `result` | call / ret, end | visible | call arguments / return values |

Value encoding: ints are JSON numbers, bools are JSON `true`/`false` — with only two kinds the value is
self-describing and a `{kind, value}` wrapper would double the file size. Values are full
`int64`; parse with an exact-integer JSON parser (Python's `json` is exact; do **not** route traces
through tools that coerce to float64).

Mechanics:

- `ip` is the position *before* the instruction, relative to the function start.
- `OnCall/OnReturn` emit the `call`/`ret` lines so the dynamic call tree is recoverable; a `VM_INVK` step
  is immediately followed by the callee's `call` line.
- Files are written gzip-compressed (`trace.jsonl.gz`) by default; `--trace-plain` writes plain JSONL.
- `--max-steps` (default **50,000**) bounds a run. Hitting the cap is a **generation error** (the input
  vector must be made smaller); traces are never silently truncated.
- `ml/data/` reads traces through one loader with an explicit `VISIBLE_FIELDS` whitelist; a unit test
  asserts that feature extraction never touches a *label* field.

The tracer deep-copies stack+locals each step. For this corpus (int-only, short runs) that is fine and
desirable (completeness > speed). If volume grows, add a `--trace-lite` mode (top-of-stack + sp + locals
deltas) gated **in the tracer** — never change `run()` globally, so T1 and T2 traces stay comparable.

## Target corpus (`minivm/corpus/`)

**24 programs in 8 behavior families of 3** (ADR-014; earlier drafts said "~12"). Each program is one
`//mini:protect` entry function, optional *private* helpers, a sibling `var Inputs [][]int64` with exactly
**12 input vectors**, and an `Oracle` (the native Go reference, i.e. the same function compiled without
the `miniprotect` tag).

Why 24 instead of 12: with by-function splits, 12 programs leave 2 for testing — one unlucky program
decides every headline number. 24 keeps the corpus hand-auditable while giving 4 validation + 4 test
programs and enabling the leave-one-family-out protocol below. All 12 originally listed functions are
kept; 12 are added so that every family has three members.

| Family | Program | Signature | Why it is in the corpus (ML-relevant pattern) | Split |
|--------|---------|-----------|-----------------------------------------------|-------|
| **F1 recursion** | `factorial_rec` | `(n) int` | linear self-recursion, one multiply per frame; depth = n | train |
| | `ackermann` | `(m, n) int`, m ≤ 2, n ≤ 3 | nested recursion (a call result is a call argument); deepest stack in the corpus | train |
| | `fib_rec` | `(n) int`, n ≤ 12 | binary recursion: two calls per frame, wide call tree of tiny frames | **test** |
| **F2 convergence loops** | `fib_iter` | `(n) int` | counted loop with two-variable rotation; the plainest loop shape | train |
| | `collatz_len` | `(n) int` | unbounded data-dependent loop with a parity branch in the body | train |
| | `isqrt_newton` | `(n) int` | Newton iteration with division until a fixpoint test succeeds | **val** |
| **F3 modular arithmetic** | `gcd` | `(a, b) int` | Euclid loop on `%`; the running example of all docs | train |
| | `pow_by_squaring` | `(b, e, m) int` | square-and-multiply mod m; parity branch; calls private helper `pbsMulMod` | train |
| | `mulmod_peasant` | `(a, b, m) int` | Russian-peasant multiply: halve/double loop with conditional add | **test** |
| **F4 decimal digits** | `sum_digits` | `(n) int` | `%10` / `/10` accumulation | train |
| | `reverse_digits` | `(n) int` | accumulation with multiply-by-10 | train |
| | `digital_root` | `(n) int` | nested loops (digit sum repeated until < 10) | **val** |
| **F5 binary digits** | `popcount` | `(n) int` | bit counting via `%2` / `/2` (no bitwise ops in the ISA) | train |
| | `bit_length` | `(n) int` | counts halvings; loop with a single exit test | train |
| | `bit_reverse8` | `(n) int` | fixed 8 iterations building a value with `*2 + bit` | **test** |
| **F6 divisor search** | `is_prime` | `(n) bool` | trial division with early exit; the corpus's `bool`-returning program | train |
| | `count_divisors` | `(n) int` | full scan with a conditional increment (no early exit) | train |
| | `largest_prime_factor` | `(n) int` | nested `for` loops that shrink `n` while iterating | **val** |
| **F7 mixing / checksum** | `lcg_prng` | `(seed, n) int` | n steps of `x = (a·x + c) % m` with large pool constants — prime target for constant encoding; relies on wraparound | train |
| | `fletcher16` | `(n) int` | two running sums mod 255 over the base-256 digits of n | train |
| | `crc8_arith` | `(n) int` | CRC-8 (poly 0x07) over the bytes of n; shift = `*2 % 256`, xor via private helper `crcXor8` (an 8-iteration loop) → helper call inside a nested loop | **test** |
| **F8 state machines / branch chains** | `traffic_fsm` | `(steps, seed) int` | 4-state FSM (red → red-amber → green → amber) as an `if/else` chain driven by a small LCG; returns ticks spent in green | train |
| | `tri_classify` | `(a, b, c) int` | loop-free branch tree with `&&`, `\|\|`, `!` and unary minus; returns 0–3 (invalid/scalene/isosceles/equilateral) | train |
| | `seq_detect_fsm` | `(n) int` | Mealy machine counting occurrences of the bit pattern `1011` in n | **val** |

Naming: the snake_case names above are the **corpus ids** used in `dataset/` paths and split files. The Go
identifiers are the CamelCase forms (`PowBySquaring`); `corpus/registry.go` maps id → function, family,
inputs, and oracle, and is the single list `datagen` iterates.

### Corpus language rules (enforced by the scope gate and by review)

Derived from what the lowering actually supports (see [02](02_minivm-core.md)):

1. Types: `int` and `bool` only, in parameters, locals, and results. Entry functions return **one** value.
2. Operators: `+ - * / %`, unary `-`, `== != < <= > >=`, `! && ||`. **No** `& | ^ << >>`.
3. Statements: `:=`, `=`, compound assign, `++/--`, `if/else`, `for` (all three forms), `break`,
   `continue`, `return`, calls. **No** `switch`, `range`, `defer`, `goto`.
4. `&&` / `||` are eager in the VM: the right operand must be side-effect-free and must not trap.
5. No division or remainder by a value that can be zero for any listed input.
6. **No shared code between programs.** A helper belongs to exactly one program and no two programs
   contain textually equivalent helpers — otherwise a test trace would contain code seen in training.
   A program and its helpers are compiled into one module and always land in the same split.
7. Every input vector must terminate within 1,500 VM steps at T1 (so that flattened T2 runs stay far
   below `--max-steps`).

### Input vectors

Exactly 12 per program, written in source (not sampled at generation time): 3–4 edge cases (0, 1, the
smallest value that takes each branch) and 8–9 typical values spread over the program's useful range,
chosen so T1 trace lengths cover roughly one order of magnitude per program. The same 12 vectors are used
for every config and seed. Inputs are part of the corpus hash in the manifest.

## Dataset-generation harness (`minivm/tools/datagen/`)

For each `program × config × seed` the harness makes one **build** (compile once), then runs it on each
of the 12 inputs:

1. **T0** — call the native Go function; record the result.
2. **T1** — config `plain`: compile with no passes; install `JSONLTracer`; run; emit trace + labels
   (canonical permutation, no dummies).
3. **T2** — for each obfuscation config and each seed index: compile with `--seed=<build_seed>
   --obf=<passes>`; run; emit trace + labels.
4. **Assert `T0 == T1 == T2` results** — the semantics-preservation guard for the whole obfuscation layer.

`datagen` links the compiler pipeline and the runtime **in-process** (`pipeline.Compile` → blob →
`runtime.RegisterModule` → `runtime.Call`); it does not shell out to `go build` per build. The
stubgen + build-tag path is covered by a separate integration test on a few programs.

### Config grid (ADR-016)

A *config* is a set of passes, written with the pass letters from [03](03_obfuscation-layer.md)
(`J`unk, `O`paque, `F`latten, `E`ncode, `P`ermute).

| Group | Configs | Purpose |
|-------|---------|---------|
| Plain | `plain` | tier T1 reference |
| Singles | `J`, `O`, `F`, `E`, `P` | each pass in isolation |
| Cumulative chain | `J+O`, `J+O+F`, `J+O+F+E`, `J+O+F+E+P` (= `full`) | the centerpiece ablation curve |
| T2-anchored pairs | `P+J`, `P+O`, `P+F`, `P+E` | T2 only exists when `P` is on — how much does each *other* pass hinder opcode recovery? |
| T3-anchored pairs | `J+F`, `J+E` (plus `J+O`, `P+J` from above) | T3 only exists when `J` is on — same question for dummy detection |
| *Optional:* leave-one-out | `full−J`, `full−O`, `full−F`, `full−E` | marginal contribution of each pass inside the full stack |
| *Optional:* encryption | `full+X` | only if the stretch pass exists |

Core grid as first planned: **1 plain + 15 obfuscated configs**. The grid was later extended to
**32 configs** (ADR-024, ADR-028): five more passes (L, S, N, T, B) with their singles and anchored
pairs, the interaction probes `junk+opaque+encode` and `junk+flatten+encode`, the dispatcher variants
`flatten@chain` and `full@chain`, and `full_extended` (all ten passes; bogus and noise at reduced
density). The authoritative list is `allConfigs` in `minivm/tools/datagen/backend.go`, mirrored by
`GRID` in `ml/eval/check_complete.py`. Task applicability: T2 uses the configs containing `P`; T3
those containing `J`; the GNN those containing `F` (graphs exist only for flattened functions); T1 the
cumulative chain plus `permute`, `flatten` and the two `@chain` variants. A `@variant` suffix changes a
pass parameter, not the pass set.

### Seeds

- `master_seed` = **20261115** (recorded in the manifest; the only number needed to rebuild everything).
- **5 seed indices** (`0..4`) per obfuscated config; `plain` is deterministic and has one build.
- `build_seed = uint64(SHA-256("minivm-dataset/1" ‖ master_seed ‖ program_id ‖ seed_index)[:8])`.
  The config is deliberately **not** part of the derivation: together with the per-pass RNG streams
  ([03](03_obfuscation-layer.md)), seed index *k* of `J` and of `J+O` contain the same junk, so configs
  differ only by the passes they add.

### Expected size (planning estimates — `datagen` writes the measured values into the manifest)

| Quantity | Value |
|----------|-------|
| Programs | 24 (16 train / 4 val / 4 test) |
| Builds | 24 × (1 + 15 × 5) = **1,824** |
| Traces | 1,824 × 12 inputs = **21,888** (train 14,592 / val 3,648 / test 3,648) |
| T1 trace length | ≈ 30–1,500 steps, median ≈ 200 |
| T2 trace length | ≈ 1.3–1.6× T1 without `F`; ≈ 3–10× T1 with `F` |
| Total step records | ≈ 20–25 million |
| Disk | ≈ 3–4 GB uncompressed, ≈ 0.3–0.5 GB gzipped |
| Generation time | minutes on a laptop CPU (in-process, no `go build` per build) |
| T2 samples (build × physical byte) | 6 `P`-configs × 5 seeds × 24 programs = 720 builds × ≈ 20–35 used bytes ≈ **15–25k** |
| T3 samples (executed instruction sites) | 9 `J`-configs; ≈ 20–35 % positive |

The seed count is the cheap knob: if the sequence models turn out data-starved, raise seeds 5 → 20 for the
`P`- and `J`-configs (4× more builds, still < 2 GB gzipped) and log the change as an ADR.

### Smoke subset

`datagen --smoke` builds a fixed miniature dataset for CI and for the "runs on the smoke subset" gates in
Phase 4: programs `gcd`, `factorial_rec`, `sum_digits`, `is_prime` (train), `digital_root` (val),
`bit_reverse8` (test); configs `plain`, `J`, `P`, `full`; seed indices 0–1; inputs 0–3. That is
6 × (1 + 3 × 2) = 42 builds and 168 traces — seconds to build, megabytes on disk.

### On-disk layout

```
dataset/
  manifest.json                       # schema below — the single description of the dataset
  splits/
    train.txt  val.txt  test.txt      # lists of PROGRAM IDS, one per line (the authority)
    families.json                     # program id → family (drives leave-one-family-out)
  data/
    <program>/<config>/seed=<k>/
        labels.json                   # one per BUILD (schema in 03)
        module.bin                    # the assembled blob (static features, disassembly, GNN)
        build.json                    # program, config, seed_index, build_seed, sha256 of blob+labels
        input=<i>/
            trace.jsonl.gz
            meta.json                 # per-run facts (below)
```

`<config>` directory names use `+` as written above (`J+O+F`), `plain`, or `full`. Labels and the blob
live at build level because all 12 inputs of a build share them.

`meta.json` (one per run):

```json
{
  "program": "gcd", "family": "F3", "split": "train",
  "tier": "T2", "config": "J+O", "seed_index": 3, "build_seed": 10573092884417702113,
  "input_index": 7, "input": [1071, 462], "result": [21],
  "n_steps": 412, "n_calls": 1, "max_depth": 0,
  "n_dummy_steps": 118, "n_noise_steps": 171,
  "t1_n_steps": 139,
  "trace_sha256": "…", "trace_bytes": 48211
}
```

`dataset/` is gitignored and fully regenerable from `manifest.json`'s `master_seed` at the recorded
`minivm` commit.

### `dataset/manifest.json` schema (`minivm-dataset/1`)

The manifest is written last by `datagen`. It contains **no wall-clock timestamps and no host paths**, so
two runs of the same commit and seed produce a byte-identical manifest; `content_sha256` is then the
dataset's identity, and it is the "dataset manifest hash" that `ml/` logs with every run
([06_evaluation.md](06_evaluation.md)).

```json
{
  "schema": "minivm-dataset/1",
  "generator": {
    "minivm_git_sha": "3f9c2ab71e…", "git_dirty": false,
    "go_version": "go1.23.4", "isa_hash": "9f2c41d0…",
    "labels_schema": "minivm-labels/1", "trace_schema": "minivm-trace/1"
  },
  "master_seed": 20261115,
  "seed_derivation": "sha256('minivm-dataset/1'|master_seed|program|seed_index)[:8] as uint64 BE",
  "seed_indices": [0, 1, 2, 3, 4],
  "trace": {"compression": "gzip", "mode": "full", "max_steps": 50000, "hook": "pre-exec"},
  "smoke": false,
  "corpus": {
    "sha256": "…",
    "programs": [
      {"id": "gcd", "family": "F3", "split": "train", "go_func": "Gcd",
       "params": 2, "returns": "int", "helpers": [], "n_inputs": 12, "source_sha256": "…"},
      {"id": "crc8_arith", "family": "F7", "split": "test", "go_func": "Crc8Arith",
       "params": 1, "returns": "int", "helpers": ["crcXor8"], "n_inputs": 12, "source_sha256": "…"}
    ]
  },
  "configs": [
    {"id": "plain", "tier": "T1", "passes": [], "seeded": false, "pass_params": {}},
    {"id": "J+O", "tier": "T2", "passes": ["junk", "opaque"], "seeded": true,
     "pass_params": {"junk": {"density": 0.3, "group_len": [2, 4], "scratch_locals": 2},
                     "opaque": {"prob": 0.5, "dead_len": [2, 5]}}}
  ],
  "splits": {
    "unit": "program",
    "train": ["ackermann", "bit_length", "collatz_len", "count_divisors", "factorial_rec", "fib_iter",
              "fletcher16", "gcd", "is_prime", "lcg_prng", "popcount", "pow_by_squaring",
              "reverse_digits", "sum_digits", "traffic_fsm", "tri_classify"],
    "val":   ["digital_root", "isqrt_newton", "largest_prime_factor", "seq_detect_fsm"],
    "test":  ["bit_reverse8", "crc8_arith", "fib_rec", "mulmod_peasant"],
    "sha256": "…"
  },
  "counts": {"programs": 24, "configs": 16, "builds": 1824, "traces": 21888, "steps": 22514310},
  "stats": {
    "by_config": {
      "plain": {"traces": 288, "steps": 71204, "steps_median": 201, "steps_max": 1463, "dummy_ratio": 0.0},
      "J+O":   {"traces": 1440, "steps": 612877, "steps_median": 318, "steps_max": 2390, "dummy_ratio": 0.27}
    },
    "sem_op_support": {"VM_LDL": 5120331, "VM_IMM": 3301877, "VM_STOP": 0}
  },
  "equivalence": {"t0_eq_t1_eq_t2": true, "runs_checked": 21888},
  "content_sha256": "…"
}
```

| Field | Meaning |
|-------|---------|
| `generator` | everything needed to check out and rebuild: commit, cleanliness, toolchain, ISA + schema versions. A release dataset requires `git_dirty: false`. |
| `master_seed`, `seed_derivation`, `seed_indices` | the full seed story; nothing else is random |
| `trace` | tracer settings that change file contents |
| `corpus.programs[]` | one entry per program, with its family, split, and a hash of its source + inputs |
| `configs[]` | every config in the grid with the exact pass parameters used |
| `splits` | a copy of `splits/*.txt` (the files stay the authority; `datagen` fails if they disagree) |
| `counts`, `stats` | measured sizes and descriptive statistics; the source for the dataset-descriptives figure |
| `equivalence` | proof that the T0 == T1 == T2 check ran over every run |
| `content_sha256` | SHA-256 over the sorted list of `(relative path, file sha256)` of everything under `data/` and `splits/` |

(Numbers inside `counts`/`stats` in the example are illustrative placeholders, not measurements.)

## Leakage-safe splits BY FUNCTION

The split unit is the **program** (entry function + its private helpers). The assignment is fixed, written
to `dataset/splits/*.txt`, and never derived from a random shuffle (ADR-015):

| Split | Programs (16 / 4 / 4) |
|-------|-----------------------|
| **train** | `factorial_rec`, `ackermann`, `fib_iter`, `collatz_len`, `gcd`, `pow_by_squaring`, `sum_digits`, `reverse_digits`, `popcount`, `bit_length`, `is_prime`, `count_divisors`, `lcg_prng`, `fletcher16`, `traffic_fsm`, `tri_classify` |
| **val** | `isqrt_newton` (F2), `digital_root` (F4), `largest_prime_factor` (F6), `seq_detect_fsm` (F8) |
| **test** | `fib_rec` (F1), `mulmod_peasant` (F3), `bit_reverse8` (F5), `crc8_arith` (F7) |

Rationale for this particular assignment:

- **Stratified by family:** every family contributes two programs to train and one to val *or* test, so no
  split is dominated by one behavior and every held-out program has structural relatives in training.
- **The held-out member is the structurally "newest" one of its family** — binary instead of linear
  recursion (`fib_rec`), a helper call inside a nested loop (`crc8_arith`), nested instead of single loops
  (`digital_root`, `largest_prime_factor`) — so the test score is not flattered by near-clones.
- **Test covers the four mechanisms that matter most for the attack:** the call path, modular loops,
  fixed-count loops, and constant-heavy mixing code. Val covers the other four families.
- The canonical example (`gcd`) is in train, so examples in docs and the report never show test data.

Every `(config, seed, input)` sample inherits its program's split. `dataset/splits/*.txt` is the authority;
the harness refuses to emit a sample whose program is not in exactly one split.

This is the correct unit of generalization. A single program yields hundreds of `(seed, input)` samples;
if samples of one program landed in both train and test, a model could memorize that program instead of
learning the obfuscation. Splitting by program forces the question we actually care about: **does the
attack generalize to an unseen program?**

### Secondary protocol: leave-one-family-out (LOFO)

Four test programs are still few. To put a spread on the headline numbers, the classical models and the
single best sequence model per task are additionally evaluated with **8-fold leave-one-family-out
cross-validation**: in fold *k*, family *F_k* (3 programs) is the test set, family *F_((k mod 8)+1)* is the
validation set, and the remaining 18 programs are training data. Every program is a test program exactly
once; results are reported as mean ± standard deviation over the 8 folds. LOFO is strictly harder than
the fixed split (no relatives of the test family in training) and answers "does the attack generalize to
an unseen *kind* of program?". Folds are derived from `splits/families.json`, never from samples.

## Done when

1. The JSONL tracer emits a well-formed trace for every corpus function at T1 and T2.
2. `datagen` produces the full `dataset/` directory from `manifest.json`'s seeds in a single command.
3. `T0 == T1 == T2` results for every `(function, input, seed)` tuple.
4. `splits/{train,val,test}.txt` exist; the harness asserts every function appears in exactly one split.
5. The dataset regenerates identically given the same seeds (byte-for-byte reproducibility): two
   consecutive runs yield the same `content_sha256`.
6. `datagen --smoke` produces the smoke subset, and a schema check validates every `labels.json`,
   `meta.json`, and the manifest against their schema ids.
7. Every `(func_id, ip)` occurring in any trace joins to exactly one `labels.instructions[]` entry, and no
   dead-block uid occurs in any trace.

Estimated effort: about 1.5 working weeks (tracer 2 days, corpus + inputs 3 days — the first 12 programs
already exist from Phase 1 —, `datagen` + manifest + checks 3 days). See [08_roadmap.md](08_roadmap.md).
