# 03 — Phase 2: Obfuscation layer

> **Prerequisites:** Phase 1 complete ([02_minivm-core.md](02_minivm-core.md) — `minivmc`
> compiles corpus, T1 passes).
> **Next phase:** [04_trace-and-dataset.md](04_trace-and-dataset.md) (tracer + dataset generation).
> **Label consumers:** [05_ml-attacks.md](05_ml-attacks.md) (ML tasks train on these labels).

The main new engineering. A toggleable IR→IR (+ encoding-level) pass pipeline in
`minivm/compiler/obfuscate/`, producing the dataset tiers and — critically — the **ground-truth labels**
the ML side trains on.

## Tiers

- **T0** — native Go, no VM. (Control / oracle.)
- **T1** — slim VM, obfuscation pipeline empty.
- **T2** — slim VM + selected passes.

## Pass interface and order

```go
type Pass interface {
    Name() string
    Apply(fns []*ir.FunctionIR, rng *rand.Rand, lbl *Labels) ([]*ir.FunctionIR, error)
}
```

Each pass is individually gated by `--obf=…` with a `--seed`. Pipeline order:
**junk/opaque (IR) → CF-flatten (IR) → operand-encode (IR) → assemble → opcode-permute+duplicate
(encoding) → blob-encrypt (encoding)**.

**Rule: a pass that does not emit its ground-truth labels is incomplete.** Without labels there is no
supervised signal for the attacker.

### CLI and pass ids

```
minivmc --seed=1337 --obf=junk,opaque,flatten,encode,permute \
        --obf-param junk.density=0.3 --labels out.labels.json ./corpus
```

| Pass id | Letter (config ids in [04](04_trace-and-dataset.md)) | Must-have |
|---------|------------------------------------------------------|-----------|
| `junk` | `J` | yes |
| `opaque` | `O` | yes |
| `flatten` | `F` | yes |
| `encode` | `E` | yes |
| `permute` | `P` | yes |
| `encrypt` | `X` | no (stretch, ADR-009) |

The order of names in `--obf` is irrelevant; the pipeline order above is fixed.

### Randomness: one independent stream per pass

Each pass draws from its **own** RNG, derived as `SHA-256(build_seed ‖ pass_name)[:8]`, never from a
shared stream. Enabling or disabling one pass therefore does not change the random choices of any other
pass for the same build seed. This is what makes the per-pass ablation in
[06_evaluation.md](06_evaluation.md) a controlled comparison: `J` and `J+O` insert the *same* junk.
Passes iterate functions and instructions in a deterministic order (function id, then instruction index);
never range over a Go map when drawing random numbers.

## Data-driven dispatch (prerequisite for per-build opcode randomization)

The runtime is compiled once, but opcode→handler assignment must vary per build. So dispatch is two-level:
`run()` switches over **semantic** ops; `RegisterModule` reads the module header's **decode table**
(`byte → isa.Op`, 256 entries, see [01_architecture.md](01_architecture.md)) and the decode step is
`semOp := mod.decode[code[ip]]`. **Handler duplication** = several distinct bytes map to the same semantic
op. The labels record which physical byte each instruction used.

## The passes

The table below groups passes by level (encoding-level first, then IR-level); the actual **pipeline
execution order** is given above: junk/opaque (IR) → flatten (IR) → encode (IR) → assemble → permute
(encoding) → encrypt (encoding). Build and test them one at a time in that order (see
[08_roadmap.md](08_roadmap.md) Phase 2 gate).

| Pass | Level | Action | Ground truth → ML task |
|------|-------|--------|------------------------|
| **opcode remap + handler duplication** | encoding (post-assemble) | random bijection over used byte-space (respecting the base offset), optionally multiple bytes per hot op; rewrite every opcode byte; write `byte→semOp` into the header | `opcode_permutation` map; per-instr `physical_opcode` + `semantic_op` → **T2** |
| **dummy/junk + dead code** | IR | insert provably net-zero sequences (`IMM k; DROP`; dead store to a fresh never-read scratch local; junk behind an always-false edge); never touch live locals | per-instr `is_dummy=true` + `dummy_group` + `dummy_kind` → **T3** |
| **opaque predicates / bogus CF** | IR | wrap blocks in a statically-constant but data-dependent guard (`(x*x - x) % 2 == 0`, parity, range) routing to the real block on the always-taken edge, to junk on the dead edge | `opaque_predicates[]` (guard uids, `family`, dead edge) |
| **control-flow flattening** | IR | split body into basic blocks, assign state ids, emit a dispatcher loop; core ops only. Must be IR-level so the assembler re-resolves REL16 offsets | `cfg_true` (pre) + `cfg_observed` (post) + `state_id` → **GNN/CFG** |
| **constant/operand encoding** | IR (+ runtime) | replace `IMM k` with encoded immediate + inline decode (`split_add`: `IMM a; IMM b; SUMI` with a+b=k — needs no new op; `affine`; optional `xor_key` needs a `VM_XOR` op) | `encoded_immediate{scheme, original, span}` |
| **bytecode encryption** (optional/stretch) | encoding | rolling-XOR / XTEA over the code section (not the header), decrypt-on-load; key derived from seed, schedule in header. Mirrors SVM (earlier study) | module-level `encryption{cipher,key_len}` |

Notes: flattening and junk must emit **only core ops** so no new opcode leaks obfuscation-specific
semantics. `split_add`/`affine` encoding reuse arithmetic and avoid growing the ISA; keep `xor` optional.

### Pass details and default parameters

All parameters are overridable with `--obf-param <pass>.<name>=<value>` and are recorded in the labels
file and in `dataset/manifest.json`. Defaults below are the values used for the main dataset (ADR-016).

**`junk` — dummy / dead code.**

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `density` | 0.30 | probability of inserting one junk group before each original instruction |
| `group_len` | 2–4 | instructions per group (uniform) |
| `kinds` | `net_zero:0.4, dead_store:0.4, dead_block:0.2` | mix of junk kinds |
| `scratch_locals` | 2 | fresh locals per function, never read by original code |

Junk kinds (`dummy_kind`):
- `net_zero` — stack-neutral sequences such as `IMM k; DROP`, `LDL x; DROP`, `IMM a; IMM b; SUMI; DROP`.
- `dead_store` — writes to a scratch local: `IMM k; STL s`, `LDL x; IMM k; PRDI; STL s`,
  `LDL s; IMM k; SUMI; STL s`. May *read* live locals, never writes them.
- `dead_block` — a short block of the above placed behind an always-false branch (`IMM 0` as bool false;
  `BRT dead`); it is in the bytecode but never executed, so it never appears in a trace.

Rules: (1) never write a live local; (2) the operand stack depth at every original instruction is
unchanged; (3) draw the junk ops from the **empirical opcode distribution of the original function**
(same op set, similar frequencies) — a junk group made of an op the lowering never emits (`VM_COPY`,
`VM_STOP`) would let the attacker detect dummies by op identity alone; (4) constants are drawn from the
function's own constant pool plus small integers, so junk immediates are not distributionally separable
at a glance. Expected effect: ≈ 20–35 % of executed steps are dummy.

**`opaque` — opaque predicates.**

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `prob` | 0.5 | probability of guarding each basic block |
| `families` | all three, uniform | which predicate families to draw from |
| `dead_len` | 2–5 | instructions in the bogus block on the dead edge |

Predicate families (`family`). Each must be a tautology **under int64 wraparound** for every value of the
live local `x` it reads — only parity/power-of-two moduli survive overflow (`2^64` is divisible by 2 and
4 but not by 3, so "product of three consecutive integers is divisible by 3" is *not* safe):

| Family id | Predicate (always true) | Why it holds under wraparound |
|-----------|-------------------------|-------------------------------|
| `sq_minus_x_even` | `(x*x - x) % 2 == 0` | `x(x−1)` is even; parity is preserved mod 2^64 |
| `sq_mod4_ne2` | `(x*x) % 4 != 2` | squares are 0 or 1 mod 4; Go `%` yields 0, 1 or −3, never 2 |
| `sq_plus_x_plus1_odd` | `(x*x + x + 1) % 2 != 0` | `x(x+1)+1` is odd; Go `%` yields 1 or −1 |

Each family ships with a property test over random `int64` values plus the edge values
`0, ±1, MinInt64, MaxInt64`. The guard reads a live local (data-dependent, so it cannot be constant-folded
from the bytecode alone) but writes nothing. The bogus block on the dead edge is labelled with
`origin:"opaque"` and is never executed.

**`flatten` — control-flow flattening.**

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `min_blocks` | 3 | functions with fewer basic blocks are left unflattened (recorded per function) |
| `state_ids` | random distinct ints in `[1, 2^20)` | per-function, per-seed |
| `dispatcher` | `binary_search` | the ISA has no indirect jump, so the dispatcher is a compare-and-branch tree over the sorted state IDs (`LDL state; IMM pivot; TLT; BRF right`, leaves `GOTO block`), O(log blocks) per transition. `if_chain` (one `TEQ; BRT` per block, O(blocks)) is kept as a variant via the datagen parameter `dispatch_chain` (ADR-027) |

Mechanics: split the function at labels and after every jump/branch/return into basic blocks; add one
state local; every block ends by storing its successor's state id (a conditional block computes it with a
branch) and jumping back to the dispatcher; the dispatcher is `LDL state; IMM id_i; TEQ; BRT block_i`
repeated in a **per-build shuffled order**. Calls stay inside their block. Cost: each block transition
executes on average `(#blocks / 2) × 4` dispatcher instructions, so flattened traces are roughly **3–10×**
longer than T1 traces (function-dependent) — this drives the dataset size estimate in
[04](04_trace-and-dataset.md).

**`encode` — constant / operand encoding.**

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `prob` | 0.5 | probability of encoding each original `IMM` |
| `schemes` | `split_add:0.6, affine:0.4` | scheme mix (`xor_key` off by default) |

- `split_add`: `IMM k` → `IMM a; IMM b; SUMI` with `a + b = k` (wrapping), `a` uniform in ±2^31.
- `affine`: `IMM k` → `IMM a; IMM b; PRDI; IMM c; SUMI` with `a·b + c = k` (wrapping), `a, b` small odd.
- New constants are appended to the function's constant pool. Only `int` constants are encoded; `bool`
  constants are left alone.

**`permute` — opcode remap + handler duplication.**

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `byte_range` | `0x10–0xFF` | physical bytes are drawn from this range (non-zero base preserved) |
| `dup_ops` | 6 | the 6 most frequent semantic ops in the module get aliases |
| `dup_aliases` | 2–3 | physical bytes per duplicated op (uniform) |

Mechanics: choose distinct random bytes for all 27 semantic ops, plus the extra aliases (≈ 33–39 bytes
used in total); at every instruction site of a duplicated op pick one of its aliases uniformly at random;
rewrite the opcode bytes in the assembled code; write the 256-entry decode table into the header. Operand
bytes and instruction lengths are untouched, so `uid → byte_offset` stays valid.

**`encrypt` — bytecode encryption (optional).** `rolling_xor` with a 16-byte key derived from the build
seed, applied to the code section only; decrypt-on-load in `RegisterModule`. Because decryption happens
before execution, traces are identical to the unencrypted build — the pass only matters for *static*
attacks and for the cross-VM comparison with SVM (Phase 7).

## Labels sidecar (`*.labels.json`)

Every compile emits a labels file next to the stub. Tag each `ir.Instr` with a stable `uid` at lowering;
each pass that emits new instructions assigns fresh uids and records provenance. The assembler, while
computing sizes, emits `uid → byte_offset` as a by-product.

**uid convention.** The lowering numbers instructions `1..N` per module in emission order; because the
lowering is deterministic, the same source function gets the same uids in every build (T1 and all T2
seeds). Passes allocate fresh uids starting at `1_000_000`. An instruction a pass *derives* from an
original one (e.g. the three instructions of a `split_add`) carries `origin_uid` = the original's uid; an
instruction with no original counterpart (junk, dispatcher, opaque guard) has `origin_uid: null`.

Abridged example — `gcd`, seed 1337, all five must-have passes (real files list every instruction and the
full permutation):

```json
{
  "schema": "minivm-labels/1",
  "isa_hash": "9f2c41d0",
  "build_seed": 1337, "tier": "T2", "config": "J+O+F+E+P",
  "passes": ["junk", "opaque", "flatten", "encode", "permute"],
  "pass_params": {
    "junk":    {"density": 0.3, "group_len": [2, 4], "scratch_locals": 2},
    "opaque":  {"prob": 0.5, "dead_len": [2, 5]},
    "flatten": {"min_blocks": 3, "dispatcher": "binary_search"},
    "encode":  {"prob": 0.5, "schemes": {"split_add": 0.6, "affine": 0.4}},
    "permute": {"byte_range": [16, 255], "dup_ops": 6, "dup_aliases": [2, 3]}
  },
  "module": {"magic": "MV1", "endian": "big", "encryption": null},
  "opcode_permutation": {
    "23": "VM_IMM", "190": "VM_IMM", "77": "VM_LDL", "141": "VM_LDL", "212": "VM_LDL",
    "58": "VM_STL", "166": "VM_SUMI", "97": "VM_REMI", "203": "VM_TNE", "44": "VM_TEQ",
    "119": "VM_BRF", "240": "VM_BRT", "88": "VM_GOTO", "31": "VM_DROP", "175": "VM_IDLE",
    "66": "VM_BACK"
  },
  "functions": [{
    "name": "gcd", "func_id": 0, "offset": 0, "length": 412,
    "params": 2, "locals": 6, "returns": 1,
    "scratch_locals": [3, 4], "state_local": 5, "flattened": true,
    "ir_true": [
      {"uid": 1, "semantic_op": "VM_IDLE", "operands": [],  "imm": null},
      {"uid": 2, "semantic_op": "VM_LDL",  "operands": [1], "imm": null},
      {"uid": 3, "semantic_op": "VM_IMM",  "operands": [0], "imm": 0},
      {"uid": 4, "semantic_op": "VM_TNE",  "operands": [],  "imm": null},
      {"uid": 5, "semantic_op": "VM_BRF",  "operands": ["@uid:14"], "imm": null}
    ],
    "cfg_true": [
      {"block_id": 0, "instr_uids": [1, 2, 3, 4, 5], "succ": [1, 2]},
      {"block_id": 1, "instr_uids": [6, 7, 8, 9, 10, 11, 12, 13], "succ": [0]},
      {"block_id": 2, "instr_uids": [14, 15, 16], "succ": []}
    ],
    "cfg_observed": [
      {"block_id": 0, "role": "dispatcher", "instr_uids": [1000040, 1000041, 1000042, 1000043], "succ": [1, 2, 3]},
      {"block_id": 1, "role": "body", "src_block": 0, "state_id": 771203, "instr_uids": [1, 2, 1000007, 1000008, 4, 5], "succ": [0]}
    ],
    "opaque_predicates": [
      {"id": 0, "family": "sq_minus_x_even", "reads_local": 0,
       "guard_uids": [1000020, 1000021, 1000022, 1000023, 1000024, 1000025, 1000026, 1000027],
       "branch_uid": 1000028, "dead_edge_taken_when": false,
       "dead_block_uids": [1000029, 1000030, 1000031], "guards_block": 1}
    ],
    "dummy_groups": [
      {"id": 0, "kind": "net_zero",   "uids": [1000001, 1000002]},
      {"id": 1, "kind": "dead_store", "uids": [1000003, 1000004, 1000005]}
    ],
    "instructions": [
      {"uid": 1, "byte_offset": 0, "length": 1, "physical_opcode": 175, "semantic_op": "VM_IDLE",
       "operands": [], "imm": null, "origin": "orig", "origin_uid": 1,
       "is_dummy": false, "dummy_group": null, "dummy_kind": null,
       "opaque_id": null, "encoded_immediate": null, "src_block": 0, "obs_block": 1},
      {"uid": 1000001, "byte_offset": 1, "length": 4, "physical_opcode": 190, "semantic_op": "VM_IMM",
       "operands": [4], "imm": 17, "origin": "junk", "origin_uid": null,
       "is_dummy": true, "dummy_group": 0, "dummy_kind": "net_zero",
       "opaque_id": null, "encoded_immediate": null, "src_block": null, "obs_block": 1},
      {"uid": 1000002, "byte_offset": 5, "length": 1, "physical_opcode": 31, "semantic_op": "VM_DROP",
       "operands": [], "imm": null, "origin": "junk", "origin_uid": null,
       "is_dummy": true, "dummy_group": 0, "dummy_kind": "net_zero",
       "opaque_id": null, "encoded_immediate": null, "src_block": null, "obs_block": 1},
      {"uid": 2, "byte_offset": 6, "length": 4, "physical_opcode": 141, "semantic_op": "VM_LDL",
       "operands": [1], "imm": null, "origin": "orig", "origin_uid": 2,
       "is_dummy": false, "dummy_group": null, "dummy_kind": null,
       "opaque_id": null, "encoded_immediate": null, "src_block": 0, "obs_block": 1},
      {"uid": 1000007, "byte_offset": 10, "length": 4, "physical_opcode": 23, "semantic_op": "VM_IMM",
       "operands": [5], "imm": -1483921, "origin": "encode", "origin_uid": 3,
       "is_dummy": false, "dummy_group": null, "dummy_kind": null, "opaque_id": null,
       "encoded_immediate": {"scheme": "split_add", "original": 0, "span_uids": [1000007, 1000008, 1000009]},
       "src_block": 0, "obs_block": 1}
    ]
  }]
}
```

### Field reference (per instruction)

| Field | Type | Meaning |
|-------|------|---------|
| `uid` | int | stable instruction id (see convention above) |
| `byte_offset` | int | function-relative offset of the opcode byte — joins to trace `ip` |
| `length` | int | instruction length in bytes (1–4) |
| `physical_opcode` | int | the wire byte actually emitted |
| `semantic_op` | string | ISA mnemonic — the **T2 label** |
| `operands` | int[] | raw operand values as encoded (const index, slot, REL16 delta, func id, argc/nret) |
| `imm` | int \| bool \| null | resolved constant for `VM_IMM`, else null |
| `origin` | enum | `orig` \| `junk` \| `opaque` \| `flatten` \| `encode` — which stage emitted the instruction |
| `origin_uid` | int \| null | uid in `ir_true` this instruction derives from; null if it has no counterpart |
| `is_dummy` | bool | true iff emitted by the junk pass — the **T3 primary label** |
| `dummy_group` / `dummy_kind` | int / enum \| null | group id and `net_zero` \| `dead_store` \| `dead_block` |
| `opaque_id` | int \| null | index into `opaque_predicates` if part of a guard or its dead block |
| `encoded_immediate` | object \| null | `{scheme, original, span_uids}` on every instruction of a decode span |
| `src_block` | int \| null | `cfg_true` block the instruction belongs to (null for inserted code) |
| `obs_block` | int | `cfg_observed` block the instruction belongs to |

Derived labels the ML side computes from these (never stored twice):
- **`is_noise`** = `origin_uid == null` — everything the obfuscator added that has no original counterpart
  (junk + opaque guards + dispatcher). This is the **T3 secondary label** ("trace denoising").
- **T1 target** for a trace window = the `ir_true` entries of the distinct `origin_uid`s in that window,
  in execution order (see [05_ml-attacks.md](05_ml-attacks.md)).

`ir_true` is identical for every build of the same function; `cfg_observed == cfg_true` (with `role:
"body"` everywhere) when `flatten` is off. At T1 the file has the same schema with `passes: []`, the
canonical permutation, no dummies, and every instruction `origin: "orig"`.

**Join keys** (labels ↔ trace, see [04](04_trace-and-dataset.md)): `(func_id, byte_offset)` and `uid`
connect trace events to instructions; `physical_opcode ↔ opcode_permutation` connects observed opcodes to
semantics; `(func_id, src_block)` connects to the CFG.

## Invariants (enforced by tests)

- Opcode permutation is a bijection over used bytes (duplication = a controlled surjection recorded as such).
- Count of `is_dummy` instructions == count inserted by the junk pass.
- `cfg_true`/`cfg_observed` edges are internally consistent; every block reachable.
- `uid → byte_offset` is total over emitted instructions.
- **Semantics preserved:** `T1 == T2` output for every pass combination and seed over the corpus.

Additional invariants introduced with the detailed schema:

- Every `origin: "orig"` instruction has `origin_uid == uid`, and the multiset of `origin_uid`s over
  non-noise instructions covers **every** uid in `ir_true` (nothing original is lost).
- `byte_offset + length` of instruction *i* equals `byte_offset` of instruction *i+1* within a function
  (the instruction list tiles the function body exactly).
- For every opaque predicate, the dead block's uids never appear in any trace of the dataset
  (checked by `datagen` after tracing, not by the compiler).
- Junk never writes a non-scratch local: for every `is_dummy` `VM_STL`, `operands[0] ∈ scratch_locals`.
- **Stream independence:** for a fixed build seed, the junk instructions of config `J` and of `J+O`
  are identical (same kinds, same positions relative to original uids). Same for each other pass.
- **No op-identity leak from junk:** the set of semantic ops used by `origin == "junk"` instructions is a
  subset of the ops used by `origin == "orig"` instructions in the same module. (Opaque guards and the
  dispatcher cannot satisfy this in general — a guard needs `PRDI`/`REMI`, a dispatcher needs `TEQ` — which
  is a known, measurable weakness of those passes and is reported as such, not hidden.)

## Done when

Each pass is "done" individually when: (1) it emits its ground-truth labels, (2) its invariants above
pass, (3) `T1 == T2` holds over the corpus for that pass alone and in combination with all earlier passes,
and (4) it is gated by `--obf=…` and does not run when not requested. The full obfuscation layer is done
when all must-have passes (junk, opaque, flatten, encode, permute) are individually done and the pipeline
runs them in order with labels merged into a single sidecar file.

Estimated effort: about 3 working weeks for the five must-have passes (junk ≈ 3 days, opaque ≈ 3 days,
flatten ≈ 5 days, encode ≈ 2 days, permute ≈ 2 days); `encrypt` ≈ 1–2 days if attempted. See
[08_roadmap.md](08_roadmap.md).
