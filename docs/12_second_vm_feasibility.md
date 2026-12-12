# 12 — Feasibility: SVM as the second VM (cross-VM control for future defence work)

Status: feasibility study, 2026-12-07. Read-only with respect to the main pipeline. Prototypes were run
on copies of the earlier study's repository in a scratch directory (paths in the appendix). This is not an
ADR. If the work is started, log an ADR and create `docs/10_cross-vm-svm.md` (ADR-019).

## Verdict

**Conditional GO, in reduced form, as follow-up defence work and not as Phase 7 of this project.** SVM can be made a
usable second target, but not as delivered. Three facts from the code and prototype runs drive the verdict:

1. **SVM does not randomise opcodes per build.** The physical opcode is the rank of the mnemonic among
   the mnemonics the program uses, in a fixed canonical order (`svm/assembler/index.js`, `instrs.sort`
   against the static `instructions` table). The client pushes handlers in the same fixed order
   (`svm/client/src/index.js`). Ten obfuscated seeds of one program produced the **identical** opcode
   table for each of the 8 ported programs (14 distinct tables over 88 builds, all ordered subsets of the
   same canonical list). The roadmap (Phase 7: "SVM has per-build handler permutation") and the
   report of the earlier study (§"Opcode Mapping": "permuted per build") are wrong on this point. As shipped,
   T2 is solved by the canonical order alone, and statically by reading the handler JavaScript in the
   client. A seeded handler permutation has to be **added** before T2 measures anything.
2. **The SVM obfuscator is unreliable and not reproducible.** `optfuscator` uses unseeded
   `Math.random()`, so every build differs. Over 10 seeds × 8 programs only 50 of 80 obfuscated builds
   reproduced the native output (`factorial_rec` 0/10, `reverse_digits` 0/10). Causes found: the
   `mul → div(1,b); div(a,·)` expansion is not exact for integers (wrong on 6.8 % of operand pairs in
   [−300, 300]²) and breaks recursion. The 30-line block shuffle crashes about 20 % of builds after
   the program has finished (with the shuffle disabled: 10/10 for gcd, collatz and factorial). The
   assembler turns every integer constant with |n| ≥ 2²³ into 0 (it registers each 4-byte constant as a
   pending label), which also breaks the **plain** build of `reverse_digits`. All three bugs are small and
   fixable, and seeding is a 10-line patch that was verified in the prototype (identical `.sobj` for equal seeds).
3. **Tracing and labels work with little effort.** The Jalangi2 tracer of the earlier study runs on current
   Node after an ES5 transpile (plain and obfuscated `gcd`, 0.5 s). A 60-line in-interpreter tracer
   (prototype) gives minivm-style per-step records (ip, physical opcode, decrypted operand bytes,
   registers, frame id, call depth) for all 8 ported programs. Ground truth for T2 is free
   (`instrs.txt`, line *i* = mnemonic of opcode *i*). Per-site labels need a provenance patch in
   `optfuscator`, about 2 days.

**Recommendation.** Do not run Phase 7 in this project. Its 1-week time box cannot absorb the repairs
and the missing randomisation (estimate (a) is about 10–12 PD). At the start of the follow-up defence work, run a
**3-day spike** with a hard gate (§8). If it passes, build the T2 + T3(noise) + L-level baseline on a
repaired, seeded and permuted SVM (estimate (b) is about 20–26 PD, T1 excluded). Phrase the claim as
"the findings are not specific to one VM implementation", not as "language-independent" (§7). If the
spike fails, the fallback is a second Go VM with a register design (§7, option A).

## 1. SVM architecture

| Aspect | Finding | Evidence |
|---|---|---|
| Machine model | **Register VM** ("register-pointer"): unbounded logical registers (assembler limit r0–r125), `r0` = PC, `r1` = call-stack array, `r2` = return value. Three-address form (`add a b dst`). JS-level variables live in `ctx.v` (`setvar`/`getvar`). | `svm/README.md`; `svm/assembler/index.js` (`Register > 125`); `svm/client/src/index.js` (`Context`) |
| ISA size | **61 mnemonics**, 11 of which are call arities (`call_0`…`call_10`). Families: arithmetic (5), boolean (3), bitwise (7), `mov`/`xchg`, JS interface (`global`, `getprop`, `setprop`, `in`, `delete`, `instanceof`, `typeof`), literals/constructors (`obj`, `arr`, `null`, `undefined`, `regex`, `true`, `false`, `protokeys`), comparisons (8), jumps (`jmp`, `jz`, `jnz`), variables, `context`, debug (`report`, `dump`), obfuscation (`nop`, `obf_pushx`). The ported int programs use 18–23 per build. | `instructions` table in `svm/assembler/index.js`; `instrs.txt` of the prototype builds |
| Encoding | Opcode is a varint holding the index into the compacted table. Operands are self-describing varints: register = `n<<4` (flag bit 1 = pointer), tag 2 = float64, 3 = NUL-terminated string, 4–7 = `true/false/null/undefined`, 8–11 = 1–4-byte signed int, labels = absolute 4-byte offsets. Bytecode is a **keyless rolling XOR** (40-byte blocks, key = XOR of the previous 4 plaintext bytes of the block), base64 with a custom alphabet, embedded as a string in the client JS. | `outValue`, `assemble`, `encrypt` in the assembler; `decrypt`, `readArg` in the client |
| Calls | No call/return opcodes. VM functions are host `Function` objects created from a JS source string (`call_1 … 'var lc = new …ct(…); …rc(lc); return lc.r[2];'`). An internal call pushes a frame object on `r1` and **replaces the register file** (`context r; setprop r 'r' newRegs`). A return pops it. Host calls (`console.log`) are `call_N` on a host function. | `build/out.sasm` of the prototype `gcd` |
| Per-build randomisation | **None for opcodes or handlers** (see Verdict 1). Random elements, all in `optfuscator` and unseeded: block shuffle order, number, position and length of overlap stubs. The XOR has no key. The production client build only minifies and mangles (Babel). | `svm/optfuscator/index.js` (`Math.random` ×3); identical `instrs.txt` over 10 seeds |
| Obfuscations (`optfuscator`) | (i) **Substitution**: `jmp → mov :L r0`, `gr → le` with swapped operands, `greq → leeq`. (ii) **Expansion**: `mul → div(1,b), div(a,t)`, `neq → eq + not`, `neq_typed → eq_typed + not`. (iii) Optimisations that also obscure: constant folding, constant inlining, "registerify" single-scope variables, useless-instruction removal. (iv) **Block shuffle**: 30-line chunks reordered and chained with `mov :shuffle_k r0`. (v) **Overlap stubs**: `mov :overlap_i r0; obf_pushx <len>; :overlap_i`, an anti-disassembly stub that is jumped over and **never executed**. There is no dummy/junk code that executes, no opaque predicates, no dispatcher flattening and no constant encoding. Roughly 7 % of the executed steps of obfuscated `gcd` are inserted (14 shuffle jumps, 25 overlap jumps, 49 `not` from expansion, out of 1,230 steps). | `optfuscator/index.js`; join of the prototype trace with `out.smap` |
| Plain vs obfuscated | `build_plain.sh` = compiler → assembler → preprocessor → client (no `optfuscator`). `build.sh` adds `optfuscator` and, with `--production`, the Babel minify preset for the client. | `svm/build*.sh`, `svm/docs/build_modes.md` |

The opcode mapping is a monotone function of the used subset. Even ignoring monotonicity, the
cross-program majority mnemonic per physical index is correct 50 % of the time over the 88 prototype
builds. A static analyst can do better still: the client is shipped as JavaScript, and handler *i*
reads `writeArg(ctx, readArg(ctx) % readArg(ctx))`. This is the SVM counterpart of ADR-039 (plain
decode table), and it is stronger there, because the handler semantics are readable source code.

## 2. Tracing

**What the tracer of the earlier study records** (`jalangi2/src/js/sample_analyses/svmTracer.js` together with
the hooks `captureTraceSnapshot` and `beginTraceHelper` that the earlier SVM study added to `svm/client/src/index.js`):
host-level Jalangi events (`call`, `write`, `putField`) inside `svm/client/index.js`. Each event is
tagged with `vmPc`, `opcodeIndex`, **`opcode` (the mnemonic, i.e. a label leak)**, the first 8
registers and the first 8 `ctx.v` entries, with objects reduced to `{type}`. Consecutive duplicates
are collapsed. Operand values are not recorded directly, because `invokeFun` (post) is not hooked and
the return values of `readArg` are lost. Frame identity is lost as well, since arrays become
`{type:"array", length}`.

**Prototype result.** Jalangi2 (bundled acorn/esotope) is ES5-only. The raw client fails to instrument
(`class Context`). After a Babel-6 `es2015` transpile (the same preset as the client's dev build),
plain `gcd` (2 inputs) yields 50,525 host events for 160 VM steps in 0.5 s. Obfuscated `gcd`
(12 inputs) yields 235,217 events for 1,231 steps. VM step counts agree with the prototype step tracer
(159 + final state, 1,230 + final state).

**Prototype step tracer** (`instrument.js`, about 60 lines, text patches on the preprocessed client).
It writes one JSON object per VM step **before execution**, in minivm-trace style:
`ip`, `op` (physical index), `raw` (decrypted operand bytes, hex), `regs` (r0–r31, objects as stable
ids), `frame` (id of the active register file), `depth` (`r1.length`), `nvars`, and a label field
`sem`. It runs on all 8 ported programs, plain and obfuscated. Joined with `out.smap`, every step
resolves to its `.sasm` line and the mnemonic matches `sem` (assertion in `join_smap.py`).

| Level (ADR-032) | minivm meaning | SVM equivalent | Jalangi tracer as is | Prototype tracer |
|---|---|---|---|---|
| L0 | ip + opcode byte | `vmPc` + opcode index | yes (drop `opcode`) | yes |
| L1 | + operand bytes | + decrypted operand varints (these reveal register vs constant kind via the tag, so they carry more than minivm's raw bytes) | no (only indirectly, via `write` events of `readArg` locals) | yes |
| L2 | + stack depth | no operand stack. Proposed analogue: register def/use sets without values (derivable from operands); optionally `depth` | partly | yes |
| L3 | + stack values + locals | register values + `ctx.v` | partly (8 + 8, objects typed) | yes (32 regs, object identity) |
| call/return | explicit events | **frame switch** (register-file identity changes) + `r1` length; host calls = `call_N` on a non-VM function | no | yes (`frame`, `depth`) |

**Consequence for the attacker hierarchy (ADR-038).** In SVM the interpreter is JavaScript shipped to
the analyst, so L3 is free through source-level instrumentation (Jalangi or a Proxy) no matter how the
interpreter is written. The "observation" axis (E6, native recovery) therefore collapses to its
strongest point. On SVM only the *value* of each level can be measured (Stufe A), not the cost of
obtaining it (Stufe B).

## 3. Labels

| Label | Available? | What is needed |
|---|---|---|
| T2 `semantic_op` per physical opcode per build | **Yes, free**: `build/instrs.txt` (line *i* = mnemonic of opcode *i*) | A labels shim (≈ 0.25 PD). It only becomes meaningful after a seeded per-build permutation is added: shuffle the canonical order in the assembler with the seed, write the permutation into the preprocessor flags, and push handlers in permuted order in the client (≈ 0.5–1 PD including a semantics test) |
| Per-site mnemonic | Yes: `out.smap` maps each byte offset to its `.sasm` line | none |
| T3 inserted/noise per executed site | Partly: shuffle and overlap jumps can be recognised by label prefix (`:shuffle_`, `:overlap_`); expansion products and substitutions cannot be told apart from original code | **Provenance in `optfuscator`**: carry an `origin` uid on each line array through `processInstruction` splices, the expansion rules and the shuffle, and emit a `labels.json` (`origin ∈ {orig, subst, expand, shuffle, overlap}`, `origin_uid`). ≈ 2 PD |
| T3 `is_dummy` (executed junk) | **Does not exist in SVM.** Overlap stubs never execute | One minivm-like insertion pass (junk and/or opaque predicates) in `optfuscator`, with labels and a semantics test. ≈ 2–3 PD per pass |
| T1 original IR | The plain `out.sasm` per function is the reference IR; the obfuscated one needs the provenance patch above | Normalisation is required: register renumbering, registerified variables and calling-convention plumbing dominate traces (54 % of plain `gcd` steps are object/call plumbing; 12–21 % for loop-heavy programs) |
| Function names / ids | `:func_<n>_<name>` labels in `.sasm` (label only) | none |

Leakage notes: drop `opcode`/`sem` and `.smap` text from model inputs. The `Function`-constructor
source string and the `ctx.v` keys (`ifunc_gcd`, `v_2`) are visible to the analyst and name the
functions. A loader whitelist has to blank them, analogous to `VISIBLE_FIELDS`.

## 4. Corpus port

The minivm corpus can be ported. **8 programs were ported in the prototype** (`gcd`, `factorial_rec`,
`fib_iter`, `collatz`, `reverse_digits`, `is_prime`, `tri_classify`, `crc8_arith`, 12 inputs each). All
compile, and all **plain** builds reproduce Node's native output except `reverse_digits`, which hits
the assembler constant bug. The native oracle comes for free: run the same `.js` file with `node`.

Porting rules:

- Integer division must be written `(a - a % b) / b`, which truncates toward zero and stays inside VM
  ops; `Math.trunc` would become a host call.
- JS numbers are doubles, so inputs must keep every intermediate value below 2⁵³. In the prototype,
  `factorial_rec` was capped at 18, `fib_iter` at 78, and `lcg_prng` (`seed·1103515245`) needs
  different constants or a modular-multiply helper, i.e. a different program.
- Bitwise ops are not used (corpus rule 2).

Effort for all 24 programs, an input driver that passes inputs per run without changing the bytecode
(e.g. through a `glob` property set by the harness), and a differential test: **≈ 2 PD**.

## 5. Which tasks transfer

- **T2: yes**, after adding the permutation. Without it T2 is trivial (§1). The behaviour vector
  (`ml/data/behavior.py`) is stack-centric and needs a register variant: operand kinds from tags,
  register def/use, written value vs read values for the arithmetic probes (easier on three-address
  code), and a control flag `next ip ≠ ip + len`, where in obfuscated builds a jump is a `mov` into `r0`.
  The class set is larger and JS-specific (`getprop`, `setprop`, `context`, `call_N`, …).
- **T3: only as `is_noise`** (shuffle/overlap jumps, expansion products) after the provenance patch.
  The interesting minivm question (executed junk, opaque predicates) needs new passes in SVM; then they
  are "minivm-like passes on SVM's VM", which limits the independence argument to VM design and language.
- **T1: not recommended.** The calling convention and JS object plumbing dominate the IR, register
  allocation differs between plain and obfuscated builds, and the payoff for the follow-up defence work (defences of
  T2/T3 links) is small.
- **Capability levels: L0–L3 can be defined** (§2). Only the value of a level can be measured, not the
  cost of obtaining it.
- **GNN/CFG**: possible (jumps are absolute labels), but not needed for the follow-up defence work question.

## 6. Defence portability (follow-up view)

| Defence | SVM effort | Notes |
|---|---|---|
| Opcode table protection / per-build permutation | 0.5–1 PD | No table exists. The mapping is the push order of the `instructions` array, and a seed-derived order is easy to add. The handler JS stays readable, so static recovery stays trivial unless the client itself is JS-obfuscated (a separate field) |
| Per-build handler behaviour diversity | 2–3 PD | Handlers are small closures in a text template. Generate variants in the preprocessor (operand-order swaps, `a - (-b)`, extra register traffic, randomised operand tags) |
| Passes without shared handlers (per-site or specialised handlers, superoperators) | 3–5 PD | Generate handler variants per build and let the assembler pick per site; the varint opcode space is unbounded |
| In-memory VM-state masking | 3–6 PD, weaker | Registers hold arbitrary JS values (numbers, strings, objects, functions). Only numbers can be masked arithmetically; objects need boxing. The analyst observes the interpreter at source level (Jalangi), so masking only helps if keys are not trivially co-located, which is hard in JS |
| Insertion passes (junk, opaque predicates, flattening) for T3 / E-experiments | 2–3 PD each | Needs the provenance patch first; each pass ships with a differential test against `node` |
| Re-running the attack per defence | 0.5–1 PD each | Once the harness exists |

## 7. Alternatives for the "second VM" goal

SVM differs from minivm in **host language** (JS vs Go), **source language** (JS vs Go subset),
**VM design** (register/three-address vs stack), **value model** (dynamic JS values vs int/bool),
**author**, **obfuscation set**, and **attacker vantage** (interpreter shipped as source vs native
binary). A positive transfer result supports "the attack methods are not specific to minivm". A
negative or different result cannot be attributed to language or to design, because both change at
once. "Not language-dependent" therefore needs a pair that changes only the language, and SVM does not
provide one.

The ML attacks consume VM-level traces through an adapter, so the host language mainly affects step 1
(obtaining the trace) and the value model. A claim about language is the weaker and less interesting
one for defences. Design is what the follow-up defence work changes.

| Option | Pros | Cons | Baseline effort (T2+T3+L) |
|---|---|---|---|
| **A. Second Go VM, register-based** (e.g. `minivm/regvm`: three-address ISA, threaded or direct-call dispatch, different encoding, reusing compiler frontend/IR, corpus, `datagen`, label schema, tracer schema) | Isolates **design** with everything else fixed. Exact int64 semantics. Defences port at low cost (shared passes on IR). Native step-1 experiments (E6) stay possible | Same author, so the "attacker and VM by one person" threat stays. Not independent | ≈ 12–18 PD |
| **B. SVM (this study)** | Third-party design, different language and value model, MIT licence, existing tooling from the earlier study and documentation | Confounded (above). Needs repairs plus added permutation and labels. Insertion passes would be our own. JS number semantics. L3 is free (no step-1 axis) | ≈ 20–26 PD |
| **C. Tigress (Virtualize transform, C)** | The de-facto academic benchmark for VM obfuscation. Rich per-build diversity (random ISA, dispatch variants, super-operators, operand encodings, nested VMs). Output is C source, so hooks and labels can be injected. C int64 matches the corpus exactly | Closed source (free academic licence); defences cannot be implemented inside it, only its built-in options used as defence analogues. Platform support must be checked (primarily Linux x86-64). Label extraction needs parsing of the generated C | ≈ 10–15 PD (attack baseline); defences: not portable |
| **D. Other open-source VM obfuscators** (e.g. LLVM-based xVMP; various JS "JSVMP" projects) | Independent authors. LLVM-based ones take C input | Maturity and maintenance vary and are unverified here. Same label and seed work as for SVM | not estimated |

A combination makes the strongest argument for the follow-up defence work: **A** to separate design from everything
else, and **B or C** as one fully independent external check. If only one is affordable, **B**
matches the stated goal (independent design *and* a place to implement defences). **C** is the more
credible external benchmark but cannot host defences.

## 8. Effort, risks, recommendation

Estimates are person-days for one developer who knows this repository, and they include
semantics/differential tests.

| Item | (a) T2 only | (b) T2 + T3(noise) + L-levels |
|---|---|---|
| Seed `optfuscator`; fix the assembler constant bug, the `mul` expansion and the shuffle crash (or disable the last two as configs) | 1–1.5 | 1–1.5 |
| Seeded handler permutation (assembler + preprocessor + client) | 0.5–1 | 0.5–1 |
| In-interpreter JSONL tracer (from the prototype) + visible-field whitelist | 1 | 1.5 |
| Corpus ports (24) + input driver + differential test | 2 | 2 |
| `datagen`-like harness (configs × seeds × inputs, manifest, double-run hash check) | 1.5 | 2 |
| Labels: T2 shim / `optfuscator` provenance + `labels.json` | 0.25 | 2 |
| Register variant of the behaviour vector + T2 features | 2–3 | 2–3 |
| T3 features (register dataflow D3) + sequence windows | — | 2–3 |
| One executed-junk pass so that `is_dummy` exists (optional but needed for a T3 comparable to minivm) | — | 2–3 |
| L0–L3 masking mapping (`visibility.py` analogue) | — | 1 |
| Runs, evaluation, write-up | 1.5 | 2.5 |
| **Total** | **≈ 10–12 PD** | **≈ 20–26 PD** (T1: +5 PD, not recommended) |

(c) Per-defence porting later: 0.5–1 PD (permutation/table) up to 3–6 PD (state masking), plus
0.5–1 PD per re-run (§6).

**Risks**

1. **Hidden SVM bugs.** Three were found in eight small programs. More may appear with the remaining
   16 programs or with new passes. Mitigation: differential test against `node` for every build, with
   failing builds counted and reported as in minivm (`--max-steps`, 0 skipped).
2. **Trivial T2 if the permutation is wrong or partial.** Mitigation: a test that the opcode table
   differs across seeds, and the analyst baselines (frequency-rank, canonical-order alignment).
3. **Confounded claim (§7).** Mitigation: phrase the claim as "not specific to one VM implementation";
   option A if design must be isolated.
4. **Our own passes on SVM reduce independence.** Mitigation: report SVM-native obfuscations
   (substitution, expansion, shuffle, overlap) separately from added passes.
5. **JS number semantics and trace content.** Values > 2⁵³, object-valued registers, and names leaking
   via `ctx.v` keys and `Function` source strings. Mitigation: input caps, typed placeholders, and a
   loader whitelist test.
6. **Old toolchain.** Babel 6, Jalangi2 ES5-only. It works on Node 24 (verified) but is fragile.
   Mitigation: pin versions in a lockfile and prefer the in-interpreter tracer over Jalangi.

**Go/no-go with time box.** No-go for Phase 7 in this project: (a) is two to three times the 1-week box,
and the roadmap's precondition "per-build handler permutation exists" is false. Go for a **3-day spike at
the start of the follow-up defence work**. The gate after day 3 requires all of the following:

- SVM seeded, with the constant bug fixed and the permutation added.
- 8 programs × {plain, SVM-native obfuscation} × 3 seeds build reproducibly.
- All builds pass the `node` differential test.
- Joined trace + T2 labels are produced in the minivm step schema.

If the gate fails, stop and switch to option A. If it passes, continue to (b) with a time box of 5 weeks.

## Appendix: prototype artefacts (scratch, not durable)

Directory: a session scratch folder (not kept)

- `svm/`, `jalangi2/`: copies of the earlier study's sources. `svm/optfuscator/index.js` is patched
  (`SVM_SEED` → mulberry32 instead of `Math.random`; `SVM_OFF` switches off individual rules, shuffle
  or overlap). The original is `index.orig.js`.
- `build_one.sh <svm> <prog.js> <outdir> plain|obf`: compiler → (optfuscator) → assembler → preprocessor.
  The preprocessed ES6 client runs directly on Node 24, without the Babel client build.
- `to_es5.js`: Babel-6 `es2015` transpile needed by Jalangi2.
- `instrument.js`: prototype step tracer (`SVM_STEP_TRACE=<file> node client_traced.js`).
- `join_smap.py`: joins a step trace with `out.smap` and classifies inserted steps.
- `progs/*.js`: the 8 ported corpus programs. `check_all.sh <n>`: plain + n seeded obfuscated builds
  vs native `node`. Result: `check_all_10.txt`.

Reproduce the Jalangi run:
`node jalangi2/src/js/commands/jalangi.js --inlineIID --inlineSource --analysis
jalangi2/src/js/sample_analyses/svmTracer.js <dir>/svm/client/index.js`. The client must be ES5 and the
path must contain `/svm/client/index.js`.
