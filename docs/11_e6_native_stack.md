# E6 feasibility study: native recovery of the operand stack (L2/L3)

Status: feasibility study done 2026-12-06, before the full E6 (see `11_defender_oriented_experiments.md`,
E6). Builds on the native-trace pilot (ADR-033).

## Verdict

**Feasible, and exact on every run measured.** From a QEMU memory trace (loads and stores) of the
stripped linux/arm64 binary, an analyst who uses no symbols recovers, for every VM step, the stack
depth (L2), the full stack contents with their types, the locals, the call depth and the call/return
events (L3). Over 34 runs (the 16 pilot builds, two binaries, 207,390 VM steps) every recovered field
matches the VM tracer: depth, stack, top of stack, locals, call depth and call/return events are all at
1.000, no handler class fails, and for all 24 runs that also exist in `dataset_ladder` the
recovered event stream is identical to the dataset trace after the loader's visible-field filter. Any
model in `ml/` therefore produces the same output on native-recovered traces as on the VM traces.

For the follow-up defence work this means that **"hide the stack from the tracer" does not work as a defence
on this VM design.** For an attacker with a memory-access tracer, L2/L3 are as cheap to get as L0/L1.
Only a change to how the VM state is represented in memory can stop this attack (see *Implications*).

## What was measured

**Targets.** Both are stripped (`-ldflags="-s -w"`), `GOOS=linux GOARCH=arm64`, Go 1.26.2:

| target | what it is |
|---|---|
| `leak` | the pilot binary (`native_pilot/out/bin/nativerun_stripped`). The interpreter calls the (no-op) tracer on every step with a freshly allocated copy of the operand stack and of the locals (`runtime.go`, `OnStep(&Frame{… copyStack(fr.stack), copyStack(fr.locals) …})`). |
| `hard` | the same source built with a `go build -overlay` that skips the `OnStep` call when the tracer is `NoOpTracer`. This models a defender who has removed the per-step debug copy. The repository source is not changed; the overlay is generated under `native_pilot/out/e6/`. Its output matches the pilot binary (checked on `crc8_arith/full`, all 12 inputs). |

**Runs.** 4 test programs (`bit_reverse8`, `crc8_arith`, `fib_rec`, `mulmod_peasant`) × `plain`,
`permute`, `full`, `full_extended`, seed 0, input 4, plus `fib_rec/plain` input 8 (67 nested calls).
That makes 17 runs per target and 34 in total. Ground truth is the VM JSONL trace of the same build
and input written by the pilot (`vm_input=<i>.jsonl`), which is used only for scoring.

**Plugin.** `native_pilot/qemu/vmtrace.c` takes two new arguments: `wide=1` also records 8-byte loads
(a 16-byte access becomes two 8-byte records), and `stores=1` records stores of every size (tag `'S'`,
same 27-byte layout). Without these arguments the code path is the same as before: the same filter,
the same records, and only `B` and `L` records of 1, 2 and 4 bytes. A rerun cannot check byte
identity, because the Go runtime makes the native traces vary from run to run. Three runs of the old
plugin on the same build gave three different hashes and record counts that differed by about 1%. So the old plugin
(tagged temporarily for the check) and the new plugin were compared on fresh default traces of
`fib_rec/plain` input 0 instead. Both gave the same tags, the same sizes, and the same `find_fetch`
result (site and execution count).

## Analyst procedure (`ml/analysis/native_stack.py`)

S1 (fetch site and step segmentation) and S3 (operand bytes from the bytecode image) come unchanged
from the pilot. The new steps use only addresses and values from the trace. I read the VM source to
decide *what kind of* structure to look for, so the hypotheses come from the source. Every offset,
stride, field layout and decoding rule is a trace statistic learned per run, without supervision, on
the run's first 2,000 steps:

- **S4 virtual-PC cell.** Find the 8-byte load site whose value v satisfies `next fetch address − v =
  const`. That load reads the VM instruction pointer, and its address is the *context cell* F of the
  current VM frame. F changes on calls and returns.
- **S5 stack-pointer cell.** Find stores that write the previous value of their address ±1 (counters),
  located within ±256 bytes of F (F itself excluded). The most frequent offset is the depth cell. The
  depth before a step is that cell's value at the fetch.
- **S6 stack array.** On steps where the depth grows, match the stores against `P + s·d`, where P is an
  8-byte pointer loaded from `F + o` in the same step and d is the depth before the step. The `(o, s)`
  pair that explains the most such steps gives the array pointer and the slot stride. The store
  offsets inside a slot give the fields.
- **S7 decoding.** The field with the fewest distinct values is the type tag. For each tag value, the
  payload is the other field that varies most. A one-byte payload in {0, 1} is rendered as a boolean.
- **S8 locals.** Find steps with an operand u that move a slot between `Q + s·u` and the top of the
  stack, with equal field values (a local loaded and pushed, or popped and stored). These steps vote
  for the offset of Q. The locals count is the 8-byte cell right after Q (Go slice header).
- **S9 calls.** The interpreter frames live on the goroutine stack, and the Go runtime *moves* that
  stack when it grows. In `fib_rec` the context cell of a live frame jumped from `…eae908` to
  `…e7a908` in the middle of a function. A burst of ≥ 32 8-byte stores, each writing a value that was
  just loaded, at a constant distance δ is treated as a relocation, and every known context cell in the
  copied range moves by δ. A new context cell opens a VM call, and a return to an older one closes the
  calls above it. A function is named by its entry ip.
- **S10 events.** The recovered steps are written in the dataset schema (`fid, depth, ip, op, raw,
  stack, locals`), together with call/return events. A return carries the top n stack values of the
  frame's last step, where n is that step's operand. A nested call's arguments are the top
  `argc = d(call step) − d(next caller step) + n` values. The entry call's arguments are the input the
  analyst chose (A3). To join with `labels.json`, the analyst's function name (entry offset) is
  translated to the VM function index through the labels. This is an alignment for scoring, not a
  recovered fact.

A cell that was never observed reads as 0, because fresh Go heap memory is zeroed. Such reads are
counted as *fallbacks*.

## Results (`ml/results/analysis/native_stack_e6.json`)

| metric (min over 34 runs) | value |
|---|---|
| segmentation exact (steps found = VM steps) | 34/34 |
| virtual-PC site found before each fetch | 1.000 |
| stack depth accuracy (L2) | 1.000 |
| full stack exact (typed, int vs bool) | 1.000 |
| top-of-stack accuracy | 1.000 |
| locals exact | 1.000 |
| VM call depth accuracy | 1.000 |
| all visible step fields equal to the VM trace | 1.000 |
| call/return events equal (fid, depth, args, result) | 34/34 (230/230 calls) |
| equal to the `dataset_ladder` trace after `read_trace` (permute/full/full_extended) | 24/24 |
| handler classes with any depth or stack error | none |

The learned layout is the same in all 34 runs: depth cell `F+16`, array pointer `F+8`, stride 24,
fields `(0,8) (8,8) (16,1)`, tag at offset 0 with payload offset 8 for tag 0 and offset 16 for tag 1,
and locals pointer `F+32`. This is Go's `Value{Kind int; I64 int64; B bool}`, 24 bytes. ADR-033 says
the value struct is 16 bytes; that figure is wrong.

**How clear the evidence is.** On `full`/`full_extended` runs, the depth cell gets 1,642–1,720 votes
against a runner-up of ≤ 3, and the locals offset gets 310–360 votes against ≤ 1. The stride gets
698–752 votes against 448–536.

The stride on `plain`/`permute` is **ambiguous**. There the stack never grows past two values on a
push, so strides 24, 32 and 40 explain the evidence equally well. The tie is broken by taking the
smallest stride (packed slots), which is correct here. An analyst would instead learn the layout once
on a long run and reuse it, since the layout is a property of the binary and not of the build. This is
the only place where the procedure needs a rule that the trace does not decide.

**Obstacles and how they behaved.**

| obstacle | observation |
|---|---|
| Allocator and runtime noise | Full configs need 345–473 records per step on `hard` and 930–1,113 on `leak`. Over 99% of the records are unrelated to the VM state. Anchoring every search at the context cell F removes this noise completely. |
| Goroutine-stack relocation (GC moving memory) | There are 15–56 relocations per run on `hard`. Without S9's relocation tracking, the call depth fell to 0.04–0.31 on `fib_rec`; with it, the call depth is exact. On `leak`, the per-step locals copy also triggers the burst detector, up to 32,890 times. This does no harm, because no frame lies inside those ranges. |
| Value structs (24-byte, tagged) | Learned from the trace (S6/S7), with no Go type information. |
| Unobserved memory | There are up to 402,855 fallback cell reads per run on `hard` and ≤ 81 on `leak`. They are locals slots and fresh frame fields that were never written or read before. The Go allocator zeroes them with no recorded store, and on `leak` the per-step copy reads them anyway. Reading them as 0 was right every time. |
| The tracer copy in the pilot binary | It is not needed: `hard` and `leak` give identical results. Removing it cuts the trace volume to about 40% (1.12 GB vs 2.99 GB for the 17 runs per target) and changes nothing else. |
| Trace volume | `hard` with stores and wide loads is about as large as the pilot's loads-only trace of the pilot binary (1.12 GB vs 1.19 GB). |

**Cost of this study.** Tracing all 34 runs took 32 s wall in Docker on the workstation (4.1 GB). The
analysis took 70–78 s on one core, about 2 M records/s. There was no cloud use.

## Implications for the follow-up defence work (defence "hide the stack")

1. The capability ladder L0 → L3 collapses for a native attacker. The same memory-access trace and
   one minute of CPU give the full A1 view. The follow-up defence work should therefore treat L3 as the baseline
   attacker for this interpreter design. Hiding state from the VM's own trace interface has no effect
   on a DBI attacker. The `hard` binary, which has no trace hook at all, is recovered exactly.
2. **Randomising layout per build does not help by itself.** Every offset, the stride, the field
   order and the tag encoding are learned without supervision *per run*. Nothing transfers from
   training builds, so permuting struct fields or strides per build only changes the numbers the
   procedure finds.
3. The procedure relies on five properties, and each one is a lever for a memory-level defence:
   (a) the VM state sits at fixed offsets from one context cell, and the VPC is reloaded from memory
   every step and predicts the fetch address; (b) the depth is a ±1 counter; (c) slots are linear in
   the depth (`P + 24·d`); (d) values are in plaintext with a type tag; (e) a local and a stack slot
   hold *identical* bytes when moved. Defences that break them include an encoded or affine stack
   pointer, slot placement permuted per frame or per depth, **values masked with keys that change per
   execution or per step** (or split into shares), re-encoding on every local/stack move, and keeping
   the VPC and the top of stack in registers. Only (d)/(e) with keys that vary at runtime deny the
   *values*. An attacker would then need instruction-level data flow (register taint or symbolic
   execution of the handlers) instead of a memory trace. That is a qualitative step up in cost, but
   not an absolute barrier, since QEMU plugins can read registers.
4. Proposed defence protocol: use this procedure unchanged as a **regression attack**. A state-hiding
   defence counts only if it drives `depth_acc` / `stack_exact_acc` / `visible_step_match` in
   `native_stack_e6.json` well below 1.0. The next attacker step, an instruction-level data-flow
   model, is then measured against the defences that survive.

## Limitations (not verified)

- There is one interpreter design, one Go version (1.26.2), one architecture (arm64) and one compiler.
  A register-based VM, a VM written in C, or a different Go version would need the hypothesis class
  re-checked, though not necessarily new parameters.
- The hypothesis class (VPC cell, ±1 counter, indexed slot array, operand-indexed locals, Go slice
  header for the locals count, goroutine-stack relocation) was chosen after reading the source. It
  matches standard VM reverse-engineering practice (VPC identification as in Sharif et al.,
  *Automatic Reverse Engineering of Malware Emulators*, S&P 2009), but the procedure was not found
  blind.
- Only seed 0 and input 4 were run (plus `fib_rec/plain` input 8). The other 11 inputs and seeds 1–4
  were not traced.
- No ML model was run on the recovered events. Because the events are identical to the dataset
  traces after the loader filter, the model output is the same by construction. This was checked as
  equality of inputs, not by rerunning models.
- `plain` builds have no `dataset_ladder` counterpart. They were compared with the VM trace directly
  (all fields equal).

## Effort estimate for the full E6

Target: all 16 pilot builds × 12 inputs (seed 0). Native L2/L3 event streams go into a copy of the
dataset layout, and the existing models run end to end. Optionally the scope extends to the whole test
split (4 programs × 3 obfuscated configs × 5 seeds × 12 inputs = 720 runs, 12.05 M steps, counted
from `dataset_ladder`).

| item | estimate |
|---|---|
| Volume, 16 builds × 12 inputs | 1.75 M steps in the 144 obfuscated runs, plus 48 small `plain` runs. At about 370 records/step plus about 0.45 M records start-up per run, that is about 0.75 G records ≈ 20 GB on `hard` (about 50 GB on `leak`). **The traces must be streamed:** trace → analyse → write events → delete `.bin`. Peak disk is then about 1 GB per worker. |
| Compute, 16 builds × 12 inputs | About 6 min of analysis per target on one core (2 M records/s), plus 3–7 min of tracing. Under 30 min for both targets. $0. |
| Compute, whole test split (720 runs) | About 5 G records ≈ 40 min per target on one core, or about 6 min on 8 workers. $0, local. |
| Development | 0.5–1 day. (1) A streaming driver that runs per build and input, executes `qemu-aarch64 … stores=1,wide=1`, runs `native_stack` on that one trace, and deletes the trace. (2) Assemble the events into a `dataset_ladder`-shaped directory (`labels.json`, `splits/`, `manifest.json` copied, `trace.jsonl` replaced by the native events). (3) Run the existing L2/L3 random-forest evaluations (T2/T3/T1) on it and diff against the VM-trace numbers, which are expected to be identical. (4) Parallelise by run. |
| Risks | Longer runs (`fib_rec` input 8 under `full`: 25,606 steps) mean more relocations and possibly GC cycles. These were not seen to break anything but have not been tested. The `plain`/`permute` stride tie needs the layout pooled per binary. Memory use is bounded by the chunked replay; per-step bookkeeping of the layout learning is capped at 2,000 steps. |

## Reproduce

From the repository root. The Docker image comes from `native_pilot/qemu/Dockerfile`, and only the
plugin layer is rebuilt. Run `run_pilot.sh` first, because it deletes `native_pilot/out/`:

```bash
docker build -t minivm-qemu-plugin native_pilot/qemu
native_pilot/run_pilot.sh                     # builds, binaries, VM ground-truth traces (ADR-033)
native_pilot/e6_trace.sh                      # hard binary via overlay; 34 traces with stores=1,wide=1
PYTHONPATH=. ml/.venv/bin/python -m ml.analysis.native_stack --events-dir native_pilot/out/e6/events
PYTHONPATH=. ml/.venv/bin/python -m pytest -q ml/tests/test_native_stack.py
```

`RUNS="<program>/<config>:<input> …" native_pilot/e6_trace.sh` traces a different selection. The
analysis is deterministic given the traces. The traces themselves vary slightly from run to run
(Go runtime). The metrics were 1.000 on both tracing rounds made during development: a first
10-run subset, which was deleted, and the final 34 runs.

## Full E6

Status: done 2026-12-06 (ADR-036). The recovery runs end to end on every pilot build and input, on
both binaries. The recovered traces feed the trained classifiers, and they give the same results as
the VM traces.

### Scope and method changes

**Runs.** All 16 pilot builds (4 test programs × `plain`, `permute`, `full`, `full_extended`, seed 0)
× all 12 inputs × the two binaries (`leak`, `hard`; rebuilt as in the feasibility study) make
**384 runs** with 1,770,576 VM steps per binary. The ground truth is the VM JSONL trace of each run,
written by the host build of the same runtime.

**One layout per binary instead of one per run** (this fixes the slot-size ambiguity).
`calibrate` learns everything that is a property of the binary on four runs (the `full` builds,
input 0): the fetch and VPC sites, the depth cell, the array pointer, the slot stride, the fields,
the locals pointer and the value decoding. The votes are pooled stage by stage. The result is
frozen and used unchanged for all 192 runs of that binary. With the votes pooled, stride 24 is the
only stride with the maximum vote (1,457 of 1,457 growing steps, `stride_ties = [24]`), for both
binaries. The frozen fetch site also fixes a pilot limitation. Very short runs (6–28 steps:
`crc8_arith`, `fib_rec` and `mulmod_peasant` under `plain`/`permute` at input 0) lose their fetch to
start-up code when it is searched per run, and they are recovered exactly with the frozen site. The
learned layout is the same as in the feasibility study: depth `F+16`, array `F+8`, stride 24,
fields `(0,8) (8,8) (16,1)`, locals `F+32`, tag at offset 0.

**Streaming.** The shared disk dropped to about 30 GB free during the run because a concurrent
dataset generation was writing to it. To keep the 30 GB floor, the plugin now writes into the pipe
of `docker exec` (`out=/proc/self/fd/3`). `analyse_stream` recovers each run in a single pass over
that stream, with the layout frozen, so no trace reaches the disk. On three runs (`hard`
`fib_rec/full` input 4, `leak` `mulmod_peasant/full_extended` input 2, `hard` `crc8_arith/plain`
input 0) and on a synthetic trace (test), its result rows and event files are identical to the
batch functions. Of the 384 runs, 203 ran in file mode before the switch (trace → recover →
delete, at most two traces on disk) and 181 were streamed. That is 68.4 GB of native trace in
total, with the largest single run at 2.87 GB (`leak`, `fib_rec/full_extended` input 11, 114,944
steps). The 181 streamed runs, which include all the large ones, took 23 min 53 s wall. The analysis
process averaged 0.7 cores, and QEMU ran in a container limited to one CPU. Recovered events are written gzip-compressed.

### Results (`ml/results/analysis/native_stack_e6_full.json`)

| binary | config | runs | VM steps | depth | stack exact | top | locals | call depth | all visible fields | call/return events |
|---|---|---|---|---|---|---|---|---|---|---|
| hard | plain | 48 | 15,741 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 48/48 |
| hard | permute | 48 | 15,741 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 48/48 |
| hard | full | 48 | 721,524 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 48/48 |
| hard | full_extended | 48 | 1,017,570 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 48/48 |
| leak | (same four configs) | 192 | 1,770,576 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 192/192 |

All values are the minimum over runs, and the step-weighted means are also 1.000. Segmentation is
exact in 384/384 runs, the VPC site was found before every fetch, and 3,104/3,104 VM calls per
binary were recovered with their arguments and results. **Per handler class:** across all 18
semantic operations that occur, there is no depth, stack, locals or visible-field error on either
binary (`per_op` in the JSON).

**Obstacles at full scale.**
- On `full`/`full_extended`, runs need 336–2,393 records per step on `hard` and 890–2,919 on `leak`.
  Short runs reach the upper end because start-up records dominate them.
- Goroutine-stack relocations number 12–152 per run on `hard`. On `leak`, the per-step locals copy
  triggers up to 63,759 bursts.
- There are 12.75 M reads of never-observed cells as 0 on `hard` (7,254 on `leak`), and all of them
  were right.

### End-to-end model check (`ml/results/analysis/native_stack_e6_e2e.json`)

`ml.analysis.native_stack_full` writes the recovered events of every run whose config exists in
`dataset_ladder` (`permute`, `full`, `full_extended`; 4 programs × 12 inputs, per binary). They go
into a dataset-shaped directory, `native_pilot/out/e6/full/native_dataset/<binary>/`, holding
`manifest.json`, `splits/` and each input's `labels.json` copied from `dataset_ladder`, plus the
recovered `trace.jsonl.gz` with only the loader's visible fields.

`ml.analysis.native_e2e` trains the L3 random forests (defaults hyperparameters, training seed 1,
`n_jobs=2`) on the `dataset_ladder` training programs (all 5 build seeds). The training features
come from the existing behaviour cache, which is only read. Each forest is then applied to the
test builds (seed 0) twice, once with the dataset traces and once with the native traces. The
test features are recomputed from the traces in both cases.

| config | task | train rows | test rows | features equal | labels equal | predictions | score (VM = native) |
|---|---|---|---|---|---|---|---|
| permute | T2 | 1,349 | 75 | yes | yes | identical | macro-F1 0.899 |
| full | T2 | 1,960 | 98 | yes | yes | identical | macro-F1 0.983 |
| full_extended | T2 | 1,961 | 99 | yes | yes | identical | macro-F1 1.000 |
| full | T3 | 83,026 | 5,797 | yes | yes | decisions identical; probabilities within 2.2e-16 | F1 is_dummy 0.741, is_noise 0.990 |
| full_extended | T3 | 138,397 | 8,621 | yes | yes | decisions identical; probabilities within 4.4e-16 | F1 is_dummy 0.765, is_noise 0.990 |

The result is the same for `leak` and `hard`. For T3, the probabilities are not bit-identical. The
cause is the forest itself: its parallel `predict_proba` sums the tree outputs in an order that
depends on the threads. Predicting the *same* VM table twice differs by the same amount
(`vm_repeat_max_abs_diff` 2.2e-16 / 4.4e-16), and the feature matrices are bit-identical. T3
scores here are positive-class F1 at a fixed threshold of 0.5. They are not the headline T3
numbers, which use a threshold tuned on the validation programs; they serve only to compare the
two trace sources. T3 is not defined on `permute`, which has no inserted code.

**Conclusion.** For these 16 builds, an attacker with a QEMU memory trace of the stripped binary
gets exactly the L3 view that the dataset assumes, and with it exactly the predictions of the
trained classifiers. The capability ladder therefore gives no protection against a native
attacker on this interpreter. Implications 1–4 above stand, now on 384 runs instead of 34.

### Reproduce (full E6)

```bash
docker build -t minivm-qemu-plugin native_pilot/qemu
native_pilot/run_pilot.sh                     # builds, pilot binaries (deletes native_pilot/out/)
BUILD_ONLY=1 native_pilot/e6_trace.sh         # the hard binary (go build -overlay)
PYTHONPATH=. ml/.venv/bin/python -m ml.analysis.native_stack_full   # resumable (out/e6/full/rows.jsonl)
PYTHONPATH=. OMP_NUM_THREADS=2 ml/.venv/bin/python -m ml.analysis.native_e2e
PYTHONPATH=. ml/.venv/bin/python -m pytest -q ml/tests/test_native_stack.py
```

`native_stack_full` keeps finished runs in `native_pilot/out/e6/full/rows.jsonl` and the per-binary
layouts in `layouts.json`. Delete both for a clean rerun. The binaries embed VCS metadata
(`-buildvcs`), so a rebuild after a commit differs in a few bytes. The layout is learned per binary
and does not depend on this; the sites stayed at `0xe9ac8` (fetch) and `0xe9ab0` (VPC).

**Open points.**
- There is still one Go version, one architecture, one interpreter design, and seed 0 only.
- No neural model (Transformer) was run end to end. Its inputs are the same identical traces, so
  only its own nondeterminism could make a difference.
- The streaming mode was validated on three real runs and a synthetic one. The 203 runs done in file
  mode come from the batch functions, so both paths contribute to the results.

