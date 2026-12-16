# E12 · Instruction inference from toy VM traces

This comparison experiment studies minivm, a toy stack VM we built for research.
The context contains executions of a single protected build. Use the supplied
trace events and ISA reference as your evidence.

## Trace format

```text
# Each `# run <k>` starts an independent execution (k is the input index).
# One event per line, in execution order. Fields are space-separated.
# S fid depth ip op raw sp [stack] [locals]
# C fid depth [args]
# R fid depth [result]
# S is a pre-execution step, C a call, and R a return.
# fid is the numeric function ID, depth the call depth (entry = 0).
# ip is the function-relative byte offset and op is the physical opcode in decimal.
# raw contains hex operand bytes, or - if empty. sp is the pre-step stack depth.
# Lists use compact JSON with no spaces. Stack values are bottom first, locals start with parameters.
```

## Enabled protection passes

- Slot shuffling changes where local variables are stored.
- Junk adds computations whose results are unused.
- Bogus loops add iterations that preserve the function result.
- Stack noise adds operations that preserve the effective stack state.
- Opaque predicates add branches whose outcomes are predetermined.
- Instruction substitution replaces operations with equivalent sequences.
- Block transposition reorders blocks while preserving control flow.
- Control-flow flattening routes block transitions through a dispatcher.
- Constant encoding reconstructs constant values at runtime.
- Opcode permutation randomizes byte assignments for each build, and handler duplication can give an operation several aliases.

## Semantic operations

Operand kinds are listed in wire order. `U8`, `U16`, and `U24` are unsigned
integers of the indicated bit width. `Rel16` is a signed relative offset from
the end of the instruction. Multi-byte operands are big-endian. `-1` means the
stack effect is not statically specified.

| Mnemonic | Class | Operands | Pop | Push |
| --- | --- | --- | ---: | ---: |
| `VM_BACK` | call | U8 | -1 | 0 |
| `VM_BRF` | cf | Rel16 | 1 | 0 |
| `VM_BRT` | cf | Rel16 | 1 | 0 |
| `VM_COPY` | stack | — | -1 | -1 |
| `VM_DIFI` | arith | — | 2 | 1 |
| `VM_DROP` | stack | — | 1 | 0 |
| `VM_GOTO` | cf | Rel16 | 0 | 0 |
| `VM_IDLE` | misc | — | 0 | 0 |
| `VM_IMM` | stack | U24 | 0 | 1 |
| `VM_INVK` | call | U16, U8 | -1 | -1 |
| `VM_LAND` | logic | — | 2 | 1 |
| `VM_LDL` | stack | U24 | 0 | 1 |
| `VM_LNOT` | logic | — | 1 | 1 |
| `VM_LOR` | logic | — | 2 | 1 |
| `VM_NEGI` | arith | — | 1 | 1 |
| `VM_PRDI` | arith | — | 2 | 1 |
| `VM_QUOI` | arith | — | 2 | 1 |
| `VM_REMI` | arith | — | 2 | 1 |
| `VM_STL` | stack | U24 | 1 | 0 |
| `VM_STOP` | misc | — | 0 | 0 |
| `VM_SUMI` | arith | — | 2 | 1 |
| `VM_TEQ` | cmp | — | 2 | 1 |
| `VM_TGE` | cmp | — | 2 | 1 |
| `VM_TGT` | cmp | — | 2 | 1 |
| `VM_TLE` | cmp | — | 2 | 1 |
| `VM_TLT` | cmp | — | 2 | 1 |
| `VM_TNE` | cmp | — | 2 | 1 |

## Tasks

1. For every distinct opcode byte in the supplied trace, give the semantic
   operation and a confidence of `high`, `medium`, or `low`. Include one line of
   evidence per byte. Cite specific lines by run number and event-line number
   (count from 1 after the run marker), or quote distinctive lines and identify
   their run. Use `UNKNOWN` when the evidence is insufficient.
2. Identify instructions that execute as dummy code and have no effect on the
   function result. Use `(fid, ip)` pairs. Look for patterns such as unused
   computations and effects that cancel out in the trace.
3. Give pseudocode for the original function.

End your answer with one fenced `json` block in the following shape. Use decimal
strings for opcode and function ID keys, and integer byte offsets in `inserted_ips`.
Replace the placeholders and include every observed opcode byte. Put all evidence
and pseudocode before this block.

```json
{"opcodes":{"<byte>":{"op":"<VM_XXX or UNKNOWN>","confidence":"<high, medium, or low>"}},"inserted_ips":{"<fid>":[0]},"function_summary":"<one sentence>"}
```
