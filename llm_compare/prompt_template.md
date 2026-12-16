# E12 · Instruction inference from toy VM traces

This comparison experiment studies minivm, a toy stack VM we built for research.
The context contains executions of a single protected build. Use the supplied
trace events and ISA reference as your evidence.

## Trace format

```text
{{TRACE_HEADER}}
```

## Enabled protection passes

{{PASSES}}

## Semantic operations

Operand kinds are listed in wire order. `U8`, `U16`, and `U24` are unsigned
integers of the indicated bit width. `Rel16` is a signed relative offset from
the end of the instruction. Multi-byte operands are big-endian. `-1` means the
stack effect is not statically specified.

{{ISA_TABLE}}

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
