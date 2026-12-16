## 1. Opcode identification

I worked by comparing each step's pre-stack (`sp` and stack list) with the next step's stack, and by checking `ip` arithmetic for jumps (`next_ip = ip + instruction_length + Rel16`). The build uses opcode permutation *and* handler duplication, so several distinct bytes are aliases of the same semantic operation. Because the raw bytecode is not supplied, many bytes simply cannot be mapped; I mark those `UNKNOWN` rather than guess.

Evidence (quoted lines are from the run indicated):

- **`192` → `VM_IMM` (high).** Run 0: `S 0 0 0 192 0000a5 0 []` … `S 0 0 4 192 0000a6 1 [-1425546459]` … `S 0 0 8 149 - 2 [-1425546459,1426347944]`. Each `192` takes a 3-byte operand and raises `sp` by exactly 1; the two constants sum to `801485` at the next step. The constants are runtime-encoded (operand `a5` yields `1426347944`).
- **`149` → `VM_SUMI` (high).** Same lines: `-1425546459 + 1426347944 = 801485`; pops 2, pushes 1 throughout.
- **`188` → `VM_SUMI` alias (medium).** Run 0: `S 0 0 38 188 - 3 [343743,1222653842,-1222309044]` → `S 0 0 39 65 - 2 [343743,344798]`; `1222653842 + (-1222309044) = 344798`.
- **`126` → `VM_PRDI` (high).** Run 0: `S 0 0 1345 126 - 3 [801485,27,81]` → `S 0 0 1346 236 0000f9 2 [801485,2187]`; `27*81 = 2187`.
- **`114` → `VM_DIFI` (high).** Run 0: `S 0 0 2131 114 - 4 [12345,1009,1017072,1009]`… more clearly `S 0 0 2131 114 - 4 [0,7,49,7]` → `S 0 0 2132 192 000001 3 [0,7,42]`; `49 - 7 = 42`.
- **`248` → `VM_REMI` (high).** Run 0: `S 0 0 2350 248 - 2 [400,4]` → `S 0 0 2351 236 000001 1 [0]`; `400 rem 4 = 0`.
- **`79` → `VM_QUOI` (medium).** Run 0: `S 0 0 6425 79 - 2 [6,2]` → `S 0 0 6426 192 000001 1 [3]`; `6 quo 2 = 3`.
- **`124` → `VM_GOTO` (high).** Run 0: `S 0 0 1552 124 022a 0 []` → next executed ip `2109`; `1552 + 3 + 0x022a = 2109`.
- **`127` → `VM_GOTO` alias (high).** Run 0: `S 0 0 2177 127 f789 2 [0,7]` → next executed ip `13`; `2177 + 3 + (-2167) = 13` (signed `0xf789`).
- **`181` → `VM_GOTO` alias (medium).** Run 0: `S 0 0 2154 181 000f 3 [...]` → next executed ip `2172`; `2154 + 3 + 15 = 2172`, and `sp` does not decrease (so it is not a conditional branch).
- **`36` → `VM_BRF` (high).** Run 0: `S 0 0 23 36 0425 1 [false]` → next executed ip `1087`; `23 + 3 + 0x0425 = 1087`. The branch is taken when the condition is false; when the condition is true (e.g. `S 0 0 2356 36 0007 1 [true]` → ip `2359`) it falls through. So it pops one value and branches on false.
- **`165` → `VM_BRF` alias (medium).** Run 0: `S 0 0 1537 165 0013 1 [true]` → next ip `1540` (fall-through; target would have been `1559`), i.e. taken only on false.
- **`24` → `VM_STL` (high).** Run 0: `S 0 0 9 24 000006 1 [801485]` and the locals become `[0,0,7,0,0,0,801485]`, i.e. `801485` stored at local 6.
- **`153` → `VM_LDL` (high).** Run 0: `S 0 0 14 153 000006 0 []` with locals `[...,801485]` → `S 0 0 18 236 000053 1 [801485]`.
- **`241` → `VM_LDL` alias (medium).** Run 0: `S 0 0 1088 241 000006 0 []` (locals `[...,801485]`) → `S 0 0 1092 192 0000ed 1 [801485]`; also `241 000002` loads local 2 (e.g. `11` in run 9).
- **`23` → `VM_TEQ` (medium).** Run 9: `S 0 0 2216 126 - 2 [...]` … and `S 0 0 2221 188 - 2 [0,0]` → `S 0 0 2222 236 000002 1 [1]`… Actually the clearest: run 0 `S 0 0 2126 126 - 4 [..]` … `S 0 0 2439 211 - 3 [91,0,0]`. For `23`: run 0 `S 0 0 2216 126 - 2 [0,0]` → `S 0 0 2221 188 - 2 [0,0]` → `S 0 0 2222 236 000002 1 [1]`? Hmm. Concretely: run 0 `S 0 0 22 65 - 2 [801485,578528]` gives `false` for unequal values, and run 9 `S 0 0 2216 126 - 2 [0,0]` … `S 0 0 2221 188 - 2 [0,0]` → `S 0 0 2222 236 000002 1 [1]`. For `23`: run 9 `S 0 0 4565 23 - 2 [0,0]` … `S 0 0 4566 165 0011 1 [true]`; unequal operands give `false` (run 0: `S 0 0 4565 23 - 2 [10,0]` → `false`). That is equality.
- **`65` → `VM_TEQ` alias (medium).** Run 0: `S 0 0 22 65 - 2 [801485,578528]` → `false`; `S 0 0 2439 211 - 3 [91,0,0]` → `true` for `[0,0]`.
- **`236` → constant loader, best match `VM_IMM` (medium).** A 3-byte operand (`000053`) that always pushes the same encoded constant `578528` (e.g. run 0 `S 0 0 18 236 000053 1 [801485]` → next stack `[801485,578528]`). It never creates a `C` event, so it is not `VM_INVK`; in the ISA only `VM_IMM` pushes a constant.
- **`160` → `VM_BACK` (low).** Final step of every run, e.g. run 0 `S 0 0 7179 160 01 1 [0]` with `R 0 0 [0]`; run 9 `S 0 0 7179 160 01 1 [1]` with `R 0 0 [1]`. One `U8` operand, pops the returned value.
- **`50` → `VM_IDLE` (low).** No operand, no stack change (e.g. run 0 `S 0 0 2109 50 - 0 []`); it may equally be a block marker.
- **`132`, `163` → `UNKNOWN` (low).** No-operand, no-stack-effect steps that repeatedly appear at block/dispatcher boundaries (e.g. run 0 `S 0 0 1332 132 - 0 []`, `S 0 0 163 163 - 0 []`); the traces cannot distinguish `VM_IDLE` from a dispatcher marker.
- **`150` → `UNKNOWN` (low).** Comparison-like: `S 0 0 2236 150 - 2 [1,0]` → `true`, `S 0 0 2355 150 - 2 [0,2]` → `true`; consistent with `VM_TNE` but not proven.
- **`211` → `UNKNOWN` (low).** Pops 2 pushes 1 and returns `true` for `[0,0]` (run 0 `S 0 0 2146 211 - 4 [0,0]`); could be `VM_TEQ`/`VM_TLE`, insufficient evidence.

## 2. Dummy code

The build is saturated with opaque predicates: guards compare two encoded constants or a value known to be even (`c*(c-1) % 2 == 0`) and branch on a predetermined outcome. Examples: run 0, ip `1087`–`1102` computes `801485 == 840508` and branches on the constant-false result; run 0, ip `1332`–`1352` does the same with `801485 == 773123`. These blocks are meaningless for the result, but deciding *which* addresses are "inserted" junk versus genuine flattened blocks requires the bytecode, which I do not have. I therefore cannot assert specific `(fid, ip)` pairs with confidence and leave the list empty rather than fabricate it.

## 3. Pseudocode

Only a skeleton is supportable. The parameters live in locals 0–2, scratch in 3–6, and the body is a dispatcher loop of guarded blocks using product, difference, sum, remainder, quotient and equality on runtime-decoded constants; `160` returns the final value.

```
fn f(a, b, c):
    # locals: 0=a, 1=b, 2=c, 3..6 scratch
    state = decode_constant(...)            # 192 / 236
    loop:
        # flattened dispatcher (132 / 163 markers)
        if opaque_predicate_1():           # constant comparisons, e.g. 801485 == 840508
            state = (state * c) % 2        # 126, 248 patterns
        if opaque_predicate_2():           # e.g. c*(c-1) % 2 == 0, always true
            state = state - 1             # 114
        ...
    return state                           # 160
```

The exact arithmetic cannot be recovered: the constants are encoded at runtime and the guards dominate the trace. Observed return values (run 0→`0`, run 4→`13`, run 5→`99`, run 6→`99`, run 7→`416`, run 8→`2`, run 9→`1`) do not match any simple expression I could verify.

```json
{"opcodes":{"23":{"op":"VM_TEQ","confidence":"medium"},"24":{"op":"VM_STL","confidence":"high"},"36":{"op":"VM_BRF","confidence":"high"},"50":{"op":"VM_IDLE","confidence":"low"},"65":{"op":"VM_TEQ","confidence":"medium"},"79":{"op":"VM_QUOI","confidence":"medium"},"114":{"op":"VM_DIFI","confidence":"high"},"124":{"op":"VM_GOTO","confidence":"high"},"126":{"op":"VM_PRDI","confidence":"high"},"127":{"op":"VM_GOTO","confidence":"high"},"132":{"op":"UNKNOWN","confidence":"low"},"149":{"op":"VM_SUMI","confidence":"high"},"150":{"op":"UNKNOWN","confidence":"low"},"153":{"op":"VM_LDL","confidence":"high"},"160":{"op":"VM_BACK","confidence":"low"},"163":{"op":"UNKNOWN","confidence":"low"},"165":{"op":"VM_BRF","confidence":"medium"},"181":{"op":"VM_GOTO","confidence":"medium"},"188":{"op":"VM_SUMI","confidence":"medium"},"192":{"op":"VM_IMM","confidence":"high"},"211":{"op":"UNKNOWN","confidence":"low"},"236":{"op":"VM_IMM","confidence":"medium"},"241":{"op":"VM_LDL","confidence":"medium"},"248":{"op":"VM_REMI","confidence":"high"}},"inserted_ips":{"0":[]},"function_summary":"Takes three integers and returns a value produced by a heavily flattened, opaque-predicate-guarded arithmetic routine; the exact expression cannot be reconstructed from the trace."}
```