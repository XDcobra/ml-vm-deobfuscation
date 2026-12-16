## 1. Opcode identification

I replayed the early part of run 0 (and spot-checked runs 9, 8, 4, 11, 2). The stack column is the pre-step stack and `sp` its depth, so each step's pop/push effect can be read from the next event. The build clearly uses handler duplication: several distinct bytes implement the same semantic operation (e.g. three different bytes all compute a sum).

| byte | op | conf | evidence |
| --- | --- | --- | --- |
| 23 | `VM_TLT` | high | run 0: `23 - 2 [578528,589841]` → `165 0003 1 [true]` (first < second), while `[760447,706209]` → false |
| 24 | `VM_STL` | high | run 0 line 4: `24 000009 1 [801485]`, and locals slot 9 becomes 801485 |
| 36 | `VM_BRF` | medium | run 0: `36 0bab 1 [false]` at ip 23 goes to ip 3013; `36 00b6 2 [1,true]` falls through |
| 50 | `VM_IDLE` | medium | `50 - 0 []` appears repeatedly with no stack/locals change |
| 65 | `VM_TNE` | medium | `65 - 2 [0,2]` → true, `65 - 2 [1,0]` → true |
| 79 | `VM_PRDI` | high | `79 - 2 [7,7]` → 49; `79 - 4 [10,17,17,17]` → 289 |
| 114 | `VM_SUMI` | high | run 0: `114 - 2 [-1425546459,1426347944]` → 801485 (sum) |
| 124 | `VM_TNE` | medium | `124 - 2 [3,0]` → true; `124 - 3 [4,5,0]` → true |
| 126 | `VM_DIFI` | high | `126 - 4 [10,17,289,17]` → 272 (=289−17) |
| 127 | `VM_GOTO` | high | `127 04e9` at ip 4771 → ip 6031 (4774+0x4e9 = 6031) |
| 132 | `VM_IDLE` | medium | no operand, no stack effect, appears at block starts |
| 149 | `VM_SUMI` | high | `149 - 3 [278284,9,278275]` → 278284 (9+278275) |
| 150 | `VM_TEQ` | high | `150 - 2 [0,0]` → true; `150 - 3 [2,0,0]` → true |
| 153 | `VM_LDL` | high | `153 000000` pushes locals[0] (run 8: 999) |
| 160 | `VM_BACK` | medium | final event `160 01 1 [2]` immediately before `R` |
| 163 | `VM_IDLE` | low | no operand, no stack effect, at block starts |
| 165 | `VM_BRF` | medium | `165 0052` at ip 1011 with false → ip 1096; `165 015a` with true falls through |
| 181 | `VM_GOTO` | high | `181 3e5d` at ip 1618 → ip 17587 |
| 188 | `VM_SUMI` | high | `188 - 5 [...,1222653842,-1222344943]` → 308899 |
| 192 | `VM_IMM` | high | `192 00018b` pushes one value; values are not locals (constant pool / encoded constants) |
| 211 | `VM_REMI` | high | `211 - 4 [10,17,272,2]` → 0 (272 mod 2) |
| 236 | `VM_IMM` | high | `236 0000c7`… pushes one constant each time (`[801485]` → `[801485,563774]`) |
| 241 | `VM_LDL` | high | `241 000009 0 []` pushes locals[9]=801485 |
| 248 | `VM_TEQ` | low | `248 - 2 [1,2]` → 0, `[3,0]` → true-like result |

Many other bytes occur in the trace; for those I could not isolate a discriminating stack effect, so they are `UNKNOWN`.

## 2. Dummy / opaque code

The computation from ip 0 up to the dispatcher chain is entirely independent of the arguments: run 0 `[0,0,7]`, run 9 `[50,0,11]`, run 8 `[999,998,997]` all reconstruct the same constant 801485 (e.g. run 0: `192 00018b`, `192 00018c`, `114` → 801485). Every subsequent test against that constant has a predetermined outcome, so those comparison/branch blocks are opaque predicates whose only role is to obscure control flow. Examples in fid 0: the block at ip 34 (`192 00018e`, `188`, `23`, `36`), the long chain starting at ip 3013, and the dispatch blocks at 4771 and 6031. Representative `(fid, ip)` pairs: `(0,34)`, `(0,1618)`, `(0,3013)`, `(0,4771)`, `(0,6031)`, `(0,8866)`, `(0,12275)`, `(0,17419)`.

## 3. Pseudocode

The original function is a recursive routine over three arguments, rewritten by the protection passes into a flattened state machine. Reconstructed shape:

```
def original(a, b, c):
    # constants are encoded and rebuilt with sums, then cached in a local
    h = decode(801485)
    # opaque-predicate chain: h is compared with many constants,
    # every branch outcome is fixed, so control always ends in the
    # same successor block
    if h == K1: pass
    if h <  K2: pass
    ...
    # the flattened dispatcher eventually calls itself on
    # derived values (deep recursion is visible in the trace)
    x = derive(a, b, c)
    r = original(x1, x2, x3)
    # post-processing and final return through VM_BACK
    return code(r)
```

The observed top-level returns are small codes (run 0 `[0,0,7]` → 0, run 9 → 1, run 8 → 2, run 4 → 13, run 11 → 21, run 2 → 21), consistent with a hash/dispatch routine rather than an arithmetic function of the arguments; the exact original expression is not recoverable from this trace alone.

```json
{"opcodes":{"23":{"op":"VM_TLT","confidence":"high"},"24":{"op":"VM_STL","confidence":"high"},"36":{"op":"VM_BRF","confidence":"medium"},"50":{"op":"VM_IDLE","confidence":"medium"},"65":{"op":"VM_TNE","confidence":"medium"},"79":{"op":"VM_PRDI","confidence":"high"},"114":{"op":"VM_SUMI","confidence":"high"},"124":{"op":"VM_TNE","confidence":"medium"},"126":{"op":"VM_DIFI","confidence":"high"},"127":{"op":"VM_GOTO","confidence":"high"},"132":{"op":"VM_IDLE","confidence":"medium"},"149":{"op":"VM_SUMI","confidence":"high"},"150":{"op":"VM_TEQ","confidence":"high"},"153":{"op":"VM_LDL","confidence":"high"},"160":{"op":"VM_BACK","confidence":"medium"},"163":{"op":"VM_IDLE","confidence":"low"},"165":{"op":"VM_BRF","confidence":"medium"},"181":{"op":"VM_GOTO","confidence":"high"},"188":{"op":"VM_SUMI","confidence":"high"},"192":{"op":"VM_IMM","confidence":"high"},"211":{"op":"VM_REMI","confidence":"high"},"236":{"op":"VM_IMM","confidence":"high"},"241":{"op":"VM_LDL","confidence":"high"},"248":{"op":"VM_TEQ","confidence":"low"}},"inserted_ips":{"0":[34,1618,3013,4771,6031,8866,12275,17419]},"function_summary":"A recursively self-calling, heavily obfuscated routine that rebuilds encoded constants, runs a flattened dispatcher full of opaque predicates, and returns a small integer code."}
```