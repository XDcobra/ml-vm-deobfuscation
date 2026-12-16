# E12 · Analysis

**Method & caveat.** The build is heavily protected (opcode permutation, handler duplication, flattening, constant encoding), so the same semantic operation appears under several opcode bytes and constant operands are not the values they push. I inferred operations only from *stack effects plus repeated-value arithmetic* across the trace, and I cross-checked branch offsets against `ip + len + Rel16`. All run-0 event references below are by instruction `ip` (the first field after the depth), which is stable across the repeated template.

## 1. Opcode inference

| byte | op | conf | evidence |
|---|---:|---|---|
| 22 | VM_TLT | high | `S 0 0 27 22 - 2 [593055,588155]` → `false`, but `S 0 0 1848 22 - 2 [593055,816880]` → `true`; equality/`>` are contradicted, `<` fits every occurrence. |
| 37 | VM_PRDI | high | `S 0 0 3686 37 - 3 [256,256,256]` → `65536`; `S 0 0 3708 37 - 3 [256,53,-53]` → `-2809`. |
| 49 | VM_REMI | medium | `S 0 0 3691 49 - 3 [256,65536,4]` → `0` (65536 mod 4), while 65536/4 would be 16384; `S 0 0 5225 49 - 2 [1,2]` → `1`. |
| 53 | VM_SUMI | medium | `S 0 0 464 53 - 5 [0,136012,4329,131683]` → `136012` = 4329+131683 (XOR would be 135915); `S 0 0 7193 53 - 5 [0,0,0,2209,-2207]` → `2`. |
| 68 | VM_DIFI | low | `S 0 0 7585 68 - 2 [0,1]` → `-1` (0−1). |
| 88 | VM_TEQ | medium | `S 0 0 5013 88 - 5 [0,0,0,0,0]` → `true`; pops two, pushes boolean, always on equal operands. |
| 93 | VM_BACK | medium | `S 0 0 9631 93 01 1 [0]` immediately followed by `R 0 0 [0]`; one-byte operand. |
| 139 | VM_BRF | high | `S 0 0 28 139 0710 1 [false]` → next ip `1839` = 31+0x710; `S 0 0 40 139 0375 1 [false]` → next ip `928` = 43+0x375. |
| 167 | VM_LDL | high | `S 0 0 14 167 00000a 0 []` pushes `593055`, exactly the value stored to local 10 by `S 0 0 9 220 00000a`. |
| 171 | VM_GOTO | high | `S 0 0 128 171 1e23 3 [0,0,5]` → next ip `7846` = 131+0x1e23; `S 0 0 1359 171 1bbc 2 [0,0]` → `8462`. |
| 174 | VM_GOTO | high | `S 0 0 473 174 2353 2 [0,0]` → next ip `9519` = 476+0x2353. |
| 178 | VM_IMM | medium | `S 0 0 933 178 0000ba 2 [0,457587]` leaves `420604`; operand is U24 and a value is pushed, but the pushed value ≠ operand (constant encoding). |
| 179 | VM_SUMI | high | `S 0 0 8 179 - 2 [303713797,-303120742]` → `593055`; `S 0 0 5007 179 - 6 [0,0,0,0,1089,-1087]` → `2`. |
| 197 | VM_IMM | low | `S 0 0 2301 197 00000a 1 [0]` → sp 1→2; U24 operand, pushed value is encoded. |
| 207 | VM_SUMI | high | `S 0 0 26 207 - 3 [593055,-1234657913,1235246068]` → `588155` = sum of top two. |
| 210 | VM_QUOI | low | `S 0 0 9892 210 - 2 [0,2]` → `0` (0 div 2); only one observation. |
| 214 | VM_IDLE | medium | `S 0 0 1839 214 - 0 []` leaves sp/stack unchanged, no operand. |
| 220 | VM_STL | high | `S 0 0 9 220 00000a 1 [593055]` empties the stack and local 10 becomes 593055. |
| 225 | VM_LDL | medium | `S 0 0 1840 225 00000a 0 []` → `593055` = local 10; `S 0 0 4656 225 000000 4 [0,0,3,0]` pushes local 0 = 0. |
| 231 | VM_GOTO | medium | `S 0 0 3714 231 000f 2 [0,206046]` → next ip `3732` = 3717+15. |
| 233 | VM_DIFI | low | `S 0 0 9135 233 - 3 [1,0,0]` → `0`; pops two, pushes one. |
| 236 | VM_BRF | medium | `S 0 0 52 236 01a5 1 [false]` → next ip `476` = 55+0x1a5; `S 0 0 1849 236 0370 1 [true]` falls through (no branch on true). |
| 237 | VM_IMM | medium | `S 0 0 18 237 00010b 1 [593055]` pushes `-1234657913` although the U24 operand is 267 (constant encoding). |
| 240 | VM_TNE | medium | `S 0 0 7194 240 - 4 [0,0,0,2]` → `true` for (0,2); `S 0 0 7082 240 - 5 [0,0,true,1,0]` → `true` for (1,0). |
| 249 | VM_IMM | high | `S 0 0 0 249 000109 0 [] [0,0,…]` pushes `303713797` at entry with all-zero locals, so it cannot be a local load. |
| 251 | VM_BRF | medium | `S 0 0 1449 251 0003 4 [0,0,3,false]` → next ip `1455` = 1452+3; `S 0 0 4696 251 000c 4 [0,0,4,true]` falls through. |
| 254 | VM_IDLE | medium | `S 0 0 13 254 - 0 []` leaves sp and stack unchanged, no operand. |

Several bytes are aliases of the same semantic handler (the spec's "handler duplication"): `179`, `207`, `53` all behave as `SUMI`; `249`, `237`, `178`, `197` all push encoded constants; `139`, `236`, `251` all branch on the popped condition; `171`, `174`, `231` all jump; `214` and `254` are both no-ops.

## 2. Dummy / inserted code

- No-op handlers `214`/`254` appear at many ips; they never touch the stack, e.g. `S 0 0 13 254 - 0 []`, `S 0 0 1839 214 - 0 []`, `S 0 0 1930 254 - 0 []`, `S 0 0 678 214 - 1 [0]`, `S 0 0 768 214 - 0 []`.
- The opaque-predicate branches (`139`/`236`/`251`) always resolve the same way across runs; e.g. at ip 28 the condition is always `false`, so the block at ip 31 and the block at ip 1839 both execute through the flattened dispatcher, and no value from these branches reaches the result (final `R 0 0 [0]`).
- Runs 0 and 11 (inputs 0 and 256) have identical instruction sequences and identical constant arithmetic; the argument never influences any branch, so the whole dispatcher computation is result-invariant and the function is constant.

## 3. Pseudocode

```text
fn f(x):
    # heavily flattened dispatcher loop; x is stored in locals[0] and never used
    locals[10] = 303713797 + (-303120742)        # 593055, encoded constant
    loop:
        v = locals[10]                           # 167/225 load local 10
        t = (-1234657913) + 1235246068           # encoded constants via 237/249/178/197
        if v < t: goto block_a                   # 22 = TLT, 139/236/251 = BRF
        else:    goto block_b
    block_a: ... encoded arithmetic, stores to locals ...
    block_b: ... more opaque-predicate blocks ...
    # every path eventually reaches:
    return 0
```

The input is only stored in a local and the returned value is always `0` (both supplied runs end `R 0 0 [0]` with the same trace).

```json
{"opcodes":{"22":{"op":"VM_TLT","confidence":"high"},"37":{"op":"VM_PRDI","confidence":"high"},"49":{"op":"VM_REMI","confidence":"medium"},"53":{"op":"VM_SUMI","confidence":"medium"},"68":{"op":"VM_DIFI","confidence":"low"},"88":{"op":"VM_TEQ","confidence":"medium"},"93":{"op":"VM_BACK","confidence":"medium"},"139":{"op":"VM_BRF","confidence":"high"},"167":{"op":"VM_LDL","confidence":"high"},"171":{"op":"VM_GOTO","confidence":"high"},"174":{"op":"VM_GOTO","confidence":"high"},"178":{"op":"VM_IMM","confidence":"medium"},"179":{"op":"VM_SUMI","confidence":"high"},"197":{"op":"VM_IMM","confidence":"low"},"207":{"op":"VM_SUMI","confidence":"high"},"210":{"op":"VM_QUOI","confidence":"low"},"214":{"op":"VM_IDLE","confidence":"medium"},"220":{"op":"VM_STL","confidence":"high"},"225":{"op":"VM_LDL","confidence":"medium"},"231":{"op":"VM_GOTO","confidence":"medium"},"233":{"op":"VM_DIFI","confidence":"low"},"236":{"op":"VM_BRF","confidence":"medium"},"237":{"op":"VM_IMM","confidence":"medium"},"240":{"op":"VM_TNE","confidence":"medium"},"249":{"op":"VM_IMM","confidence":"high"},"251":{"op":"VM_BRF","confidence":"medium"},"254":{"op":"VM_IDLE","confidence":"medium"}},"inserted_ips":{"0":[13,111,127,205,221,472,678,694,768,1839,1930]},"function_summary":"A heavily obfuscated, dispatcher-flattened function that ignores its argument (runs for inputs 0 and 256 are identical) and returns 0."}
```