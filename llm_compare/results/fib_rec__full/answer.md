## 1. Opcode map

The traces are self-similar (the same function `fid 0` recurses), so the mapping below is derived from the invariant patterns that repeat at every call depth and every run.

| byte | op | conf | evidence |
| --- | --- | --- | --- |
| 208 | `VM_IMM` | high | Always carries a `U24` operand and increases `sp` by 1 with no inputs, e.g. run 0 `S 0 0 18 208 000011 1 [553351]` pushes `411061`; run 2 `208 000023` pushes `932506`. The same operand always yields the same constant in every run (constant encoding). |
| 49 | `VM_IMM` | medium | Same shape as 208 (`U24` operand, `+1`): run 0 `S 0 0 200 49 000010 1 [553351]` leaves `[553351,497433]` at ip 204. The operand range is not a local index (e.g. `0x10`), which rules out `LDL`. |
| 214 | `VM_SUMI` | high | run 0 `S 0 0 8 214 - 2 [-1501706175,1502259526]` → `553351`; `-1501706175 + 1502259526 = 553351`. |
| 198 | `VM_SUMI` | high | run 0 `S 0 0 191 198 - 3 [553351,763979037,-763183798]` → `[553351,795239]`; `763979037 + (-763183798) = 795239`. |
| 36 | `VM_PRDI` | high | run 10 `S 0 0 381 36 - 2 [9,9]` → next line `[81]`; run 0 `S 0 0 250 36 - 3 [553351,-57,-67]` → `3819 = (-57)*(-67)`. |
| 200 | `VM_DIFI` | high | run 2 `S 0 2 781 200 - 2 [2,1]` → `[1]`; run 0 `S 0 0 781 200 - 2 [9,1]` → `[8]`. |
| 184 | `VM_REMI` | medium | run 0 `S 0 0 496 184 - 3 [0,0,4]` → `[0,0]`; run 2 `[2,4,4]` → `0` (`4 % 4`); run 3 `[3,9,4]` → `1` (`9 % 4`); run 5 `[5,25,4]` → `1`. |
| 238 | `VM_TLT` | high | run 0 `S 0 0 22 238 - 2 [553351,411061]` → `false`; `S 0 0 568 238 - 2 [0,2]` → `true`; equal operands give `false` (`[845099,845099]` at ip 1237). |
| 45 | `VM_TNE` | medium | run 0 `S 0 0 401 45 - 2 [1,0]` → `true`; `S 0 0 597 45 - 3 [true,1,0]` → `true` (so not `TLT`, which would be false); `S 0 0 1229 45 - 4 [9,1,0,2]` → `true` for `[0,2]` (so not `TGT`/`TGE`). |
| 248 | `VM_TEQ` | high | run 0 `S 0 0 820 248 - 3 [9,0,0]` → `[9,true]`; `[1,1]` → `true` at ip 1042, `[a,b]` with `a≠b` → `false`. |
| 39 | `VM_DROP` | high | No operand, `sp` decreases by 1: run 0 `S 0 0 9 ... [553351]` then `S 0 0 13 39 - 0 []`. |
| 185 | `VM_LDL` | high | `U24` operand, pushes `locals[idx]`: run 0 `S 0 0 179 185 000003 0 []` pushes local 3 (`553351`); `185 000000` pushes the parameter. |
| 187 | `VM_LDL` | high | run 0 `S 0 0 438 187 000003 1 [411061]` → `[411061,411061]` (local 3 was `411061`). |
| 211 | `VM_LDL` | medium | Same behaviour as 187: run 0 `S 0 0 14 211 000003 0 []` pushes `553351` from local 3 (handler-duplication alias). |
| 149 | `VM_IDLE` | medium | No operand, no stack change: run 0 `S 0 0 368 149 - 1 [10]` followed by `S 0 0 369 173 00be 1 [10]` (same depth and value), and every `149` site is followed by an event with an unchanged stack. |
| 171 | `VM_BRF` | high | `Rel16`, pops 1, control leaves to `ip+3+rel` only when the value is false: run 0 `S 0 0 205 171 001d 1 [false]` → next event ip `237` (`208+29=237`), while `S 0 0 402 171 0011 1 [true]` → next event ip `405` (fall-through). |
| 181 | `VM_BRF` | high | Same: run 0 `S 0 0 23 181 0098 1 [false]` → ip `178` (`26+152`), `S 0 0 502 181 0007 2 [9,true]` → ip `505` (fall-through). |
| 101 | `VM_GOTO` | high | `Rel16`, unconditional: run 0 `S 0 0 276 101 005d 0 []` → ip `372` (`279+93`); `S 0 0 419 101 000f 1 [411061]` → ip `437` (`422+15`). |
| 173 | `VM_GOTO` | high | run 0 `S 0 0 442 173 fe50 0 []` → ip `13` (`445-432`); `S 0 0 280 173 02c7 1 [1]` → ip `994` (`283+711`). |
| 145 | `VM_INVK` | high | Always immediately followed by a `C` event: run 0 `S 0 0 887 145 000001 1 [1]` then `C 0 1 [1]` (operands `U16=0`, `U8=1`: callee id 0, one argument). |
| 54 | `VM_BACK` | high | `U8` operand, always terminal before an `R`: run 0 `S 0 0 769 54 01 1 [1]` then `R 0 1 [1]`. |

Every observed byte is covered: `36 39 45 49 54 101 145 149 171 173 181 184 185 187 198 200 208 211 214 238 248`.

## 2. Dummy code

- `VM_IDLE` (149) sites do nothing at all; e.g. in function 0 at ips `178, 237, 263, 372, 477, 527, 562, 563, 670, 675, 683, 721, 771, 772, 885, 886, 994, 995, 1083, 1084, 1200, 1201`.
- The load/drop pair at the very start of the dispatcher (`S 0 0 9 187 000003 1 [553351]` followed by `S 0 0 13 39 - 0 []`) computes nothing.
- Opaque-predicate blocks: at ip `477`–`502` the code computes `(n*n) % 4` (`S 0 0 491 36 - 3 [0,0,0]`, `S 0 0 492 208 000003 ...`, `S 0 0 496 184 ...`) and compares it with `2` (`S 0 0 501 45 ...`). Squares are `0` or `1` mod 4, so the comparison is always true and the branch at `502` is never taken in any run (runs 0-9 all show `S 0 ... 502 181 0007 2 [...,true]` followed by ip `505`). The arithmetic feeding it is dead. The same shape recurs at `372`–`402`.

## 3. Pseudocode

The results of the top-level runs are `0,1,1,2,3,5,8,13,21,34` for inputs `0..9`, and the trace shows `VM_INVK` of function 0 with smaller arguments and `VM_SUMI` combining the returned values, so the original function is:

```text
fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)
```

(The protection wraps this in a flattened dispatcher driven by a state in local slot 3, with encoded constants such as `553351 = -1501706175 + 1502259526`.)

```json
{"opcodes":{"36":{"op":"VM_PRDI","confidence":"high"},"39":{"op":"VM_DROP","confidence":"high"},"45":{"op":"VM_TNE","confidence":"medium"},"49":{"op":"VM_IMM","confidence":"medium"},"54":{"op":"VM_BACK","confidence":"high"},"101":{"op":"VM_GOTO","confidence":"high"},"145":{"op":"VM_INVK","confidence":"high"},"149":{"op":"VM_IDLE","confidence":"medium"},"171":{"op":"VM_BRF","confidence":"high"},"173":{"op":"VM_GOTO","confidence":"high"},"181":{"op":"VM_BRF","confidence":"high"},"184":{"op":"VM_REMI","confidence":"medium"},"185":{"op":"VM_LDL","confidence":"high"},"187":{"op":"VM_LDL","confidence":"high"},"198":{"op":"VM_SUMI","confidence":"high"},"200":{"op":"VM_DIFI","confidence":"high"},"208":{"op":"VM_IMM","confidence":"high"},"211":{"op":"VM_LDL","confidence":"medium"},"214":{"op":"VM_SUMI","confidence":"high"},"238":{"op":"VM_TLT","confidence":"high"},"248":{"op":"VM_TEQ","confidence":"high"}},"inserted_ips":{"0":[9,13,178,237,263,372,477,527,562,563,670,675,683,721,771,772,885,886,994,995,1083,1084,1200,1201]},"function_summary":"Recursively computes the n-th Fibonacci number with base case n < 2, obfuscated by a flattened dispatcher, encoded constants and opaque predicates."}
```