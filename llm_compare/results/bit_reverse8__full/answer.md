# E12 analysis

## 1. Opcode mapping

The evidence below is quoted from the supplied traces. `S … sp [stack] [locals]` shows the *pre*-step state, so a line's stack is the result of the previous instruction, which makes stack effects easy to read off.

| byte | op | conf | evidence |
|---:|---|---|---|
| 22 | VM_TLT | high | run 0: `S 0 0 27 22 - 2 [593055,533507]` → next `S 0 0 28 139 024e 1 [false]` (593055 < 533507 is false); `S 0 0 635 22 - 2 [593055,803553]` → `… 636 139 0125 1 [true]`; `S 0 0 68 22 - 2 [23664,23664]` → `[false]` |
| 37 | VM_PRDI | high | run 10: `S 0 0 1250 37 - 3 [100,100,100]` → `S 0 0 1251 178 0000b4 2 [100,10000]` (100·100); run 9: `S 0 0 1844 37 - 2 [240,240]` → `… 1845 178 0000e6 1 [57600]` |
| 49 | VM_REMI | high | run 10: `S 0 0 1260 49 - 3 [100,10000,4]` → `S 0 0 1261 249 000003 2 [100,0]` (10000 mod 4 = 0); `S 0 0 1954 49 - 3 [240,57360,2]` → `[240,0]` (57360 mod 2 = 0) |
| 53 | VM_SUMI | high | run 0: `S 0 0 551 53 - 4 [516282,-256718245,257214901]` → `S 0 0 552 22 - 3 [516282,496656]` (sum of top two) |
| 88 | VM_TEQ | high | `S 0 0 2556 88 - 2 [0,0]` → `S 0 0 2557 236 0007 1 [true]`; `S 0 0 4345 88 - 3 [240,0,0]` → `S 0 0 4346 251 0007 2 [240,true]` |
| 93 | VM_BACK | high | every run ends `S 0 0 4407 93 01 1 [X]` immediately followed by `R 0 0 [X]` (U8 operand, pops the return value) |
| 139 | VM_BRF | high | run 0: `S 0 0 28 139 024e 1 [false]` → next `S 0 0 621 …` (instr ends at 31; 31+0x24e = 621); `S 0 0 636 139 0125 1 [true]` → next `S 0 0 639 …` (fall-through) |
| 167 | VM_LDL | high | `S 0 0 14 167 000005 0 []` with locals `…593055` → `S 0 0 18 … 1 [593055]` |
| 171 | VM_GOTO | high | `S 0 0 748 171 01e6 0 []` → next `S 0 0 1237 …` (751+0x1e6 = 1237) |
| 174 | VM_GOTO | high | `S 0 0 1296 174 fafa 1 [2]` → next `S 0 0 13 …` (1299−1286 = 13); `S 0 0 1278 174 000a 2 [2,469310]` → `S 0 0 1291 …` |
| 178 | VM_IMM | high | `S 0 0 35 178 00005f 1 [76609]` → `S 0 0 39 22 - 3 [76609,194892]` (pushes exactly one value; the pushed value is not the raw operand, i.e. constants are encoded) |
| 179 | VM_SUMI | high | `S 0 0 8 179 - 2 [303713797,-303120742]` → `S 0 0 9 220 000005 1 [593055]` (sum) |
| 197 | VM_LDL | high | `S 0 0 622 197 000005 0 []` with local[5]=593055 → `S 0 0 626 … 1 [593055]` |
| 207 | VM_SUMI | high | `S 0 0 26 207 - 3 [593055,-1234657913,1235191420]` → `S 0 0 27 22 - 2 [593055,533507]` (sum) |
| 210 | VM_DROP | medium | `S 0 0 3675 210 - 2 [0,2]` → `S 0 0 3676 225 000000 1 [0]` (only one occurrence; pops one item) |
| 214 | VM_IDLE | medium | `S 0 0 714 214 - 0 []` → `S 0 0 715 225 000005 0 []` (no stack/local change); repeated at 4405/4406 just before the return |
| 220 | VM_STL | high | `S 0 0 9 220 000005 1 [593055]` → `S 0 0 13 … 0 [] [0,0,0,0,0,593055]` (pops into local 5); `S 0 0 2223 220 000001 …` stores into local 1 |
| 225 | VM_LDL | high | `S 0 0 715 225 000005 0 []` → `S 0 0 719 249 000094 1 [593055]` |
| 231 | VM_GOTO | high | `S 0 0 572 231 02f3 1 [2]` → next `S 0 0 1330 …` (575+0x2f3 = 1330) |
| 233 | VM_DIFI | high | `S 0 0 1949 233 - 3 [240,10000,240]` → `S 0 0 1950 178 000003 2 [240,9760]` (10000−240) |
| 236 | VM_BRF | high | `S 0 0 741 236 0003 1 [false]` → next `S 0 0 747 …` (744+3); `S 0 0 1960 236 0007 2 [240,true]` → next `S 0 0 1963 …` (not taken) |
| 237 | VM_IMM | high | `S 0 0 18 237 000075 0 []` → `S 0 0 22 … 1 [-1234657913]` (3-byte operand, encoded constant) |
| 240 | UNKNOWN | low | `S 0 0 1265 240 - 3 [100,0,2]` → `S 0 0 1266 139 000c 2 [100,true]`; `S 0 0 2756 240 - 3 [10,1,0]` → `[10,true]`. It is a 2→1 boolean op: consistent with VM_TNE or VM_LOR (all observed operand pairs are unequal), not with TEQ/TLT/TGT/TGE/TLE |
| 249 | VM_IMM | high | `S 0 0 0 249 000073 0 []` → `S 0 0 4 249 000074 1 [303713797]` (3-byte encoded operand, pushes one value) |
| 251 | VM_BRF | high | `S 0 0 269 251 001d 1 [false]` → next `S 0 0 301 …` (272+29); the same line with `[true]` (129059 path) falls through to `S 0 0 272` |
| 254 | VM_IDLE | medium | `S 0 0 575 254 - 1 [496656]` → `S 0 0 576 167 000005 1 [496656]` (stack unchanged); appears at 13 before every dispatcher round |

Notes: several operations have multiple aliases (`SUMI`=53/179/207, `LDL`=167/197/225, `IMM`=178/237/249, `BRF`=139/236/251, `GOTO`=171/174/231), which is exactly the handler duplication mentioned in the brief. The trace contains no inner `C`/`R` events, so all code executes inside function 0 (control-flow flattening).

## 2. Dummy / inserted code

- No-op instructions (never change stack or locals): `(0,13)`, `(0,254)`, `(0,575)`, `(0,601)`, `(0,617)`, `(0,714)`, `(0,1826)`, `(0,1827)`, `(0,3957)`, `(0,3958)`, `(0,4405)`, `(0,4406)`.
- Opaque-predicate blocks: their branch outcome is fixed and the computed temporaries are discarded. For example `(0,1840)`–`(0,1865)` computes `29 * -65 + 1885 = 0`, then `0 mod 4 = 0` and compares it with 2; the `BRF 0007` at `(0,1865)` is never taken in any run. The same holds for the checks starting at `(0,1237)`, `(0,2028)`, `(0,2123)` and `(0,4320)` (e.g. run 0: `S 0 0 1265 240 - 3 [100,0,2]` → `S 0 0 1266 139 000c 2 [100,true]`).
- The many `x*x` / `x*x - x` computations (`VM_PRDI` followed by `VM_DIFI`) are the classic evenness predicate `x(x-1) ≡ 0 (mod 2)`; their results only feed never-taken branches.

## 3. Pseudocode

Structurally the code is a flattened interpreter loop:

```c
int f(int x) {
    int l5 = DEC(0x73) + DEC(0x74);      // 593055, encoded state
    int result = 0;
    while (l5 != 861092) {              // terminal state
        switch (l5) {                   // binary-search dispatcher at ip 13/621/…
            case …:                     // one basic block
                /* arithmetic on x (x*x, x*x - x, mod 2/4), constant
                   decoding, comparisons with encoded constants */
                l5 = <next encoded state>;
                break;
        }
    }
    return result;
}
```

Semantically, the values left in the trace are characteristic of an 8-bit bit-reversal:
`f(0)=0`, `f(1)=128`, `f(15)=240`, `f(240)=15`, and `f(100)=38` (0b01100100 → 0b00100110):

```c
int f(int x) {
    int r = 0;
    for (int i = 0; i < 8; i++) {   // local[2] == 8 at the end of every run
        r = 2*r + (x & 1);
        x >>= 1;
    }
    return r;
}
```

Some of the mid-range data points could not be extracted unambiguously from the long traces, so the exact width/masking should be treated as medium confidence.

```json
{"opcodes":{"22":{"op":"VM_TLT","confidence":"high"},"37":{"op":"VM_PRDI","confidence":"high"},"49":{"op":"VM_REMI","confidence":"high"},"53":{"op":"VM_SUMI","confidence":"high"},"88":{"op":"VM_TEQ","confidence":"high"},"93":{"op":"VM_BACK","confidence":"high"},"139":{"op":"VM_BRF","confidence":"high"},"167":{"op":"VM_LDL","confidence":"high"},"171":{"op":"VM_GOTO","confidence":"high"},"174":{"op":"VM_GOTO","confidence":"high"},"178":{"op":"VM_IMM","confidence":"high"},"179":{"op":"VM_SUMI","confidence":"high"},"197":{"op":"VM_LDL","confidence":"high"},"207":{"op":"VM_SUMI","confidence":"high"},"210":{"op":"VM_DROP","confidence":"medium"},"214":{"op":"VM_IDLE","confidence":"medium"},"220":{"op":"VM_STL","confidence":"high"},"225":{"op":"VM_LDL","confidence":"high"},"231":{"op":"VM_GOTO","confidence":"high"},"233":{"op":"VM_DIFI","confidence":"high"},"236":{"op":"VM_BRF","confidence":"high"},"237":{"op":"VM_IMM","confidence":"high"},"240":{"op":"UNKNOWN","confidence":"low"},"249":{"op":"VM_IMM","confidence":"high"},"251":{"op":"VM_BRF","confidence":"high"},"254":{"op":"VM_IDLE","confidence":"medium"}},"inserted_ips":{"0":[13,254,575,601,617,714,1237,1266,1826,1827,1840,1844,1845,1849,1853,1854,1858,1859,1860,1864,1865,2028,2123,3957,3958,4320,4346,4405,4406]},"function_summary":"An obfuscated, flattened state machine with encoded constants and opaque predicates that computes an integer function of its argument, most consistently an 8-bit bit reversal (f(1)=128, f(15)=240, f(240)=15)."}
```