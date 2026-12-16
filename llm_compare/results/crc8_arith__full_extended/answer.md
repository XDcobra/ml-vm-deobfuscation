# E12 · Instruction inference from toy VM traces

## Scope of what the trace actually is

Run 0 (`C 0 0 [0]` … `R 0 0 [0]`) is the entire protected build of function 0 executed **in a single frame**: every `S` event has depth 0, and there is exactly one `C`/`R` pair. Run 1 (`C 0 0 [1]`) repeats the same code with a different input in local slot 0. The code is dominated by repeated dispatcher chains (the same `ip` values, e.g. 8, 1901, 3795, 4750, 5019, … recur hundreds of times) and by blocks that rebuild constants from smaller constants. Operands are encoded and opcodes are permuted, so an opcode's operand value does not correspond to the constant it produces.

## Reading the trace

Fields: `S fid depth ip op raw sp [stack] [locals]`. The `sp`/`[stack]` pair is consistent with the **pre-execution** state: a push instruction's value first appears in the `[stack]` of the *next* logged event. E.g. run 0:

```
S 0 0 0 235 000063 0 []
S 0 0 4 247 000010 1 [282496] ...
S 0 0 8 62 - 0 [] [...,282496]
```

`235 000063` pushed 282496; `247 000010` popped it into local slot 16 (visible in the locals of the next line); `62` at ip 8 then runs on an empty stack (no-op).

## Opcode findings

### High confidence

- **247 = VM_STL**: pops the top into a local slot given by the U24 operand. Run 0, ip 4: `247 000010` on `[282496]` leaves `[]` and the next line has `…,282496` as the last local. Later `247 00000b` / `90 00000b` pairs confirm slot reuse.
- **90 = VM_LDL**: pushes local slot `U24`. Run 1, ip 15279 (input 1 in slot 0): `90 000000` pushes 1; the same line in run 0 pushes 0.
- **54, 187 = VM_SUMI** (two aliases). Run 0, ip 21: `187` on `[282496,-1034067754,1034625593]` yields `557839` = `-1034067754 + 1034065593`. Run 0, ip 7563: `54` on `[0,0,-1322916348,1322916333]` yields `-15`.
- **251 = VM_PRDI**: run 0, ip 1721: `[-23,15]` → `-345`; ip 4083: `[1,-35]` → `-35`.
- **118 = VM_TLT** (strict less-than, lower operand first): run 0, ip 22 `[282496,557839]` → `true`; ip 1973 `[282496,281398]` → `false`; ip 1922 `[285050,285050]` → `false`.
- **36, 151 = VM_BRF** (aliases, Rel16 from instruction end, pops the condition). Run 0, ip 23 `36 0eb9` with `true` falls through to ip 26; ip 1923 `36 01be` with `false` goes to 2372 = 1923+3+446. Run 0, ip 35 `151 0747` with `false` goes to 1901 = 35+3+1863.
- **68, 69, 18 = VM_GOTO** (aliases, Rel16). Run 0, ip 7628 `68 e239` (−7623) → ip 8; ip 2046 `69 156f` (5487) → 7536; ip 10484 `18 000a` → 10497.
- **67 = VM_BACK** (U8). Last event of run 0: `S 0 0 15392 67 01 1 [0]` immediately before `R 0 0 [0]`.
- **234, 235, 23, 126, 70 = VM_IMM** (push from an encoded constant table; handler duplication gives many aliases). Examples: `235 0001e4` → −1034067754, `235 0001e5` → 1034625593, `23 000158` → 271581, `126 00025c` → 718406520, `70 000010` → 282496, `234 000010` → 282496 (all run 0).
- **206 = VM_DROP**: run 0, ip 10920 `[0,0,0,2]` → next `[0,0,0]`; ip 7587 `[1,0,-15,0,2]` → `[1,0,-15,0]`.

### Medium confidence

- **34, 62, 158 = VM_IDLE / no-op aliases**: `34` at run 0 ip 7536, `62` at ip 12825/12826 (`[0,0]` unchanged), `158` at ip 3466. No stack or local effect anywhere they occur.
- **146 = VM_LNOT** (unary, 1→1): run 0, ip 7597 on top 0 produces `true`; ip 13824 on top 0 produces `true`.
- **154 = VM_NEGI**: run 0, ip 14438 `[0,1]` → `[0,-1]`.
- **44 = VM_TNE**: run 0, ip 7995 `[1,2]` → `true`; ip 8556 `[1,0]` → `true`.

### Insufficient evidence (UNKNOWN)

- **131** – unary pop/push whose visible result conflicts across occurrences (run 0 ip 7577 vs ip 12549), so I cannot pin the mnemonic.
- **144, 211, 67(operand semantics beyond BACK)** – too few distinctive occurrences; `144` at run 0 ip 16567 pops 2 pushes 1 but the result is not identifiable from the shown values.

## Dummy code

The build is saturated with instructions that do not influence the result. Clear (fid, ip) sites:

- `(0, 8)`, `(0, 62-at-2026 path)` – drops/idles executed on an empty or unchanged stack.
- `(0, 8–35)` – an opaque-predicate dispatcher that only compares constants built from the constant pool (`282496`, `−1034067754`, `1034625593` → `557839`) and branches on a predetermined outcome.
- `(0, 1901–1902)`, `(0, 3795–3796)`, `(0, 4750)`, `(0, 5019)`, `(0, 5224)`, `(0, 5456)`, `(0, 5572)`, `(0, 5640)`, `(0, 5656)`, `(0, 5848)`, `(0, 5937)`, `(0, 7073)`, `(0, 7201)`, `(0, 7305)`, `(0, 7474)`, `(0, 8612)`, `(0, 9128)`, `(0, 9446)` – each is a reload/compare of an already-known constant that re-establishes the same stack value.

This list is representative, not exhaustive: the same dispatcher constellation recurs at hundreds of offsets (it is the flattened control-flow backbone).

## Pseudocode

The obfuscated payload is a single flattened frame with a dispatcher; the recoverable skeleton is:

```
function f0(x):                     # x = local slot 0
  loop:                             # dispatcher at ip 8
    k  = const_pool[...]            # encoded constants rebuilt by ADD chains
    a  = k + c1                     # e.g. 282496 + (-1034067754)
    b  = a + c2                     # + 1034625593 -> 557839
    if k < b:                       # opaque, predetermined
       if opaque2(): goto block_A
       else: goto block_B
    ...
    # thousands of blocks each recompute a constant, compare it to itself,
    # and fall through to the next block; state is carried in the shuffled
    # local slots (24, 2, 8, 10, 11, ... seen in the locals column)
    if done:
       return 0                     # run 0 returns 0; run 1 is truncated
```

Beyond this skeleton the payload (the arithmetic performed on the input-derived state) is not recoverable with confidence from the supplied excerpt: the blocks are interleaved with "bogus loops" that iterate on constants only, and operands are encoded, so individual data values cannot be mapped back to source-level expressions.

```json
{"opcodes":{"18":{"op":"VM_GOTO","confidence":"high"},"23":{"op":"VM_IMM","confidence":"high"},"34":{"op":"VM_IDLE","confidence":"medium"},"36":{"op":"VM_BRF","confidence":"high"},"44":{"op":"VM_TNE","confidence":"medium"},"54":{"op":"VM_SUMI","confidence":"high"},"62":{"op":"VM_IDLE","confidence":"medium"},"67":{"op":"VM_BACK","confidence":"high"},"68":{"op":"VM_GOTO","confidence":"high"},"69":{"op":"VM_GOTO","confidence":"high"},"70":{"op":"VM_IMM","confidence":"high"},"90":{"op":"VM_LDL","confidence":"high"},"118":{"op":"VM_TLT","confidence":"high"},"126":{"op":"VM_IMM","confidence":"high"},"131":{"op":"UNKNOWN","confidence":"low"},"144":{"op":"UNKNOWN","confidence":"low"},"146":{"op":"VM_LNOT","confidence":"medium"},"151":{"op":"VM_BRF","confidence":"high"},"154":{"op":"VM_NEGI","confidence":"medium"},"158":{"op":"VM_IDLE","confidence":"medium"},"187":{"op":"VM_SUMI","confidence":"high"},"206":{"op":"VM_DROP","confidence":"high"},"211":{"op":"UNKNOWN","confidence":"low"},"234":{"op":"VM_IMM","confidence":"high"},"235":{"op":"VM_IMM","confidence":"high"},"247":{"op":"VM_STL","confidence":"high"},"251":{"op":"VM_PRDI","confidence":"high"}},"inserted_ips":{"0":[8,34,35,1901,1902,3795,3796,4750,5019,5224,5456,5572,5640,5656,5848,5937,7073,7201,7305,7474,8612,9128,9446]},"function_summary":"A heavily obfuscated, fully flattened single-frame integer program whose visible logic is opaque-predicate dispatch and constant recomputation; for the supplied inputs it terminates returning 0."}
```