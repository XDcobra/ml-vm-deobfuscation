# 02 — Phase 1: the minivm core (ISA, compiler, runtime)

> **Prerequisites:** Phase 0 (scaffolding) complete.
> **Architecture context:** [01_architecture.md](01_architecture.md) (module layout, encoding properties).
> **Next phase:** [03_obfuscation-layer.md](03_obfuscation-layer.md) (the passes built on top of this).

`minivm` is a compact int/bool/control-flow/call VM with its own encoding. This file pins its instruction
set, the minimal type inference that gates its scope, the tracer hook semantics, the main risks and the
tests that gate Phase 1.

## The instruction set (27 operations)

The core has 27 operations: `PushConst, LoadLocal, StoreLocal, Pop, Dup`; `Add, Sub, Mul, Div, Mod, Neg`;
`CmpEq, CmpNe, CmpLt, CmpLe, CmpGt, CmpGe, Not, And, Or`; `Jump, JumpIfTrue, JumpIfFalse, Nop, Halt`;
`Call, Ret` — 5 + 6 + 9 + 5 + 2 = **27**. Everything else (conversions, slices, maps, structs,
type-asserts, interface wrapping, panic/defer/recover) is out of scope.

The mnemonics live in `isa/`. The table below is the pinned ISA (ADR-012). `Canonical` is the wire byte
used when the permute pass is off (tier T1); it is deliberately non-sequential, starts well above zero,
and leaves gaps. Once `isa/isa.go` exists it is the authority and this table must be kept in sync with it.

| # | Mnemonic | Operation | Canonical | Operands | Len | Stack effect | Class | Semantics |
|---|----------|-------------|-----------|----------|-----|--------------|-------|-----------|
| 0 | `VM_IMM` | PushConst | `0x52` | U24 const index | 4 | → v | stack | push `consts[const_off + idx]` |
| 1 | `VM_LDL` | LoadLocal | `0x57` | U24 slot | 4 | → v | stack | push `locals[slot]` |
| 2 | `VM_STL` | StoreLocal | `0x5B` | U24 slot | 4 | v → | stack | `locals[slot] = pop()` |
| 3 | `VM_DROP` | Pop | `0x5E` | — | 1 | v → | stack | discard top of stack |
| 4 | `VM_COPY` | Dup | `0x63` | — | 1 | v → v v | stack | duplicate top of stack |
| 5 | `VM_SUMI` | Add | `0x70` | — | 1 | a b → a+b | arith | int64 add, wraps |
| 6 | `VM_DIFI` | Sub | `0x74` | — | 1 | a b → a−b | arith | int64 sub, wraps |
| 7 | `VM_PRDI` | Mul | `0x79` | — | 1 | a b → a·b | arith | int64 mul, wraps |
| 8 | `VM_QUOI` | Div | `0x7D` | — | 1 | a b → a/b | arith | Go truncated division; b=0 traps |
| 9 | `VM_REMI` | Mod | `0x82` | — | 1 | a b → a%b | arith | Go remainder (sign of a); b=0 traps |
| 10 | `VM_NEGI` | Neg | `0x86` | — | 1 | a → −a | arith | int64 negate |
| 11 | `VM_TEQ` | CmpEq | `0x91` | — | 1 | a b → bool | cmp | `a == b` (int or bool) |
| 12 | `VM_TNE` | CmpNe | `0x94` | — | 1 | a b → bool | cmp | `a != b` |
| 13 | `VM_TLT` | CmpLt | `0x98` | — | 1 | a b → bool | cmp | `a < b` |
| 14 | `VM_TLE` | CmpLe | `0x9D` | — | 1 | a b → bool | cmp | `a <= b` |
| 15 | `VM_TGT` | CmpGt | `0xA1` | — | 1 | a b → bool | cmp | `a > b` |
| 16 | `VM_TGE` | CmpGe | `0xA6` | — | 1 | a b → bool | cmp | `a >= b` |
| 17 | `VM_LNOT` | Not | `0xB0` | — | 1 | p → !p | logic | boolean not |
| 18 | `VM_LAND` | And | `0xB5` | — | 1 | p q → p&&q | logic | boolean and (**eager**, see risks) |
| 19 | `VM_LOR` | Or | `0xB9` | — | 1 | p q → p\|\|q | logic | boolean or (**eager**) |
| 20 | `VM_GOTO` | Jump | `0xC4` | REL16 | 3 | — | cf | unconditional jump |
| 21 | `VM_BRT` | JumpIfTrue | `0xC8` | REL16 | 3 | p → | cf | jump if `p` |
| 22 | `VM_BRF` | JumpIfFalse | `0xCD` | REL16 | 3 | p → | cf | jump if `!p` |
| 23 | `VM_IDLE` | Nop | `0xD3` | — | 1 | — | misc | no-op (the lowering emits one per label) |
| 24 | `VM_STOP` | Halt | `0xDE` | — | 1 | — | misc | stop the frame; **never emitted by the lowering** |
| 25 | `VM_INVK` | Call | `0xE2` | U16 func id, U8 argc | 4 | a1…an → r1…rm | call | pop `argc` args, run callee frame, push its returns |
| 26 | `VM_BACK` | Ret | `0xE7` | U8 nret | 2 | r1…rn → | call | pop `nret` values into the frame's return list, leave |

Facts about this subset that matter downstream:

- **There are no bitwise or shift ops and no `switch`.** `&`, `|`, `^`, `<<`, `>>` are rejected by the
  lowering ("unsupported binary operator"); `switch` statements are not lowered. Corpus functions must
  express bit manipulation arithmetically (`n % 2`, `n / 2`, `n * 2`) and state machines as `if/else`
  chains. See the corpus language rules in [04_trace-and-dataset.md](04_trace-and-dataset.md).
- **`&&` / `||` are eager.** They lower to `And`/`Or` on two already-evaluated operands; there is no
  short-circuit jump. A corpus expression such as `b != 0 && a/b > 1` would trap in the VM but not in
  native Go. Corpus rule: the right-hand side of `&&`/`||` must be side-effect-free and non-trapping.
- **Go `int` is carried as `int64`**; arithmetic wraps exactly like native Go on a 64-bit target. Corpus
  oracles use `int64`/`int` consistently so T0 == T1 also holds under overflow (LCG, checksum functions).
- **`VM_IDLE` is frequent; `VM_STOP` and `VM_COPY` are never emitted by the lowering.** The lowering
  materializes every label as a `Nop` instruction, so each branch/loop target executes one
  `VM_IDLE`. `Halt` is emitted nowhere in the lowering, and `Dup` is not needed by any supported construct.
  T2's observed class set is therefore **25 of 27** at most, fewer
  if a corpus never uses e.g. `VM_NEGI` — the dataset descriptives report the actual per-class support.
  Consequence for the obfuscation layer: junk patterns must **not** use `VM_COPY`/`VM_STOP`, or the mere
  presence of the op would give dummy code away (see [03](03_obfuscation-layer.md)).
- **Reserved extension:** `VM_XOR` (semantic op 27) is reserved for the optional `xor_key` constant
  encoding in [03](03_obfuscation-layer.md). It is not part of the core 27 and is only added if that
  scheme is implemented.

## The `typeinfo` crux (minimal int/bool type inference)

The arith/CF/call lowering touches `typeinfo.go` in three shallow ways, and only these are implemented:
1. `resolveExprType` — for int/bool it only needs `*ast.Ident` (true/false→bool, var→lookup),
   `*ast.BasicLit` (INT→int), `*ast.UnaryExpr/ParenExpr` (recurse), and `*ast.CallExpr` (user call → its
   single declared return type via the resolver). ~40 lines; no composite/array/map/interface/
   index/selector/struct arms.
2. `validateParamType` — reduce to: accept `*ast.Ident{int|bool}`, reject everything else. **This is the
   scope gate** that keeps non-int/bool types out of the VM by construction.
3. `getParamType` (in `typeinfo.go`) and `countFields` (in `expr.go`) — trivial call-arity helpers.

## Tracer hook

`run()` calls `tracer.OnStep` **before** each instruction executes: decode opcode + operands, call
`OnStep` with a deep copy of the pre-state (the frame's function-relative `IP` at the instruction start),
then execute. Every instruction including `VM_BACK`/`VM_STOP` is traced, steps appear in true execution
order (a `VM_INVK` record precedes the callee's steps), and an instruction's effect is the difference
between its record and the next record of the same frame. See
[04_trace-and-dataset.md](04_trace-and-dataset.md) and ADR-013.

## Top risks

1. **`resolveExprType` on user calls.** For a user function call it must return the callee's declared
   return type (the resolver carries the callee `Decl`). Otherwise `x := gcd(a,b)` loses its recorded type
   and a later `x < y` mis-lowers. This is the #1 cut-line. Verify with the recursive corpus functions
   (`factorial_rec`, `fib_rec`, `ackermann`) and the helper-calling ones (`pow_by_squaring`, `crc8_arith`).
2. **Stray debug output.** Compiling must not write to stdout; a test compiles the corpus and asserts
   nothing is printed.
3. **Jump encoding (signed REL16).** The one place that must stay lock-step across
   lowering/assembler/runtime; the classic bug is "relative to next instruction vs. relative to operand
   start." Pin it with a disassembler round-trip test (the `isa.Table`-driven `disasm.go` is the decode
   oracle) plus one hand-assembled golden blob with a forward and a backward jump.
4. **Eager `&&`/`||`.** A semantic gap between the VM and native Go (see above). It is contained by a
   corpus rule plus the differential test; do not "fix" it by adding short-circuit lowering unless a
   decision is logged, since that changes the instruction mix of every dataset.
5. **Integer division by zero.** `minivm` returns an explicit VM error (surfaced through `OnError`);
   corpus inputs are chosen so it never occurs.

## Tests that gate Phase 1

| Test | What it proves |
|------|----------------|
| `isa` table test | canonical bytes unique, none in `0x00–0x0F`, no two consecutive, operand layout matches the table above |
| Assembler golden test | one hand-written function → exact expected bytes (big-endian, U24, REL16 forward + backward) |
| Disasm round-trip | assemble → disassemble → reassemble is byte-identical for every corpus function |
| Differential test (T0 == T1) | every corpus function × every input vector: VM result == native Go result |
| Scope-gate test | functions using `string`, `float64`, `[]int`, `struct`, `&`, `switch` are **rejected** with a clear error |
| Quiet-compile test | compiling the corpus writes nothing to stdout |

## Size & done-criteria

Estimated module size ~2,600–3,400 LOC before the obfuscation layer. Estimated effort: about 2 working
weeks (see [08_roadmap.md](08_roadmap.md)). **Done when:** `minivmc` compiles every corpus function, VM
output equals native Go output over the input vectors at tier T1, the disasm round-trip confirms the
encoding, and every test in the table above is green.
