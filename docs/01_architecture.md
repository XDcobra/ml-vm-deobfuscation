# 01 — Architecture

## Repository layout

```
<repo>/
├── README.md                       # overview + exact reproduction steps (Phase 0 deliverable)
├── go.work                         # ties minivm + tools together
├── docs/                           # this documentation
├── minivm/                         # Go module `minivm` — the VM-obfuscator
│   ├── isa/isa.go                  # SINGLE SOURCE OF TRUTH: opcode enum + operand widths + mnemonics
│   ├── ir/ir.go                    # slim Value{Int,Bool}, Instr, FunctionIR, FunctionMeta
│   ├── compiler/
│   │   ├── discovery/              # finds funcs marked //mini:protect
│   │   ├── loader/                 # loads Go packages (trimmed)
│   │   ├── lowering/               # AST → IR (int/bool/CF/calls only)
│   │   ├── obfuscate/              # the obfuscation pass pipeline (Phase 2)
│   │   ├── assembler/              # IR → bytecode via isa; big-endian, header, REL16
│   │   ├── stubgen/                # emits *_mini_protected.go (build tag "miniprotect")
│   │   └── pipeline/               # discovery → lower → obfuscate → assemble → stub
│   ├── runtime/                    # slim dispatch loop + data-driven decode + Tracer + jsontrace
│   ├── cmd/minivmc/                # CLI compiler: --seed, --obf, --trace, --labels
│   ├── corpus/                     # target int/bool functions (+ Inputs + Oracle)
│   └── tools/datagen/              # harness → (trace, labels) dataset, splits by function
├── ml/                             # Python attacker (consumes dataset/)
├── dataset/                        # generated, gitignored, regenerable from a seed
└── report/                         # English LaTeX report; figures from ml/eval
```

## End-to-end pipeline

```
 marked Go source (//mini:protect)
      │  discovery → loader
      ▼
   lowering  ── AST → IR (int/bool/CF/calls)
      │
      ▼
   obfuscate ── IR→IR passes (junk, opaque, flatten, encode)   [+ labels]
      │
      ▼
   assembler ── IR → bytecode via isa.Table (big-endian, REL16, header)
      │
      ▼
   obfuscate ── encoding-level passes (opcode permute+duplicate, encrypt)  [+ labels]
      │
      ▼
   stubgen   ── *_mini_protected.go (embeds blob + thin wrapper)
      │  go build -tags miniprotect
      ▼
   runtime   ── data-driven dispatch loop  ──►  JSONL trace  +  result
```

The VM is a **stack machine**. `RegisterModule` parses the module header (including the opcode permutation
table) at load; the dispatch loop decodes each byte through that table to a *semantic* op and runs one
shared handler. This lets the runtime be compiled once while every build looks different on the wire.

## Encoding properties of minivm

`minivm` has its own encoding, enforced by the encoding tests.

| Aspect | minivm |
|--------|--------|
| Opcode identity | **non-sequential** wire bytes, non-zero base offset, 27 ops |
| Operand endianness | **big-endian** |
| Index-operand width (const-pool index, local slot) | **U24** for `VM_IMM` / `VM_LDL` / `VM_STL` |
| Jump encoding | signed **REL16** delta from the *next* instruction |
| Call / return operands | `VM_INVK`: U16 func id + U8 argc · `VM_BACK`: U8 return count |
| Module format | one self-describing blob: **header/magic** `"MV1\0"` + decode (permutation) table + function table + constant pool + code |
| Dispatch | two-level: wire byte → `decode[byte]` → semantic op → shared handler |
| Tracer hook | `OnStep` fires **before** execution with pre-state; every instruction is traced (ADR-013) |
| Marker / build tag / stub | `//mini:protect` / `miniprotect` / `*_mini_protected.go` |

`minivm` reuses parts of the author's earlier, private VM code base (not part of this repository); it is
self-contained and shares no encoding with it.

## `isa/` — the single source of truth

One table defines, per opcode: the semantic `Op`, its mnemonic, and its operand widths. `assembler/`
encodes from it and `runtime/` decodes from it, so opcode↔byte can never drift. Adding, renaming, or
permuting an op is a single-table edit. Nothing elsewhere may hard-code an opcode byte or operand width.

Shape of the table (the full 27-row instance is in [02_minivm-core.md](02_minivm-core.md)):

```go
type Op uint8            // semantic op, dense 0..26 — never appears on the wire
type ArgKind uint8       // ArgU8 | ArgU16 | ArgU24 | ArgRel16
type Info struct {
    Op        Op
    Mnemonic  string     // "VM_SUMI"
    Canonical byte       // wire byte used when no permutation pass runs (tier T1)
    Args      []ArgKind  // operand layout; instruction length = 1 + Σ width
    Pop, Push int8       // static stack effect (−1 = depends on operand, i.e. INVK/BACK)
    Class     string     // "stack" | "arith" | "cmp" | "logic" | "cf" | "call" | "misc"
}
var Table [NumOps]Info
```

`isa.Hash()` (SHA-256 over the serialized table) is recorded in every labels file and in
`dataset/manifest.json`, so a dataset can always be traced to the exact ISA that produced it.

## Wire format (module blob)

All multi-byte integers are **big-endian**. The blob is what `stubgen` embeds and what `RegisterModule`
parses. Offsets inside the code section are what `labels.json` and the trace refer to.

```
MODULE
  magic        4   bytes  'M' 'V' '1' 0x00
  version      U8         format version (= 1)
  flags        U8         bit0 = code section encrypted; other bits reserved (0)
  isa_hash     4   bytes  first 4 bytes of isa.Hash() — loader rejects a blob built for another ISA
  decode       256 bytes  decode[b] = semantic Op (0..26) for wire byte b, or 0xFF = invalid byte
  n_funcs      U16
  funcs[n_funcs]:
      name_len U8, name bytes (UTF-8)
      offset   U32        start of the function inside the code section
      length   U32        byte length
      params   U8, locals U16, returns U8
      const_off U16, const_len U16   # slice of the module constant pool owned by this function
  n_consts     U16
  consts[n_consts]:
      kind     U8         0 = int, 1 = bool
      value    8 bytes    int64 (bool: 0/1)
  [enc]        present iff flags.bit0: cipher U8 (1 = rolling_xor, 2 = xtea), key_len U8, key bytes
  code_len     U32
  code         code_len bytes
```

Design notes:

- **The decode table is always present**, also in T1. Without the permute pass it holds the canonical
  assignment from `isa.Table`; with it, the per-build permutation (plus aliases for handler duplication).
  The runtime therefore has exactly one code path.
- **Constants stay in a constant pool** (ADR-012). `VM_IMM` carries a U24 index
  into the function's pool slice, not an inline value — `int64` constants such as an LCG multiplier do not
  fit an inline operand. The tracer and the labels resolve the index to the value so the ML side never has
  to parse the pool.
- **Byte offsets are function-relative.** `labels.instructions[].byte_offset` and the trace field `ip` are
  both `absolute code offset − funcs[f].offset`. The join key is `(func_id, byte_offset)`.
- **The header is not encrypted** by the optional encryption pass; only `code` is.

### Instruction encoding

```
instruction := opcode(1 byte) operand*
  ArgU8     1 byte
  ArgU16    2 bytes, big-endian
  ArgU24    3 bytes, big-endian
  ArgRel16  2 bytes, big-endian, two's complement
```

Resulting instruction lengths: `VM_IMM`/`VM_LDL`/`VM_STL` = 4 bytes; `VM_GOTO`/`VM_BRT`/`VM_BRF` = 3;
`VM_INVK` = 4; `VM_BACK` = 2; all others = 1.

**REL16 semantics (pin this in a test):** `target = address_of_next_instruction + rel16`, i.e. the delta is
measured from the byte *after* the 3-byte jump instruction, not from the operand and not from the opcode.
Range is −32768…+32767 bytes. The assembler fails with a clear error if a delta does not fit; no corpus
function comes near this limit even after flattening (largest expected function body: a few KiB).

## See also

- [02_minivm-core.md](02_minivm-core.md) — the 27-operation ISA table, typeinfo, tracer hook, risks and Phase 1 tests.
- [03_obfuscation-layer.md](03_obfuscation-layer.md) — the obfuscation passes built on top of this.
- [04_trace-and-dataset.md](04_trace-and-dataset.md) — the tracer and dataset generation that exercise the
  pipeline end-to-end.
