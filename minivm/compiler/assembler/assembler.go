// Package assembler encodes a slice of FunctionIR into a self-describing minivm
// module blob. It performs two-pass label resolution per function (labels are
// VM_IDLE instructions whose first operand is the label ID) and emits all
// multi-byte values in big-endian order.
package assembler

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"

	"minivm/ir"
	"minivm/isa"
)

// ───────────────────────── public types ─────────────────────────

// FunctionAssembly holds per-function metadata that mirrors the module header's
// function table entry.
type FunctionAssembly struct {
	Name     string
	FuncID   int
	Offset   int // byte offset in the code section
	Length   int // byte length of the function's code
	Params   int
	Locals   int
	Returns  int
	ConstOff int // index of this function's first constant in the global pool
	ConstLen int // number of constants belonging to this function
}

// Module is the output of Assemble: the complete encoded module blob together
// with per-function metadata and the decode table that was embedded.
type Module struct {
	Blob        []byte
	Functions   []FunctionAssembly
	DecodeTable [256]byte
}

// ───────────────────────── main entry point ─────────────────────────

// Assemble takes a slice of FunctionIR (each with its own constant pool) and
// produces a Module containing the serialized blob.  The first element of
// funcs is function 0, etc.  Returns an error on encoding overflow or
// unresolved labels.
func Assemble(funcs []*ir.FunctionIR) (*Module, error) {
	decode := isa.CanonicalDecode()

	// Build a reverse table: semantic op → wire byte.
	var encode [isa.NumOps]byte
	for op := 0; op < isa.NumOps; op++ {
		encode[op] = isa.Table[op].Canonical
	}

	// ── 1.  Assemble each function's code and merge constant pools ──

	var (
		allCode   []byte
		allConsts []ir.Value
		funs      []FunctionAssembly
	)

	for i, fn := range funcs {
		constOff := len(allConsts)
		allConsts = append(allConsts, fn.Constants...)

		code, err := assembleFunction(fn, encode)
		if err != nil {
			return nil, fmt.Errorf("function %q (#%d): %w", fn.Name, i, err)
		}

		funs = append(funs, FunctionAssembly{
			Name:     fn.Name,
			FuncID:   i,
			Offset:   len(allCode),
			Length:   len(code),
			Params:   fn.NumParams,
			Locals:   fn.NumLocals,
			Returns:  fn.NumReturns,
			ConstOff: constOff,
			ConstLen: len(fn.Constants),
		})
		allCode = append(allCode, code...)
	}

	// ── 2.  Serialize the module blob ──

	blob, err := serializeBlob(decode, funs, allConsts, allCode)
	if err != nil {
		return nil, err
	}

	return &Module{
		Blob:        blob,
		Functions:   funs,
		DecodeTable: decode,
	}, nil
}

// ───────────────────────── per-function assembly ─────────────────────────

// assembleFunction performs two-pass assembly on a single function's IR.
func assembleFunction(fn *ir.FunctionIR, encode [isa.NumOps]byte) ([]byte, error) {
	// ── Pass 1: compute byte offsets and build label map ──

	labels := make(map[int]int) // labelID → byte offset
	offsets := make([]int, len(fn.Instrs))
	pc := 0

	for i, instr := range fn.Instrs {
		offsets[i] = pc

		if instr.Op == isa.VM_IDLE && len(instr.Operands) > 0 {
			// This is a label-target NOP; record its offset.
			labels[instr.Operands[0]] = pc
		}

		info := isa.Lookup(instr.Op)
		pc += info.InstrLen()
	}

	// ── Pass 2: encode instructions ──

	code := make([]byte, 0, pc)

	for i, instr := range fn.Instrs {
		info := isa.Lookup(instr.Op)
		code = append(code, encode[instr.Op])

		// For label-target NOPs the operand is metadata, not a wire operand.
		if instr.Op == isa.VM_IDLE {
			continue
		}

		// Encode operands.
		opIdx := 0
		for _, arg := range info.Args {
			if opIdx >= len(instr.Operands) {
				return nil, fmt.Errorf("instruction %d (%s): missing operand %d", i, info.Mnemonic, opIdx)
			}
			val := instr.Operands[opIdx]
			opIdx++

			switch arg {
			case isa.ArgU8:
				if val < 0 || val > math.MaxUint8 {
					return nil, fmt.Errorf("instruction %d (%s): U8 operand %d out of range", i, info.Mnemonic, val)
				}
				code = append(code, byte(val))

			case isa.ArgU16:
				if val < 0 || val > math.MaxUint16 {
					return nil, fmt.Errorf("instruction %d (%s): U16 operand %d out of range", i, info.Mnemonic, val)
				}
				code = append(code, byte(val>>8), byte(val))

			case isa.ArgU24:
				if val < 0 || val > 0xFFFFFF {
					return nil, fmt.Errorf("instruction %d (%s): U24 operand %d out of range", i, info.Mnemonic, val)
				}
				code = append(code, byte(val>>16), byte(val>>8), byte(val))

			case isa.ArgRel16:
				// val is a label ID; resolve to a relative offset.
				target, ok := labels[val]
				if !ok {
					return nil, fmt.Errorf("instruction %d (%s): unresolved label L%d", i, info.Mnemonic, val)
				}
				nextPC := offsets[i] + info.InstrLen()
				delta := target - nextPC
				if delta < math.MinInt16 || delta > math.MaxInt16 {
					return nil, fmt.Errorf("instruction %d (%s): REL16 delta %d out of range", i, info.Mnemonic, delta)
				}
				// Encode as big-endian signed 16-bit.
				code = append(code, byte(int16(delta)>>8), byte(int16(delta)))

			default:
				return nil, fmt.Errorf("instruction %d (%s): unknown arg kind %d", i, info.Mnemonic, arg)
			}
		}
	}

	return code, nil
}

// ───────────────────────── blob serialization ─────────────────────────

func serializeBlob(decode [256]byte, funs []FunctionAssembly, consts []ir.Value, code []byte) ([]byte, error) {
	buf := make([]byte, 0, 1024+len(code))

	// ── Magic (4 bytes) ──
	buf = append(buf, 'M', 'V', '1', 0x00)

	// ── Version (U8) ──
	buf = append(buf, 1)

	// ── Flags (U8) ──
	buf = append(buf, 0)

	// ── ISA hash (4 bytes, raw) ──
	hashHex := isa.Hash() // e.g. "ba46ed62"
	hashBytes, err := hex.DecodeString(hashHex)
	if err != nil {
		return nil, fmt.Errorf("isa.Hash decode: %w", err)
	}
	buf = append(buf, hashBytes[:4]...)

	// ── Decode table (256 bytes) ──
	buf = append(buf, decode[:]...)

	// ── Function table ──
	if len(funs) > math.MaxUint16 {
		return nil, fmt.Errorf("too many functions: %d", len(funs))
	}
	buf = appendU16(buf, uint16(len(funs)))

	for _, f := range funs {
		// name_len (U8) + name bytes
		nameBytes := []byte(f.Name)
		if len(nameBytes) > math.MaxUint8 {
			return nil, fmt.Errorf("function name too long: %q", f.Name)
		}
		buf = append(buf, byte(len(nameBytes)))
		buf = append(buf, nameBytes...)

		// offset (U32)
		buf = appendU32(buf, uint32(f.Offset))
		// length (U32)
		buf = appendU32(buf, uint32(f.Length))
		// params (U8)
		buf = append(buf, byte(f.Params))
		// locals (U16)
		buf = appendU16(buf, uint16(f.Locals))
		// returns (U8)
		buf = append(buf, byte(f.Returns))
		// const_off (U16)
		buf = appendU16(buf, uint16(f.ConstOff))
		// const_len (U16)
		buf = appendU16(buf, uint16(f.ConstLen))
	}

	// ── Constant pool ──
	if len(consts) > math.MaxUint16 {
		return nil, fmt.Errorf("too many constants: %d", len(consts))
	}
	buf = appendU16(buf, uint16(len(consts)))

	for _, c := range consts {
		switch c.Kind {
		case ir.Int:
			buf = append(buf, 0) // kind = int
			buf = appendI64(buf, c.I64)
		case ir.Bool:
			buf = append(buf, 1) // kind = bool
			var v int64
			if c.B {
				v = 1
			}
			buf = appendI64(buf, v)
		default:
			return nil, fmt.Errorf("unsupported constant kind: %d", c.Kind)
		}
	}

	// ── Code section ──
	buf = appendU32(buf, uint32(len(code)))
	buf = append(buf, code...)

	return buf, nil
}

// ───────────────────────── helpers ─────────────────────────

func appendU16(buf []byte, v uint16) []byte {
	return append(buf, byte(v>>8), byte(v))
}

func appendU32(buf []byte, v uint32) []byte {
	var b [4]byte
	binary.BigEndian.PutUint32(b[:], v)
	return append(buf, b[:]...)
}

func appendI64(buf []byte, v int64) []byte {
	var b [8]byte
	binary.BigEndian.PutUint64(b[:], uint64(v))
	return append(buf, b[:]...)
}
