// Package disasm decodes a minivm module blob into human-readable assembly text.
// It parses the self-describing module header and walks each function's code
// using the embedded decode table and the canonical ISA definition.
package disasm

import (
	"encoding/binary"
	"fmt"
	"strings"

	"minivm/ir"
	"minivm/isa"
)

// ───────────────────────── public API ─────────────────────────

// Disassemble parses a complete module blob and returns a formatted text listing
// of every function.
func Disassemble(blob []byte) (string, error) {
	mod, err := parseModule(blob)
	if err != nil {
		return "", fmt.Errorf("disasm: %w", err)
	}

	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("; minivm module  version=%d  funcs=%d  consts=%d  code=%d bytes\n",
		mod.version, len(mod.funcs), len(mod.consts), len(mod.code)))
	sb.WriteString(fmt.Sprintf("; isa_hash=%x\n\n", mod.isaHash))

	for _, fn := range mod.funcs {
		text, err := DisassembleFunction(
			mod.code[fn.offset:fn.offset+fn.length],
			mod.decode,
			fn.name,
			fn.offset,
		)
		if err != nil {
			return "", fmt.Errorf("disasm function %q: %w", fn.name, err)
		}
		sb.WriteString(text)
		sb.WriteByte('\n')
	}

	// Append constant pool.
	if len(mod.consts) > 0 {
		sb.WriteString("; ── constant pool ──\n")
		for i, c := range mod.consts {
			switch c.Kind {
			case ir.Int:
				sb.WriteString(fmt.Sprintf(";   [%d] int(%d)\n", i, c.I64))
			case ir.Bool:
				sb.WriteString(fmt.Sprintf(";   [%d] bool(%v)\n", i, c.B))
			}
		}
	}

	return sb.String(), nil
}

// DisassembleFunction decodes a single function's code bytes and returns the
// formatted listing.  `decode` is the 256-byte decode table, `name` the
// function name, and `baseOffset` its byte offset in the module's code section
// (used only for display).
func DisassembleFunction(code []byte, decode [256]byte, name string, baseOffset int) (string, error) {
	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("; function %s\n", name))

	pc := 0
	for pc < len(code) {
		addr := pc
		wireByte := code[pc]
		semOp := decode[wireByte]
		if semOp == 0xFF {
			return "", fmt.Errorf("offset %04x: unknown wire byte 0x%02x", baseOffset+addr, wireByte)
		}
		info := isa.Lookup(isa.Op(semOp))
		instrLen := info.InstrLen()

		if pc+instrLen > len(code) {
			return "", fmt.Errorf("offset %04x: instruction %s truncated", baseOffset+addr, info.Mnemonic)
		}

		pc++ // past opcode byte

		// Read operands.
		var operands []string
		for _, arg := range info.Args {
			switch arg {
			case isa.ArgU8:
				v := code[pc]
				operands = append(operands, fmt.Sprintf("%d", v))
				pc++

			case isa.ArgU16:
				v := binary.BigEndian.Uint16(code[pc : pc+2])
				operands = append(operands, fmt.Sprintf("%d", v))
				pc += 2

			case isa.ArgU24:
				v := uint32(code[pc])<<16 | uint32(code[pc+1])<<8 | uint32(code[pc+2])
				operands = append(operands, fmt.Sprintf("#%d", v))
				pc += 3

			case isa.ArgRel16:
				raw := int16(binary.BigEndian.Uint16(code[pc : pc+2]))
				// target = address_of_next_instruction + delta
				// address_of_next_instruction relative to function start = pc + 2
				target := (pc + 2) + int(raw)
				operands = append(operands, fmt.Sprintf("@%04x (delta=%+d)", target, raw))
				pc += 2
			}
		}

		// Format the line.
		operandStr := ""
		if len(operands) > 0 {
			operandStr = "  " + strings.Join(operands, ", ")
		}
		sb.WriteString(fmt.Sprintf("  %04x: %-10s%s\n", addr, info.Mnemonic, operandStr))
	}

	return sb.String(), nil
}

// ───────────────────────── module parser ─────────────────────────

type moduleParsed struct {
	version byte
	flags   byte
	isaHash [4]byte
	decode  [256]byte
	funcs   []funcEntry
	consts  []ir.Value
	code    []byte
}

type funcEntry struct {
	name     string
	offset   int
	length   int
	params   int
	locals   int
	returns  int
	constOff int
	constLen int
}

func parseModule(blob []byte) (*moduleParsed, error) {
	if len(blob) < 4 {
		return nil, fmt.Errorf("blob too short for magic")
	}

	r := &reader{data: blob}

	// Magic
	magic := r.readN(4)
	if magic[0] != 'M' || magic[1] != 'V' || magic[2] != '1' || magic[3] != 0x00 {
		return nil, fmt.Errorf("bad magic: %q", magic)
	}

	mod := &moduleParsed{}
	mod.version = r.readU8()
	mod.flags = r.readU8()

	// ISA hash
	copy(mod.isaHash[:], r.readN(4))

	// Decode table
	copy(mod.decode[:], r.readN(256))

	if r.err != nil {
		return nil, fmt.Errorf("header truncated: %w", r.err)
	}

	// Function table
	nFuncs := int(r.readU16())
	mod.funcs = make([]funcEntry, nFuncs)
	for i := 0; i < nFuncs; i++ {
		nameLen := int(r.readU8())
		nameBytes := r.readN(nameLen)
		mod.funcs[i] = funcEntry{
			name:     string(nameBytes),
			offset:   int(r.readU32()),
			length:   int(r.readU32()),
			params:   int(r.readU8()),
			locals:   int(r.readU16()),
			returns:  int(r.readU8()),
			constOff: int(r.readU16()),
			constLen: int(r.readU16()),
		}
	}

	if r.err != nil {
		return nil, fmt.Errorf("function table truncated: %w", r.err)
	}

	// Constant pool
	nConsts := int(r.readU16())
	mod.consts = make([]ir.Value, nConsts)
	for i := 0; i < nConsts; i++ {
		kind := r.readU8()
		valBytes := r.readN(8)
		if r.err != nil {
			return nil, fmt.Errorf("constant pool truncated: %w", r.err)
		}
		val := int64(binary.BigEndian.Uint64(valBytes))
		switch kind {
		case 0: // int
			mod.consts[i] = ir.Value{Kind: ir.Int, I64: val}
		case 1: // bool
			mod.consts[i] = ir.Value{Kind: ir.Bool, B: val != 0}
		default:
			return nil, fmt.Errorf("constant %d: unknown kind %d", i, kind)
		}
	}

	// Code section
	codeLen := int(r.readU32())
	if r.err != nil {
		return nil, fmt.Errorf("code header truncated: %w", r.err)
	}
	mod.code = r.readN(codeLen)
	if r.err != nil {
		return nil, fmt.Errorf("code section truncated: %w", r.err)
	}

	return mod, nil
}

// ───────────────────────── byte reader helper ─────────────────────────

type reader struct {
	data []byte
	pos  int
	err  error
}

func (r *reader) readN(n int) []byte {
	if r.err != nil {
		return make([]byte, n)
	}
	if r.pos+n > len(r.data) {
		r.err = fmt.Errorf("unexpected end of data at offset %d (need %d bytes)", r.pos, n)
		return make([]byte, n)
	}
	out := r.data[r.pos : r.pos+n]
	r.pos += n
	return out
}

func (r *reader) readU8() byte {
	b := r.readN(1)
	return b[0]
}

func (r *reader) readU16() uint16 {
	b := r.readN(2)
	return binary.BigEndian.Uint16(b)
}

func (r *reader) readU32() uint32 {
	b := r.readN(4)
	return binary.BigEndian.Uint32(b)
}
