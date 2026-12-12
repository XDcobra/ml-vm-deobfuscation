// Package isa is the single source of truth for the minivm instruction set.
// Opcode identity, mnemonics, operand widths, and canonical wire bytes are
// defined here. Both assembler/ and runtime/ read Table. Never hard-code an
// opcode byte or operand width anywhere else.
package isa

import (
	"crypto/sha256"
	"fmt"
)

// Op is a semantic opcode (dense 0..NumOps-1). It never appears on the wire
// directly; the wire byte is looked up through a permutation table.
type Op uint8

const (
	VM_IMM  Op = 0  // push constant from pool
	VM_LDL  Op = 1  // load local
	VM_STL  Op = 2  // store local
	VM_DROP Op = 3  // pop and discard
	VM_COPY Op = 4  // duplicate top of stack
	VM_SUMI Op = 5  // int64 add
	VM_DIFI Op = 6  // int64 sub
	VM_PRDI Op = 7  // int64 mul
	VM_QUOI Op = 8  // int64 div
	VM_REMI Op = 9  // int64 mod
	VM_NEGI Op = 10 // int64 negate
	VM_TEQ  Op = 11 // ==
	VM_TNE  Op = 12 // !=
	VM_TLT  Op = 13 // <
	VM_TLE  Op = 14 // <=
	VM_TGT  Op = 15 // >
	VM_TGE  Op = 16 // >=
	VM_LNOT Op = 17 // boolean not
	VM_LAND Op = 18 // boolean and (eager)
	VM_LOR  Op = 19 // boolean or (eager)
	VM_GOTO Op = 20 // unconditional jump (REL16)
	VM_BRT  Op = 21 // branch if true (REL16)
	VM_BRF  Op = 22 // branch if false (REL16)
	VM_IDLE Op = 23 // nop
	VM_STOP Op = 24 // halt
	VM_INVK Op = 25 // call (U16 func id + U8 argc)
	VM_BACK Op = 26 // return (U8 nret)

	NumOps = 27
)

// ArgKind describes a single operand's encoding width.
type ArgKind uint8

const (
	ArgU8    ArgKind = 1
	ArgU16   ArgKind = 2
	ArgU24   ArgKind = 3
	ArgRel16 ArgKind = 4 // 2 bytes, signed
)

// ArgWidth returns the byte width of an argument kind.
func (k ArgKind) Width() int {
	switch k {
	case ArgU8:
		return 1
	case ArgU16, ArgRel16:
		return 2
	case ArgU24:
		return 3
	default:
		return 0
	}
}

// Info describes one semantic opcode.
type Info struct {
	Op        Op
	Mnemonic  string
	Canonical byte       // wire byte at T1 (no permutation)
	Args      []ArgKind  // operand layout
	Pop, Push int8       // static stack effect (-1 = depends on operand)
	Class     string     // "stack" | "arith" | "cmp" | "logic" | "cf" | "call" | "misc"
}

// InstrLen returns the total byte length of an instruction (1 opcode + operands).
func (info *Info) InstrLen() int {
	n := 1 // opcode byte
	for _, a := range info.Args {
		n += a.Width()
	}
	return n
}

// Table is the 27-row ISA definition.
var Table [NumOps]Info

func init() {
	Table = [NumOps]Info{
		{VM_IMM, "VM_IMM", 0x52, []ArgKind{ArgU24}, 0, 1, "stack"},
		{VM_LDL, "VM_LDL", 0x57, []ArgKind{ArgU24}, 0, 1, "stack"},
		{VM_STL, "VM_STL", 0x5B, []ArgKind{ArgU24}, 1, 0, "stack"},
		{VM_DROP, "VM_DROP", 0x5E, nil, 1, 0, "stack"},
		{VM_COPY, "VM_COPY", 0x63, nil, -1, -1, "stack"},
		{VM_SUMI, "VM_SUMI", 0x70, nil, 2, 1, "arith"},
		{VM_DIFI, "VM_DIFI", 0x74, nil, 2, 1, "arith"},
		{VM_PRDI, "VM_PRDI", 0x79, nil, 2, 1, "arith"},
		{VM_QUOI, "VM_QUOI", 0x7D, nil, 2, 1, "arith"},
		{VM_REMI, "VM_REMI", 0x82, nil, 2, 1, "arith"},
		{VM_NEGI, "VM_NEGI", 0x86, nil, 1, 1, "arith"},
		{VM_TEQ, "VM_TEQ", 0x91, nil, 2, 1, "cmp"},
		{VM_TNE, "VM_TNE", 0x94, nil, 2, 1, "cmp"},
		{VM_TLT, "VM_TLT", 0x98, nil, 2, 1, "cmp"},
		{VM_TLE, "VM_TLE", 0x9D, nil, 2, 1, "cmp"},
		{VM_TGT, "VM_TGT", 0xA1, nil, 2, 1, "cmp"},
		{VM_TGE, "VM_TGE", 0xA6, nil, 2, 1, "cmp"},
		{VM_LNOT, "VM_LNOT", 0xB0, nil, 1, 1, "logic"},
		{VM_LAND, "VM_LAND", 0xB5, nil, 2, 1, "logic"},
		{VM_LOR, "VM_LOR", 0xB9, nil, 2, 1, "logic"},
		{VM_GOTO, "VM_GOTO", 0xC4, []ArgKind{ArgRel16}, 0, 0, "cf"},
		{VM_BRT, "VM_BRT", 0xC8, []ArgKind{ArgRel16}, 1, 0, "cf"},
		{VM_BRF, "VM_BRF", 0xCD, []ArgKind{ArgRel16}, 1, 0, "cf"},
		{VM_IDLE, "VM_IDLE", 0xD3, nil, 0, 0, "misc"},
		{VM_STOP, "VM_STOP", 0xDE, nil, 0, 0, "misc"},
		{VM_INVK, "VM_INVK", 0xE2, []ArgKind{ArgU16, ArgU8}, -1, -1, "call"},
		{VM_BACK, "VM_BACK", 0xE7, []ArgKind{ArgU8}, -1, 0, "call"},
	}
}

// Lookup returns the Info for a semantic op.
func Lookup(op Op) Info {
	if int(op) >= NumOps {
		return Info{Mnemonic: "UNKNOWN"}
	}
	return Table[op]
}

// CanonicalDecode returns the canonical (T1) decode table: decode[wireByteValue] = semantic Op.
// Invalid entries are 0xFF.
func CanonicalDecode() [256]byte {
	var d [256]byte
	for i := range d {
		d[i] = 0xFF
	}
	for i := 0; i < NumOps; i++ {
		d[Table[i].Canonical] = byte(Table[i].Op)
	}
	return d
}

// Hash returns the first 4 bytes of SHA-256 over the serialized table, as a hex string.
func Hash() string {
	h := sha256.New()
	for i := 0; i < NumOps; i++ {
		t := &Table[i]
		fmt.Fprintf(h, "%d:%s:%02x:", t.Op, t.Mnemonic, t.Canonical)
		for _, a := range t.Args {
			fmt.Fprintf(h, "%d,", a)
		}
		fmt.Fprintf(h, ":%d:%d:%s\n", t.Pop, t.Push, t.Class)
	}
	sum := h.Sum(nil)
	return fmt.Sprintf("%x", sum[:4])
}
