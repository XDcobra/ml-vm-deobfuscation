// Package ir defines the intermediate representation for minivm.
// A FunctionIR is a flat list of instructions produced by the lowering and
// consumed (and transformed) by the obfuscation pipeline before assembly.
package ir

import "minivm/isa"

// ValueKind tags the payload of a Value.
type ValueKind int

const (
	Int  ValueKind = 0
	Bool ValueKind = 1
	Nil  ValueKind = 2
)

// Value is a typed constant in the constant pool.
type Value struct {
	Kind ValueKind
	I64  int64
	B    bool
}

// IntVal creates an integer constant.
func IntVal(v int64) Value { return Value{Kind: Int, I64: v} }

// BoolVal creates a boolean constant.
func BoolVal(v bool) Value { return Value{Kind: Bool, B: v} }

// Instr is a single VM instruction in the IR.
type Instr struct {
	Op       isa.Op // semantic opcode
	Operands []int  // raw operand values (const index, slot, label ref, etc.)
	UID      int    // stable unique ID; assigned by lowering (1..N), passes use 1_000_000+
	Comment  string // optional annotation for debugging
}

// FunctionIR is the IR for a single compiled function.
type FunctionIR struct {
	Name       string
	Instrs     []Instr
	Constants  []Value
	NumLocals  int // number of local variable slots (params + declared locals)
	NumParams  int // how many of the first locals are parameters
	NumReturns int // number of return values (0 or 1)
}

// FunctionMeta holds non-IR metadata about a function, used by the assembler
// and label writer. This is filled by the pipeline after lowering.
type FunctionMeta struct {
	FuncID  int
	Offset  int // byte offset in the code section (filled by assembler)
	Length  int // byte length (filled by assembler)
	Returns int // number of return values
}

// Clone returns a deep copy of the FunctionIR.
func (f *FunctionIR) Clone() *FunctionIR {
	out := &FunctionIR{
		Name:       f.Name,
		NumLocals:  f.NumLocals,
		NumParams:  f.NumParams,
		NumReturns: f.NumReturns,
	}
	out.Instrs = make([]Instr, len(f.Instrs))
	for i, instr := range f.Instrs {
		out.Instrs[i] = Instr{
			Op:      instr.Op,
			UID:     instr.UID,
			Comment: instr.Comment,
		}
		if instr.Operands != nil {
			out.Instrs[i].Operands = make([]int, len(instr.Operands))
			copy(out.Instrs[i].Operands, instr.Operands)
		}
	}
	out.Constants = make([]Value, len(f.Constants))
	copy(out.Constants, f.Constants)
	return out
}
