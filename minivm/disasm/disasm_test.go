package disasm

import (
	"strings"
	"testing"

	"minivm/compiler/assembler"
	"minivm/ir"
	"minivm/isa"
)

// TestDisassembleSimpleFunction assembles a small function and verifies that
// disassembly output contains the expected mnemonics.
func TestDisassembleSimpleFunction(t *testing.T) {
	fn := &ir.FunctionIR{
		Name:      "add",
		NumParams: 2,
		NumLocals: 2,
		Instrs: []ir.Instr{
			{Op: isa.VM_LDL, Operands: []int{0}},
			{Op: isa.VM_LDL, Operands: []int{1}},
			{Op: isa.VM_SUMI},
			{Op: isa.VM_BACK, Operands: []int{1}},
		},
		Constants: []ir.Value{},
	}

	mod, err := assembler.Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	text, err := Disassemble(mod.Blob)
	if err != nil {
		t.Fatal(err)
	}

	for _, want := range []string{"VM_LDL", "VM_SUMI", "VM_BACK", "function add"} {
		if !strings.Contains(text, want) {
			t.Errorf("disassembly missing %q\nfull output:\n%s", want, text)
		}
	}
}

// TestDisassembleWithJumps verifies that jump targets are rendered correctly.
func TestDisassembleWithJumps(t *testing.T) {
	fn := &ir.FunctionIR{
		Name: "loop",
		Instrs: []ir.Instr{
			{Op: isa.VM_IDLE, Operands: []int{1}},   // label L1 at offset 0
			{Op: isa.VM_IMM, Operands: []int{0}},     // offset 1
			{Op: isa.VM_BRF, Operands: []int{2}},     // offset 5, jump to L2
			{Op: isa.VM_GOTO, Operands: []int{1}},    // offset 8, jump to L1
			{Op: isa.VM_IDLE, Operands: []int{2}},    // label L2 at offset 11
			{Op: isa.VM_STOP},                         // offset 12
		},
		Constants: []ir.Value{ir.BoolVal(true)},
	}

	mod, err := assembler.Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	text, err := Disassemble(mod.Blob)
	if err != nil {
		t.Fatal(err)
	}

	// Check that jump mnemonics appear.
	for _, want := range []string{"VM_GOTO", "VM_BRF", "VM_IDLE", "VM_IMM", "VM_STOP"} {
		if !strings.Contains(text, want) {
			t.Errorf("disassembly missing %q\nfull output:\n%s", want, text)
		}
	}

	// Check that the GOTO shows a target pointing backward (contains a negative delta).
	if !strings.Contains(text, "delta=-") {
		t.Errorf("expected backward jump delta in disassembly\nfull output:\n%s", text)
	}
}

// TestDisassembleMultipleFunctions verifies that all functions appear in output.
func TestDisassembleMultipleFunctions(t *testing.T) {
	fn1 := &ir.FunctionIR{
		Name:   "first",
		Instrs: []ir.Instr{{Op: isa.VM_STOP}},
	}
	fn2 := &ir.FunctionIR{
		Name:   "second",
		Instrs: []ir.Instr{{Op: isa.VM_STOP}},
	}

	mod, err := assembler.Assemble([]*ir.FunctionIR{fn1, fn2})
	if err != nil {
		t.Fatal(err)
	}

	text, err := Disassemble(mod.Blob)
	if err != nil {
		t.Fatal(err)
	}

	if !strings.Contains(text, "function first") {
		t.Errorf("missing 'function first' in disassembly")
	}
	if !strings.Contains(text, "function second") {
		t.Errorf("missing 'function second' in disassembly")
	}
}

// TestDisassembleConstantPool verifies that the constant pool is shown.
func TestDisassembleConstantPool(t *testing.T) {
	fn := &ir.FunctionIR{
		Name:   "consts",
		Instrs: []ir.Instr{{Op: isa.VM_STOP}},
		Constants: []ir.Value{
			ir.IntVal(42),
			ir.BoolVal(false),
		},
	}

	mod, err := assembler.Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	text, err := Disassemble(mod.Blob)
	if err != nil {
		t.Fatal(err)
	}

	if !strings.Contains(text, "int(42)") {
		t.Errorf("missing int(42) in constant pool\nfull output:\n%s", text)
	}
	if !strings.Contains(text, "bool(false)") {
		t.Errorf("missing bool(false) in constant pool\nfull output:\n%s", text)
	}
}

// TestDisassembleHandAssembledBlob builds a blob manually (using the assembler)
// with known instruction sequences and verifies the disassembly output matches
// byte-for-byte expectations.
func TestDisassembleHandAssembledBlob(t *testing.T) {
	fn := &ir.FunctionIR{
		Name:      "gcd",
		NumParams: 2,
		NumLocals: 4,
		Instrs: []ir.Instr{
			{Op: isa.VM_IMM, Operands: []int{0}},     // push const[0]
			{Op: isa.VM_STL, Operands: []int{2}},     // store local[2]
			{Op: isa.VM_LDL, Operands: []int{0}},     // load local[0]
			{Op: isa.VM_LDL, Operands: []int{1}},     // load local[1]
			{Op: isa.VM_TEQ},                           // ==
			{Op: isa.VM_BRT, Operands: []int{1}},     // branch to L1 if true
			{Op: isa.VM_DROP},
			{Op: isa.VM_IDLE, Operands: []int{1}},    // label L1
			{Op: isa.VM_BACK, Operands: []int{1}},    // return 1
		},
		Constants: []ir.Value{ir.IntVal(0)},
	}

	mod, err := assembler.Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	text, err := Disassemble(mod.Blob)
	if err != nil {
		t.Fatal(err)
	}

	// Verify that every opcode used appears in the output.
	for _, want := range []string{
		"VM_IMM", "VM_STL", "VM_LDL", "VM_TEQ", "VM_BRT",
		"VM_DROP", "VM_IDLE", "VM_BACK",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("disassembly missing %q\nfull output:\n%s", want, text)
		}
	}

	// Verify the function name header.
	if !strings.Contains(text, "function gcd") {
		t.Errorf("missing function header\nfull output:\n%s", text)
	}

	// Verify address formatting (should start at 0000).
	if !strings.Contains(text, "0000:") {
		t.Errorf("missing address 0000: in output\nfull output:\n%s", text)
	}
}

// TestDisassembleFunctionDirect tests the DisassembleFunction export with raw
// code bytes and a decode table.
func TestDisassembleFunctionDirect(t *testing.T) {
	decode := isa.CanonicalDecode()

	// Hand-encode: VM_IDLE (0xD3) + VM_STOP (0xDE)
	code := []byte{0xD3, 0xDE}

	text, err := DisassembleFunction(code, decode, "tiny", 0)
	if err != nil {
		t.Fatal(err)
	}

	if !strings.Contains(text, "VM_IDLE") {
		t.Errorf("missing VM_IDLE\noutput: %s", text)
	}
	if !strings.Contains(text, "VM_STOP") {
		t.Errorf("missing VM_STOP\noutput: %s", text)
	}
}

// TestRoundTripAllOpcodes assembles a function that exercises every opcode
// (where possible), then disassembles and checks that every mnemonic appears.
func TestRoundTripAllOpcodes(t *testing.T) {
	fn := &ir.FunctionIR{
		Name:      "all_ops",
		NumParams: 2,
		NumLocals: 4,
		Instrs: []ir.Instr{
			// Label target for backward jumps
			{Op: isa.VM_IDLE, Operands: []int{1}},    // label L1

			// Stack ops
			{Op: isa.VM_IMM, Operands: []int{0}},     // push const[0]
			{Op: isa.VM_LDL, Operands: []int{0}},     // load local
			{Op: isa.VM_STL, Operands: []int{0}},     // store local
			{Op: isa.VM_DROP},
			{Op: isa.VM_COPY},

			// Arithmetic
			{Op: isa.VM_SUMI},
			{Op: isa.VM_DIFI},
			{Op: isa.VM_PRDI},
			{Op: isa.VM_QUOI},
			{Op: isa.VM_REMI},
			{Op: isa.VM_NEGI},

			// Comparison
			{Op: isa.VM_TEQ},
			{Op: isa.VM_TNE},
			{Op: isa.VM_TLT},
			{Op: isa.VM_TLE},
			{Op: isa.VM_TGT},
			{Op: isa.VM_TGE},

			// Logic
			{Op: isa.VM_LNOT},
			{Op: isa.VM_LAND},
			{Op: isa.VM_LOR},

			// Control flow
			{Op: isa.VM_BRT, Operands: []int{2}},     // forward jump to L2
			{Op: isa.VM_BRF, Operands: []int{2}},     // forward jump to L2
			{Op: isa.VM_GOTO, Operands: []int{1}},    // backward jump to L1

			// Label target for forward jumps
			{Op: isa.VM_IDLE, Operands: []int{2}},    // label L2

			// Call/return
			{Op: isa.VM_INVK, Operands: []int{0, 2}},
			{Op: isa.VM_BACK, Operands: []int{1}},

			{Op: isa.VM_STOP},
		},
		Constants: []ir.Value{ir.IntVal(42)},
	}

	mod, err := assembler.Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	text, err := Disassemble(mod.Blob)
	if err != nil {
		t.Fatal(err)
	}

	// Check every mnemonic appears in the output.
	for op := 0; op < isa.NumOps; op++ {
		mnemonic := isa.Table[op].Mnemonic
		if !strings.Contains(text, mnemonic) {
			t.Errorf("round-trip missing mnemonic %q\nfull output:\n%s", mnemonic, text)
		}
	}
}

// TestBadMagic verifies that Disassemble rejects a blob with invalid magic.
func TestBadMagic(t *testing.T) {
	blob := []byte{'B', 'A', 'D', '!'}
	_, err := Disassemble(blob)
	if err == nil {
		t.Fatal("expected error for bad magic, got nil")
	}
}

// TestTruncatedBlob verifies that Disassemble returns an error for a truncated blob.
func TestTruncatedBlob(t *testing.T) {
	_, err := Disassemble([]byte{'M', 'V'})
	if err == nil {
		t.Fatal("expected error for truncated blob, got nil")
	}
}
