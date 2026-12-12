package assembler

import (
	"encoding/binary"
	"encoding/hex"
	"math"
	"testing"

	"minivm/ir"
	"minivm/isa"
)

// ───────────────────────── encoding width tests ─────────────────────────

// TestEncodeU24 verifies that VM_IMM encodes its constant-pool index as a
// big-endian 3-byte (U24) value.
func TestEncodeU24(t *testing.T) {
	fn := &ir.FunctionIR{
		Name: "test_u24",
		Instrs: []ir.Instr{
			{Op: isa.VM_IMM, Operands: []int{0x010203}},
			{Op: isa.VM_STOP},
		},
		Constants: []ir.Value{ir.IntVal(42)},
	}

	mod, err := Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	// Extract the code section from the blob. The function starts at
	// offset 0 in the code section.
	code := extractCode(t, mod.Blob)

	// Wire byte for VM_IMM + 3 bytes of U24 + 1 byte for VM_STOP = 5 bytes
	if len(code) < 5 {
		t.Fatalf("code too short: %d bytes", len(code))
	}

	// Check the U24 operand bytes (big-endian).
	if code[1] != 0x01 || code[2] != 0x02 || code[3] != 0x03 {
		t.Errorf("U24 encoding: got %02x %02x %02x, want 01 02 03",
			code[1], code[2], code[3])
	}
}

// TestEncodeU16 verifies that VM_INVK encodes its function ID as a big-endian
// 2-byte (U16) value.
func TestEncodeU16(t *testing.T) {
	fn := &ir.FunctionIR{
		Name: "test_u16",
		Instrs: []ir.Instr{
			{Op: isa.VM_INVK, Operands: []int{0x0102, 3}}, // funcID=0x0102, argc=3
			{Op: isa.VM_STOP},
		},
	}

	mod, err := Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	code := extractCode(t, mod.Blob)

	// VM_INVK = 1 opcode + 2 (U16) + 1 (U8) = 4 bytes; + 1 for STOP = 5
	if len(code) < 5 {
		t.Fatalf("code too short: %d bytes", len(code))
	}

	// U16 function ID at code[1..2]
	funcID := binary.BigEndian.Uint16(code[1:3])
	if funcID != 0x0102 {
		t.Errorf("U16 funcID: got 0x%04x, want 0x0102", funcID)
	}

	// U8 argc at code[3]
	if code[3] != 3 {
		t.Errorf("U8 argc: got %d, want 3", code[3])
	}
}

// TestEncodeU8 verifies that VM_BACK encodes its return count as a single U8.
func TestEncodeU8(t *testing.T) {
	fn := &ir.FunctionIR{
		Name: "test_u8",
		Instrs: []ir.Instr{
			{Op: isa.VM_BACK, Operands: []int{1}},
		},
	}

	mod, err := Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	code := extractCode(t, mod.Blob)

	if len(code) < 2 {
		t.Fatalf("code too short: %d bytes", len(code))
	}

	if code[1] != 1 {
		t.Errorf("U8 nret: got %d, want 1", code[1])
	}
}

// ───────────────────────── label resolution tests ─────────────────────────

// TestForwardJump verifies that a forward VM_GOTO resolves to the correct
// positive REL16 delta.
func TestForwardJump(t *testing.T) {
	// Layout (byte offsets):
	//   0: VM_GOTO L1   (3 bytes: 1 opcode + 2 REL16)
	//   3: VM_IDLE       (1 byte, no-op filler)
	//   4: VM_IDLE [L1]  (1 byte, label target)
	//   5: VM_STOP       (1 byte)
	fn := &ir.FunctionIR{
		Name: "fwd_jump",
		Instrs: []ir.Instr{
			{Op: isa.VM_GOTO, Operands: []int{1}},           // jump to L1
			{Op: isa.VM_IDLE},                                // filler
			{Op: isa.VM_IDLE, Operands: []int{1}},           // label L1
			{Op: isa.VM_STOP},
		},
	}

	mod, err := Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	code := extractCode(t, mod.Blob)

	// GOTO is at offset 0, length 3 → next_instruction_address = 3
	// Target (L1) is at offset 4
	// delta = 4 - 3 = 1
	delta := int16(binary.BigEndian.Uint16(code[1:3]))
	if delta != 1 {
		t.Errorf("forward jump delta: got %d, want 1", delta)
	}
}

// TestBackwardJump verifies that a backward VM_BRT resolves to a negative
// REL16 delta.
func TestBackwardJump(t *testing.T) {
	// Layout:
	//   0: VM_IDLE [L1]  (1 byte, label target)
	//   1: VM_IDLE       (1 byte, filler)
	//   2: VM_BRT L1     (3 bytes)
	//   5: VM_STOP       (1 byte)
	fn := &ir.FunctionIR{
		Name: "back_jump",
		Instrs: []ir.Instr{
			{Op: isa.VM_IDLE, Operands: []int{1}},           // label L1 at offset 0
			{Op: isa.VM_IDLE},                                // filler
			{Op: isa.VM_BRT, Operands: []int{1}},            // branch to L1
			{Op: isa.VM_STOP},
		},
	}

	mod, err := Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	code := extractCode(t, mod.Blob)

	// BRT is at offset 2, length 3 → next_instruction_address = 5
	// Target (L1) is at offset 0
	// delta = 0 - 5 = -5
	delta := int16(binary.BigEndian.Uint16(code[3:5]))
	if delta != -5 {
		t.Errorf("backward jump delta: got %d, want -5", delta)
	}
}

// TestRel16Semantics verifies the REL16 formula: target = next_instr_addr + delta.
func TestRel16Semantics(t *testing.T) {
	// We create a longer sequence with multiple labels to verify the formula
	// more thoroughly.
	//   0: VM_IDLE [L1]   (1 byte)
	//   1: VM_IMM #0      (4 bytes)
	//   5: VM_BRF L1      (3 bytes) → next=8, target=0, delta=-8
	//   8: VM_GOTO L2     (3 bytes) → next=11, target=15, delta=4
	//  11: VM_IMM #0      (4 bytes)
	//  15: VM_IDLE [L2]   (1 byte)
	//  16: VM_STOP        (1 byte)
	fn := &ir.FunctionIR{
		Name: "rel16_check",
		Instrs: []ir.Instr{
			{Op: isa.VM_IDLE, Operands: []int{1}},    // L1 at 0
			{Op: isa.VM_IMM, Operands: []int{0}},     // at 1, len=4
			{Op: isa.VM_BRF, Operands: []int{1}},     // at 5, L1, len=3
			{Op: isa.VM_GOTO, Operands: []int{2}},    // at 8, L2, len=3
			{Op: isa.VM_IMM, Operands: []int{0}},     // at 11, len=4
			{Op: isa.VM_IDLE, Operands: []int{2}},    // L2 at 15
			{Op: isa.VM_STOP},                         // at 16
		},
		Constants: []ir.Value{ir.IntVal(0)},
	}

	mod, err := Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	code := extractCode(t, mod.Blob)

	// BRF at offset 5: delta should be 0 - 8 = -8
	brfDelta := int16(binary.BigEndian.Uint16(code[6:8]))
	if brfDelta != -8 {
		t.Errorf("BRF delta: got %d, want -8", brfDelta)
	}

	// GOTO at offset 8: delta should be 15 - 11 = 4
	gotoDelta := int16(binary.BigEndian.Uint16(code[9:11]))
	if gotoDelta != 4 {
		t.Errorf("GOTO delta: got %d, want 4", gotoDelta)
	}
}

// ───────────────────────── module blob structure tests ─────────────────────────

// TestMagicBytes verifies the first 4 bytes of the module blob.
func TestMagicBytes(t *testing.T) {
	fn := &ir.FunctionIR{
		Name:   "empty",
		Instrs: []ir.Instr{{Op: isa.VM_STOP}},
	}

	mod, err := Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	if len(mod.Blob) < 4 {
		t.Fatal("blob too short")
	}

	if mod.Blob[0] != 'M' || mod.Blob[1] != 'V' || mod.Blob[2] != '1' || mod.Blob[3] != 0x00 {
		t.Errorf("magic: got %q, want MV1\\x00", mod.Blob[:4])
	}
}

// TestVersionAndFlags verifies the version and flags bytes.
func TestVersionAndFlags(t *testing.T) {
	fn := &ir.FunctionIR{
		Name:   "empty",
		Instrs: []ir.Instr{{Op: isa.VM_STOP}},
	}

	mod, err := Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	if mod.Blob[4] != 1 {
		t.Errorf("version: got %d, want 1", mod.Blob[4])
	}
	if mod.Blob[5] != 0 {
		t.Errorf("flags: got %d, want 0", mod.Blob[5])
	}
}

// TestISAHashInBlob verifies the ISA hash matches isa.Hash().
func TestISAHashInBlob(t *testing.T) {
	fn := &ir.FunctionIR{
		Name:   "empty",
		Instrs: []ir.Instr{{Op: isa.VM_STOP}},
	}

	mod, err := Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	hashHex := isa.Hash()
	expected, _ := hex.DecodeString(hashHex)

	actual := mod.Blob[6:10]
	for i := 0; i < 4; i++ {
		if actual[i] != expected[i] {
			t.Errorf("isa_hash[%d]: got 0x%02x, want 0x%02x", i, actual[i], expected[i])
		}
	}
}

// TestRoundTripHeaderFields assembles a function and verifies that parsing the
// resulting blob recovers all header fields correctly.
func TestRoundTripHeaderFields(t *testing.T) {
	fn := &ir.FunctionIR{
		Name:      "adder",
		NumParams: 2,
		NumLocals: 3,
		Instrs: []ir.Instr{
			{Op: isa.VM_LDL, Operands: []int{0}},
			{Op: isa.VM_LDL, Operands: []int{1}},
			{Op: isa.VM_SUMI},
			{Op: isa.VM_BACK, Operands: []int{1}},
		},
		Constants: []ir.Value{ir.IntVal(100), ir.BoolVal(true)},
	}

	mod, err := Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	// Verify FunctionAssembly metadata.
	if len(mod.Functions) != 1 {
		t.Fatalf("expected 1 function, got %d", len(mod.Functions))
	}
	fa := mod.Functions[0]
	if fa.Name != "adder" {
		t.Errorf("name: got %q, want %q", fa.Name, "adder")
	}
	if fa.Params != 2 {
		t.Errorf("params: got %d, want 2", fa.Params)
	}
	if fa.Locals != 3 {
		t.Errorf("locals: got %d, want 3", fa.Locals)
	}
	if fa.ConstOff != 0 {
		t.Errorf("constOff: got %d, want 0", fa.ConstOff)
	}
	if fa.ConstLen != 2 {
		t.Errorf("constLen: got %d, want 2", fa.ConstLen)
	}

	// Verify the code length: LDL(4) + LDL(4) + SUMI(1) + BACK(2) = 11
	expectedLen := 4 + 4 + 1 + 2
	if fa.Length != expectedLen {
		t.Errorf("code length: got %d, want %d", fa.Length, expectedLen)
	}
}

// TestMultipleFunctions verifies that multiple functions are assembled
// contiguously, with correct offsets.
func TestMultipleFunctions(t *testing.T) {
	fn1 := &ir.FunctionIR{
		Name:   "f1",
		Instrs: []ir.Instr{{Op: isa.VM_STOP}}, // 1 byte
	}
	fn2 := &ir.FunctionIR{
		Name: "f2",
		Instrs: []ir.Instr{
			{Op: isa.VM_IMM, Operands: []int{0}}, // 4 bytes
			{Op: isa.VM_STOP},                     // 1 byte
		},
		Constants: []ir.Value{ir.IntVal(42)},
	}

	mod, err := Assemble([]*ir.FunctionIR{fn1, fn2})
	if err != nil {
		t.Fatal(err)
	}

	if len(mod.Functions) != 2 {
		t.Fatalf("expected 2 functions, got %d", len(mod.Functions))
	}

	if mod.Functions[0].Offset != 0 {
		t.Errorf("f1 offset: got %d, want 0", mod.Functions[0].Offset)
	}
	if mod.Functions[0].Length != 1 {
		t.Errorf("f1 length: got %d, want 1", mod.Functions[0].Length)
	}

	if mod.Functions[1].Offset != 1 {
		t.Errorf("f2 offset: got %d, want 1", mod.Functions[1].Offset)
	}
	if mod.Functions[1].Length != 5 {
		t.Errorf("f2 length: got %d, want 5", mod.Functions[1].Length)
	}

	// f2's constants should have constOff = 0 (f1 has none) — wait, fn1 has 0 consts.
	if mod.Functions[1].ConstOff != 0 {
		t.Errorf("f2 constOff: got %d, want 0", mod.Functions[1].ConstOff)
	}
	if mod.Functions[1].ConstLen != 1 {
		t.Errorf("f2 constLen: got %d, want 1", mod.Functions[1].ConstLen)
	}
}

// TestConstantPoolEncoding verifies that constants are encoded correctly
// (kind byte + 8-byte big-endian value).
func TestConstantPoolEncoding(t *testing.T) {
	fn := &ir.FunctionIR{
		Name: "consts",
		Instrs: []ir.Instr{
			{Op: isa.VM_STOP},
		},
		Constants: []ir.Value{
			ir.IntVal(0x0102030405060708),
			ir.BoolVal(true),
			ir.IntVal(-1),
		},
	}

	mod, err := Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	// Find the constant pool in the blob. It starts after the function table,
	// has a 2-byte count followed by entries of 1+8=9 bytes each.
	constData := extractConstPool(t, mod.Blob)

	// Check count.
	nConsts := binary.BigEndian.Uint16(constData[:2])
	if nConsts != 3 {
		t.Fatalf("constant count: got %d, want 3", nConsts)
	}

	// Const 0: kind=0 (int), value=0x0102030405060708
	off := 2
	if constData[off] != 0 {
		t.Errorf("const[0] kind: got %d, want 0", constData[off])
	}
	v0 := binary.BigEndian.Uint64(constData[off+1 : off+9])
	if v0 != 0x0102030405060708 {
		t.Errorf("const[0] value: got 0x%016x, want 0x0102030405060708", v0)
	}

	// Const 1: kind=1 (bool), value=1
	off += 9
	if constData[off] != 1 {
		t.Errorf("const[1] kind: got %d, want 1", constData[off])
	}
	v1 := binary.BigEndian.Uint64(constData[off+1 : off+9])
	if v1 != 1 {
		t.Errorf("const[1] value: got %d, want 1", v1)
	}

	// Const 2: kind=0 (int), value=-1 = 0xFFFFFFFFFFFFFFFF
	off += 9
	if constData[off] != 0 {
		t.Errorf("const[2] kind: got %d, want 0", constData[off])
	}
	v2 := int64(binary.BigEndian.Uint64(constData[off+1 : off+9]))
	if v2 != -1 {
		t.Errorf("const[2] value: got %d, want -1", v2)
	}
}

// TestUnresolvedLabel verifies that a jump to a nonexistent label produces an error.
func TestUnresolvedLabel(t *testing.T) {
	fn := &ir.FunctionIR{
		Name: "bad_label",
		Instrs: []ir.Instr{
			{Op: isa.VM_GOTO, Operands: []int{999}}, // no label 999
		},
	}

	_, err := Assemble([]*ir.FunctionIR{fn})
	if err == nil {
		t.Fatal("expected error for unresolved label, got nil")
	}
}

// TestU24MaxValue verifies that a U24 operand at the maximum value (0xFFFFFF)
// encodes correctly.
func TestU24MaxValue(t *testing.T) {
	fn := &ir.FunctionIR{
		Name: "max_u24",
		Instrs: []ir.Instr{
			{Op: isa.VM_IMM, Operands: []int{0xFFFFFF}},
			{Op: isa.VM_STOP},
		},
		Constants: []ir.Value{ir.IntVal(0)},
	}

	mod, err := Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatal(err)
	}

	code := extractCode(t, mod.Blob)

	if code[1] != 0xFF || code[2] != 0xFF || code[3] != 0xFF {
		t.Errorf("U24 max: got %02x %02x %02x, want FF FF FF",
			code[1], code[2], code[3])
	}
}

// TestU24Overflow verifies that a value > 0xFFFFFF is rejected.
func TestU24Overflow(t *testing.T) {
	fn := &ir.FunctionIR{
		Name: "overflow_u24",
		Instrs: []ir.Instr{
			{Op: isa.VM_IMM, Operands: []int{0x1000000}},
			{Op: isa.VM_STOP},
		},
		Constants: []ir.Value{ir.IntVal(0)},
	}

	_, err := Assemble([]*ir.FunctionIR{fn})
	if err == nil {
		t.Fatal("expected error for U24 overflow, got nil")
	}
}

// TestRel16MaxRange verifies that jumps at the boundary of int16 range work.
func TestRel16MaxRange(t *testing.T) {
	// We can't easily create a function with a 32 KB jump, but we can verify
	// that the assembler rejects an out-of-range case by constructing a very
	// large function. Instead, let's verify the encoder logic directly:
	// create a jump whose delta is exactly MaxInt16 (32767) by placing
	// enough NOPs between the jump and the label.
	instrs := make([]ir.Instr, 0)
	// GOTO at position 0, length 3 → next_instr = 3
	// We need target offset = 3 + 32767 = 32770
	// Each IDLE is 1 byte. We need 32770 - 3 = 32767 filler NOPs between
	// GOTO (at 0) and the label (at 32770).
	// But position 0 = GOTO (3 bytes), position 3..32769 = 32767 NOPs.
	// Position 32770 = label NOP.
	instrs = append(instrs, ir.Instr{Op: isa.VM_GOTO, Operands: []int{1}})
	for i := 0; i < 32767; i++ {
		instrs = append(instrs, ir.Instr{Op: isa.VM_IDLE})
	}
	instrs = append(instrs, ir.Instr{Op: isa.VM_IDLE, Operands: []int{1}}) // label at 32770
	instrs = append(instrs, ir.Instr{Op: isa.VM_STOP})

	fn := &ir.FunctionIR{
		Name:   "max_rel16",
		Instrs: instrs,
	}

	mod, err := Assemble([]*ir.FunctionIR{fn})
	if err != nil {
		t.Fatalf("expected success at max int16: %v", err)
	}

	code := extractCode(t, mod.Blob)
	delta := int16(binary.BigEndian.Uint16(code[1:3]))
	if delta != math.MaxInt16 {
		t.Errorf("max REL16: got %d, want %d", delta, math.MaxInt16)
	}
}

// ───────────────────────── helpers ─────────────────────────

// extractCode finds the code section in the module blob (the last code_len bytes).
func extractCode(t *testing.T, blob []byte) []byte {
	t.Helper()
	// Walk the blob to find the code section.
	// Fixed header: 4 (magic) + 1 (version) + 1 (flags) + 4 (isa hash) + 256 (decode) = 266
	pos := 266

	// Skip function table.
	if pos+2 > len(blob) {
		t.Fatal("blob too short for function count")
	}
	nFuncs := int(binary.BigEndian.Uint16(blob[pos : pos+2]))
	pos += 2
	for i := 0; i < nFuncs; i++ {
		if pos >= len(blob) {
			t.Fatal("blob truncated in function table")
		}
		nameLen := int(blob[pos])
		pos += 1 + nameLen // name_len + name
		pos += 4 + 4       // offset + length
		pos += 1 + 2 + 1   // params + locals + returns
		pos += 2 + 2       // const_off + const_len
	}

	// Skip constant pool.
	nConsts := int(binary.BigEndian.Uint16(blob[pos : pos+2]))
	pos += 2
	pos += nConsts * 9 // kind(1) + value(8)

	// Code section.
	codeLen := int(binary.BigEndian.Uint32(blob[pos : pos+4]))
	pos += 4
	return blob[pos : pos+codeLen]
}

// extractConstPool returns the raw constant pool bytes (starting with the U16 count).
func extractConstPool(t *testing.T, blob []byte) []byte {
	t.Helper()
	pos := 266 // after fixed header

	// Skip function table.
	nFuncs := int(binary.BigEndian.Uint16(blob[pos : pos+2]))
	pos += 2
	for i := 0; i < nFuncs; i++ {
		nameLen := int(blob[pos])
		pos += 1 + nameLen
		pos += 4 + 4
		pos += 1 + 2 + 1
		pos += 2 + 2
	}

	// Constant pool starts here.
	nConsts := int(binary.BigEndian.Uint16(blob[pos : pos+2]))
	constLen := 2 + nConsts*9
	return blob[pos : pos+constLen]
}
