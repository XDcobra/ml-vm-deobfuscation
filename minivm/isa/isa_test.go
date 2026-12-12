package isa

import (
	"testing"
)

func TestCanonicalBytesAreUnique(t *testing.T) {
	seen := make(map[byte]string)
	for i := 0; i < NumOps; i++ {
		info := &Table[i]
		if prev, ok := seen[info.Canonical]; ok {
			t.Errorf("duplicate canonical byte 0x%02X: %s and %s", info.Canonical, prev, info.Mnemonic)
		}
		seen[info.Canonical] = info.Mnemonic
	}
}

func TestCanonicalBytesNotInReservedRange(t *testing.T) {
	for i := 0; i < NumOps; i++ {
		info := &Table[i]
		if info.Canonical <= 0x0F {
			t.Errorf("%s: canonical byte 0x%02X is in reserved range 0x00-0x0F", info.Mnemonic, info.Canonical)
		}
	}
}

func TestNoConsecutiveCanonicalBytes(t *testing.T) {
	// Collect all canonical bytes and check no two are consecutive.
	bytes := make(map[byte]string)
	for i := 0; i < NumOps; i++ {
		bytes[Table[i].Canonical] = Table[i].Mnemonic
	}
	for b, name := range bytes {
		if neighbor, ok := bytes[b+1]; ok {
			t.Errorf("consecutive canonical bytes: %s (0x%02X) and %s (0x%02X)",
				name, b, neighbor, b+1)
		}
	}
}

func TestOperandLayoutsMatchSpec(t *testing.T) {
	// VM_IMM, VM_LDL, VM_STL use U24
	for _, op := range []Op{VM_IMM, VM_LDL, VM_STL} {
		info := Lookup(op)
		if len(info.Args) != 1 || info.Args[0] != ArgU24 {
			t.Errorf("%s: expected [U24] operand, got %v", info.Mnemonic, info.Args)
		}
	}

	// VM_GOTO, VM_BRT, VM_BRF use REL16
	for _, op := range []Op{VM_GOTO, VM_BRT, VM_BRF} {
		info := Lookup(op)
		if len(info.Args) != 1 || info.Args[0] != ArgRel16 {
			t.Errorf("%s: expected [Rel16] operand, got %v", info.Mnemonic, info.Args)
		}
	}

	// VM_INVK uses U16 + U8
	{
		info := Lookup(VM_INVK)
		if len(info.Args) != 2 || info.Args[0] != ArgU16 || info.Args[1] != ArgU8 {
			t.Errorf("VM_INVK: expected [U16, U8] operands, got %v", info.Args)
		}
	}

	// VM_BACK uses U8
	{
		info := Lookup(VM_BACK)
		if len(info.Args) != 1 || info.Args[0] != ArgU8 {
			t.Errorf("VM_BACK: expected [U8] operand, got %v", info.Args)
		}
	}

	// Arithmetic ops have no operands
	for _, op := range []Op{VM_SUMI, VM_DIFI, VM_PRDI, VM_QUOI, VM_REMI, VM_NEGI} {
		info := Lookup(op)
		if len(info.Args) != 0 {
			t.Errorf("%s: expected no operands, got %v", info.Mnemonic, info.Args)
		}
	}
}

func TestTableIsComplete(t *testing.T) {
	for i := 0; i < NumOps; i++ {
		info := &Table[i]
		if info.Mnemonic == "" {
			t.Errorf("opcode %d has empty mnemonic", i)
		}
		if info.Canonical == 0 {
			t.Errorf("opcode %d (%s) has zero canonical byte", i, info.Mnemonic)
		}
		if info.Class == "" {
			t.Errorf("opcode %d (%s) has empty class", i, info.Mnemonic)
		}
		if int(info.Op) != i {
			t.Errorf("Table[%d].Op = %d, want %d", i, info.Op, i)
		}
	}
}

func TestCanonicalDecodeRoundTrip(t *testing.T) {
	decode := CanonicalDecode()

	// Every canonical byte should map back to its semantic op.
	for i := 0; i < NumOps; i++ {
		wire := Table[i].Canonical
		sem := decode[wire]
		if sem != byte(Table[i].Op) {
			t.Errorf("CanonicalDecode[0x%02X] = %d, want %d (%s)",
				wire, sem, Table[i].Op, Table[i].Mnemonic)
		}
	}

	// Non-canonical bytes should be 0xFF.
	canonicals := make(map[byte]bool)
	for i := 0; i < NumOps; i++ {
		canonicals[Table[i].Canonical] = true
	}
	for b := 0; b < 256; b++ {
		if !canonicals[byte(b)] && decode[b] != 0xFF {
			t.Errorf("CanonicalDecode[0x%02X] = %d, want 0xFF (not a canonical byte)", b, decode[b])
		}
	}
}

func TestInstrLen(t *testing.T) {
	cases := []struct {
		op      Op
		wantLen int
	}{
		{VM_IMM, 4},  // 1 opcode + 3 (U24)
		{VM_LDL, 4},  // 1 opcode + 3 (U24)
		{VM_STL, 4},  // 1 opcode + 3 (U24)
		{VM_DROP, 1},  // 1 opcode only
		{VM_COPY, 1},
		{VM_SUMI, 1},
		{VM_GOTO, 3},  // 1 opcode + 2 (REL16)
		{VM_BRT, 3},
		{VM_BRF, 3},
		{VM_IDLE, 1},
		{VM_STOP, 1},
		{VM_INVK, 4},  // 1 opcode + 2 (U16) + 1 (U8)
		{VM_BACK, 2},  // 1 opcode + 1 (U8)
	}
	for _, tc := range cases {
		info := Lookup(tc.op)
		got := info.InstrLen()
		if got != tc.wantLen {
			t.Errorf("%s.InstrLen() = %d, want %d", info.Mnemonic, got, tc.wantLen)
		}
	}
}

func TestHashDeterministic(t *testing.T) {
	h1 := Hash()
	h2 := Hash()
	if h1 != h2 {
		t.Errorf("Hash() not deterministic: %q vs %q", h1, h2)
	}
	if len(h1) != 8 { // 4 bytes = 8 hex chars
		t.Errorf("Hash() length = %d, want 8 hex chars", len(h1))
	}
}

func TestLookupUnknownOp(t *testing.T) {
	info := Lookup(Op(255))
	if info.Mnemonic != "UNKNOWN" {
		t.Errorf("Lookup(255).Mnemonic = %q, want 'UNKNOWN'", info.Mnemonic)
	}
}

func TestArgKindWidth(t *testing.T) {
	cases := []struct {
		kind ArgKind
		want int
	}{
		{ArgU8, 1},
		{ArgU16, 2},
		{ArgU24, 3},
		{ArgRel16, 2},
		{ArgKind(0), 0},   // invalid
		{ArgKind(99), 0},  // invalid
	}
	for _, tc := range cases {
		got := tc.kind.Width()
		if got != tc.want {
			t.Errorf("ArgKind(%d).Width() = %d, want %d", tc.kind, got, tc.want)
		}
	}
}
