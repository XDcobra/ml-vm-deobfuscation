package runtime

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"strings"
	"testing"

	"minivm/isa"
)

// ── Blob builder helpers ────────────────────────────────────────────

// buildBlob constructs a valid module blob from the given functions, constants,
// and code. It uses the canonical decode table and current ISA hash.
func buildBlob(funcs []blobFunc, consts []blobConst, code []byte) []byte {
	var buf bytes.Buffer

	// Magic.
	buf.Write([]byte{'M', 'V', '1', 0x00})
	// Version.
	buf.WriteByte(1)
	// Flags.
	buf.WriteByte(0)
	// ISA hash.
	hashStr := isa.Hash()
	hashBytes, _ := hex.DecodeString(hashStr)
	buf.Write(hashBytes)
	// Decode table.
	dec := isa.CanonicalDecode()
	buf.Write(dec[:])

	// n_funcs.
	writeU16(&buf, uint16(len(funcs)))
	for _, f := range funcs {
		buf.WriteByte(byte(len(f.name)))
		buf.WriteString(f.name)
		writeU32(&buf, uint32(f.offset))
		writeU32(&buf, uint32(f.length))
		buf.WriteByte(byte(f.params))
		writeU16(&buf, uint16(f.locals))
		buf.WriteByte(byte(f.returns))
		writeU16(&buf, uint16(f.constOff))
		writeU16(&buf, uint16(f.constLen))
	}

	// n_consts.
	writeU16(&buf, uint16(len(consts)))
	for _, c := range consts {
		buf.WriteByte(c.kind)
		writeU64(&buf, uint64(c.value))
	}

	// code_len + code.
	writeU32(&buf, uint32(len(code)))
	buf.Write(code)

	return buf.Bytes()
}

type blobFunc struct {
	name                 string
	offset, length       int
	params, locals       int
	returns              int
	constOff, constLen   int
}

type blobConst struct {
	kind  byte // 0 = int, 1 = bool
	value int64
}

func writeU16(buf *bytes.Buffer, v uint16) {
	var b [2]byte
	binary.BigEndian.PutUint16(b[:], v)
	buf.Write(b[:])
}

func writeU32(buf *bytes.Buffer, v uint32) {
	var b [4]byte
	binary.BigEndian.PutUint32(b[:], v)
	buf.Write(b[:])
}

func writeU64(buf *bytes.Buffer, v uint64) {
	var b [8]byte
	binary.BigEndian.PutUint64(b[:], v)
	buf.Write(b[:])
}

// emitOp emits the canonical wire byte for an opcode.
func emitOp(code *bytes.Buffer, op isa.Op) {
	code.WriteByte(isa.Table[op].Canonical)
}

// emitU8 emits a single byte operand.
func emitU8(code *bytes.Buffer, v int) {
	code.WriteByte(byte(v))
}

// emitU16 emits a 2-byte big-endian operand.
func emitU16(code *bytes.Buffer, v int) {
	var b [2]byte
	binary.BigEndian.PutUint16(b[:], uint16(v))
	code.Write(b[:])
}

// emitU24 emits a 3-byte big-endian operand.
func emitU24(code *bytes.Buffer, v int) {
	code.WriteByte(byte(v >> 16))
	code.WriteByte(byte(v >> 8))
	code.WriteByte(byte(v))
}

// emitRel16 emits a 2-byte signed big-endian relative offset.
func emitRel16(code *bytes.Buffer, v int16) {
	var b [2]byte
	binary.BigEndian.PutUint16(b[:], uint16(v))
	code.Write(b[:])
}

// ── Tests ───────────────────────────────────────────────────────────

func TestRegisterModule(t *testing.T) {
	var code bytes.Buffer
	// A trivial function: push const 0, return 1 value.
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 0)
	emitOp(&code, isa.VM_BACK)
	emitU8(&code, 1)

	blob := buildBlob(
		[]blobFunc{{name: "answer", offset: 0, length: code.Len(), params: 0, locals: 0, returns: 1, constOff: 0, constLen: 1}},
		[]blobConst{{kind: 0, value: 42}},
		code.Bytes(),
	)

	mod, err := RegisterModule(blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	if len(mod.Funcs) != 1 {
		t.Fatalf("expected 1 function, got %d", len(mod.Funcs))
	}
	fn, ok := mod.Funcs["answer"]
	if !ok {
		t.Fatal("function 'answer' not found")
	}
	if fn.Params != 0 || fn.Returns != 1 {
		t.Errorf("params=%d returns=%d, want 0/1", fn.Params, fn.Returns)
	}
	if len(mod.Consts) != 1 || mod.Consts[0].I64 != 42 {
		t.Errorf("consts=%v, want [42]", mod.Consts)
	}
}

func TestRegisterModuleBadMagic(t *testing.T) {
	blob := []byte{'X', 'X', 'X', 'X', 1, 0}
	blob = append(blob, make([]byte, 300)...) // pad
	_, err := RegisterModule(blob)
	if err == nil {
		t.Fatal("expected error for bad magic")
	}
	if !strings.Contains(err.Error(), "magic") {
		t.Errorf("error should mention magic: %v", err)
	}
}

func TestAddTwoInts(t *testing.T) {
	// Function: push const[0] (10), push const[1] (32), add, return.
	var code bytes.Buffer
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 0) // const 10
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 1) // const 32
	emitOp(&code, isa.VM_SUMI)
	emitOp(&code, isa.VM_BACK)
	emitU8(&code, 1)

	blob := buildBlob(
		[]blobFunc{{name: "add", offset: 0, length: code.Len(), params: 0, locals: 0, returns: 1, constOff: 0, constLen: 2}},
		[]blobConst{{kind: 0, value: 10}, {kind: 0, value: 32}},
		code.Bytes(),
	)
	mod, err := RegisterModule(blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	result, err := Call(mod, "add")
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	if result.(int64) != 42 {
		t.Errorf("add() = %v, want 42", result)
	}
}

func TestAddWithParams(t *testing.T) {
	// Function(a, b): load a, load b, add, return.
	var code bytes.Buffer
	emitOp(&code, isa.VM_LDL)
	emitU24(&code, 0) // local 0 = param a
	emitOp(&code, isa.VM_LDL)
	emitU24(&code, 1) // local 1 = param b
	emitOp(&code, isa.VM_SUMI)
	emitOp(&code, isa.VM_BACK)
	emitU8(&code, 1)

	blob := buildBlob(
		[]blobFunc{{name: "add", offset: 0, length: code.Len(), params: 2, locals: 2, returns: 1, constOff: 0, constLen: 0}},
		nil,
		code.Bytes(),
	)
	mod, err := RegisterModule(blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	result, err := Call(mod, "add", 100, 200)
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	if result.(int64) != 300 {
		t.Errorf("add(100, 200) = %v, want 300", result)
	}
}

func TestDivByZero(t *testing.T) {
	// push 10, push 0, div -> error
	var code bytes.Buffer
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 0) // 10
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 1) // 0
	emitOp(&code, isa.VM_QUOI)
	emitOp(&code, isa.VM_BACK)
	emitU8(&code, 1)

	blob := buildBlob(
		[]blobFunc{{name: "divz", offset: 0, length: code.Len(), params: 0, locals: 0, returns: 1, constOff: 0, constLen: 2}},
		[]blobConst{{kind: 0, value: 10}, {kind: 0, value: 0}},
		code.Bytes(),
	)
	mod, err := RegisterModule(blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	_, err = Call(mod, "divz")
	if err == nil {
		t.Fatal("expected division by zero error")
	}
	if !strings.Contains(err.Error(), "division by zero") {
		t.Errorf("error should mention div by zero: %v", err)
	}
}

func TestModByZero(t *testing.T) {
	var code bytes.Buffer
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 0) // 10
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 1) // 0
	emitOp(&code, isa.VM_REMI)
	emitOp(&code, isa.VM_BACK)
	emitU8(&code, 1)

	blob := buildBlob(
		[]blobFunc{{name: "modz", offset: 0, length: code.Len(), params: 0, locals: 0, returns: 1, constOff: 0, constLen: 2}},
		[]blobConst{{kind: 0, value: 10}, {kind: 0, value: 0}},
		code.Bytes(),
	)
	mod, err := RegisterModule(blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	_, err = Call(mod, "modz")
	if err == nil {
		t.Fatal("expected modulo by zero error")
	}
	if !strings.Contains(err.Error(), "modulo by zero") {
		t.Errorf("error should mention mod by zero: %v", err)
	}
}

func TestSimpleLoop(t *testing.T) {
	// Computes sum 1..5 using a loop.
	//
	// locals: [i=0, sum=1, limit=2]
	// constants: [1 (idx 0), 0 (idx 1), 5 (idx 2)]
	//
	// Bytecode:
	//   0: VM_IMM 1    -> push 0 (init sum)
	//   4: VM_STL 1    -> sum = 0
	//   8: VM_IMM 0    -> push 1 (init i)
	//  12: VM_STL 0    -> i = 1
	//
	// loop: (offset 16)
	//  16: VM_LDL 0    -> push i
	//  20: VM_IMM 2    -> push 5
	//  24: VM_TGT      -> i > 5?
	//  25: VM_BRT +exit -> if true, jump to exit
	//
	//  28: VM_LDL 1    -> push sum
	//  32: VM_LDL 0    -> push i
	//  36: VM_SUMI     -> sum + i
	//  37: VM_STL 1    -> sum = sum + i
	//
	//  41: VM_LDL 0    -> push i
	//  45: VM_IMM 0    -> push 1
	//  49: VM_SUMI     -> i + 1
	//  50: VM_STL 0    -> i = i + 1
	//
	//  54: VM_GOTO -back -> jump to loop
	//
	// exit: (offset 57)
	//  57: VM_LDL 1    -> push sum
	//  61: VM_BACK 1   -> return sum

	var code bytes.Buffer

	// Init sum = 0.
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 1) // const[1] = 0
	emitOp(&code, isa.VM_STL)
	emitU24(&code, 1) // local[1] = sum

	// Init i = 1.
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 0) // const[0] = 1
	emitOp(&code, isa.VM_STL)
	emitU24(&code, 0) // local[0] = i

	loopStart := code.Len() // 16

	// Check: i > 5?
	emitOp(&code, isa.VM_LDL)
	emitU24(&code, 0) // push i
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 2) // push 5
	emitOp(&code, isa.VM_TGT) // i > 5

	// BRT to exit. We need to compute the relative offset.
	// After reading the 3-byte BRT instruction (1 op + 2 rel16),
	// ip will be at code.Len()+3. We want to jump to "exit" which
	// we'll calculate after the loop body.
	brtPos := code.Len()
	emitOp(&code, isa.VM_BRT)
	emitRel16(&code, 0) // placeholder

	// Body: sum += i
	emitOp(&code, isa.VM_LDL)
	emitU24(&code, 1) // push sum
	emitOp(&code, isa.VM_LDL)
	emitU24(&code, 0) // push i
	emitOp(&code, isa.VM_SUMI)
	emitOp(&code, isa.VM_STL)
	emitU24(&code, 1) // sum = sum + i

	// i += 1
	emitOp(&code, isa.VM_LDL)
	emitU24(&code, 0) // push i
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 0) // push 1
	emitOp(&code, isa.VM_SUMI)
	emitOp(&code, isa.VM_STL)
	emitU24(&code, 0) // i = i + 1

	// GOTO loop start.
	gotoPos := code.Len()
	emitOp(&code, isa.VM_GOTO)
	// After reading the 3-byte GOTO, ip is at gotoPos+3.
	// We want ip + rel16 = loopStart, so rel16 = loopStart - (gotoPos+3).
	backRel := int16(loopStart - (gotoPos + 3))
	emitRel16(&code, backRel)

	exitPos := code.Len() // where "exit" is

	// Return sum.
	emitOp(&code, isa.VM_LDL)
	emitU24(&code, 1) // push sum
	emitOp(&code, isa.VM_BACK)
	emitU8(&code, 1)

	// Patch the BRT: after reading the 3-byte BRT, ip is at brtPos+3.
	// We want ip + rel16 = exitPos, so rel16 = exitPos - (brtPos+3).
	fwdRel := int16(exitPos - (brtPos + 3))
	codeBytes := code.Bytes()
	binary.BigEndian.PutUint16(codeBytes[brtPos+1:brtPos+3], uint16(fwdRel))

	blob := buildBlob(
		[]blobFunc{{name: "sum5", offset: 0, length: len(codeBytes), params: 0, locals: 3, returns: 1, constOff: 0, constLen: 3}},
		[]blobConst{
			{kind: 0, value: 1}, // const[0] = 1
			{kind: 0, value: 0}, // const[1] = 0
			{kind: 0, value: 5}, // const[2] = 5
		},
		codeBytes,
	)
	mod, err := RegisterModule(blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	result, err := Call(mod, "sum5")
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	if result.(int64) != 15 {
		t.Errorf("sum5() = %v, want 15", result)
	}
}

func TestFunctionCall(t *testing.T) {
	// Two functions: "double" (id 0) and "main" (id 1).
	// double(x) = x + x
	// main() = double(21) -> should return 42

	var doubleCode bytes.Buffer
	// double(x): load x, copy, add, return
	emitOp(&doubleCode, isa.VM_LDL)
	emitU24(&doubleCode, 0) // push x
	emitOp(&doubleCode, isa.VM_COPY)
	emitOp(&doubleCode, isa.VM_SUMI)
	emitOp(&doubleCode, isa.VM_BACK)
	emitU8(&doubleCode, 1)

	doubleLen := doubleCode.Len()

	var mainCode bytes.Buffer
	// main(): push 21, invoke double(1 arg), return
	emitOp(&mainCode, isa.VM_IMM)
	emitU24(&mainCode, 0) // const[0] = 21
	emitOp(&mainCode, isa.VM_INVK)
	emitU16(&mainCode, 0) // funcID = 0 (double)
	emitU8(&mainCode, 1)  // argc = 1
	emitOp(&mainCode, isa.VM_BACK)
	emitU8(&mainCode, 1)

	mainLen := mainCode.Len()

	// Combine code sections.
	var allCode bytes.Buffer
	allCode.Write(doubleCode.Bytes())
	allCode.Write(mainCode.Bytes())

	blob := buildBlob(
		[]blobFunc{
			{name: "double", offset: 0, length: doubleLen, params: 1, locals: 1, returns: 1, constOff: 0, constLen: 0},
			{name: "main", offset: doubleLen, length: mainLen, params: 0, locals: 0, returns: 1, constOff: 0, constLen: 1},
		},
		[]blobConst{{kind: 0, value: 21}},
		allCode.Bytes(),
	)
	mod, err := RegisterModule(blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	result, err := Call(mod, "main")
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	if result.(int64) != 42 {
		t.Errorf("main() = %v, want 42", result)
	}
}

func TestAllArithOps(t *testing.T) {
	// Test each arithmetic op: sub, mul, neg.
	tests := []struct {
		name string
		op   isa.Op
		a, b int64
		want int64
	}{
		{"sub", isa.VM_DIFI, 50, 8, 42},
		{"mul", isa.VM_PRDI, 6, 7, 42},
		{"div", isa.VM_QUOI, 84, 2, 42},
		{"mod", isa.VM_REMI, 142, 100, 42},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var code bytes.Buffer
			emitOp(&code, isa.VM_IMM)
			emitU24(&code, 0)
			emitOp(&code, isa.VM_IMM)
			emitU24(&code, 1)
			emitOp(&code, tt.op)
			emitOp(&code, isa.VM_BACK)
			emitU8(&code, 1)

			blob := buildBlob(
				[]blobFunc{{name: "f", offset: 0, length: code.Len(), params: 0, locals: 0, returns: 1, constOff: 0, constLen: 2}},
				[]blobConst{{kind: 0, value: tt.a}, {kind: 0, value: tt.b}},
				code.Bytes(),
			)
			mod, err := RegisterModule(blob)
			if err != nil {
				t.Fatalf("RegisterModule: %v", err)
			}
			result, err := Call(mod, "f")
			if err != nil {
				t.Fatalf("Call: %v", err)
			}
			if result.(int64) != tt.want {
				t.Errorf("%s(%d, %d) = %v, want %d", tt.name, tt.a, tt.b, result, tt.want)
			}
		})
	}
}

func TestNeg(t *testing.T) {
	var code bytes.Buffer
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 0)
	emitOp(&code, isa.VM_NEGI)
	emitOp(&code, isa.VM_BACK)
	emitU8(&code, 1)

	blob := buildBlob(
		[]blobFunc{{name: "neg", offset: 0, length: code.Len(), params: 0, locals: 0, returns: 1, constOff: 0, constLen: 1}},
		[]blobConst{{kind: 0, value: 42}},
		code.Bytes(),
	)
	mod, err := RegisterModule(blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	result, err := Call(mod, "neg")
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	if result.(int64) != -42 {
		t.Errorf("neg(42) = %v, want -42", result)
	}
}

func TestComparisons(t *testing.T) {
	tests := []struct {
		name string
		op   isa.Op
		a, b int64
		want bool
	}{
		{"eq_true", isa.VM_TEQ, 5, 5, true},
		{"eq_false", isa.VM_TEQ, 5, 6, false},
		{"ne_true", isa.VM_TNE, 5, 6, true},
		{"ne_false", isa.VM_TNE, 5, 5, false},
		{"lt_true", isa.VM_TLT, 3, 5, true},
		{"lt_false", isa.VM_TLT, 5, 3, false},
		{"le_true", isa.VM_TLE, 5, 5, true},
		{"le_false", isa.VM_TLE, 6, 5, false},
		{"gt_true", isa.VM_TGT, 5, 3, true},
		{"gt_false", isa.VM_TGT, 3, 5, false},
		{"ge_true", isa.VM_TGE, 5, 5, true},
		{"ge_false", isa.VM_TGE, 4, 5, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var code bytes.Buffer
			emitOp(&code, isa.VM_IMM)
			emitU24(&code, 0)
			emitOp(&code, isa.VM_IMM)
			emitU24(&code, 1)
			emitOp(&code, tt.op)
			emitOp(&code, isa.VM_BACK)
			emitU8(&code, 1)

			blob := buildBlob(
				[]blobFunc{{name: "f", offset: 0, length: code.Len(), params: 0, locals: 0, returns: 1, constOff: 0, constLen: 2}},
				[]blobConst{{kind: 0, value: tt.a}, {kind: 0, value: tt.b}},
				code.Bytes(),
			)
			mod, err := RegisterModule(blob)
			if err != nil {
				t.Fatalf("RegisterModule: %v", err)
			}
			result, err := Call(mod, "f")
			if err != nil {
				t.Fatalf("Call: %v", err)
			}
			if result.(bool) != tt.want {
				t.Errorf("%s(%d, %d) = %v, want %v", tt.name, tt.a, tt.b, result, tt.want)
			}
		})
	}
}

func TestBooleanLogic(t *testing.T) {
	tests := []struct {
		name string
		op   isa.Op
		a, b bool
		want bool
	}{
		{"and_tt", isa.VM_LAND, true, true, true},
		{"and_tf", isa.VM_LAND, true, false, false},
		{"or_ff", isa.VM_LOR, false, false, false},
		{"or_ft", isa.VM_LOR, false, true, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var code bytes.Buffer
			emitOp(&code, isa.VM_IMM)
			emitU24(&code, 0)
			emitOp(&code, isa.VM_IMM)
			emitU24(&code, 1)
			emitOp(&code, tt.op)
			emitOp(&code, isa.VM_BACK)
			emitU8(&code, 1)

			av := int64(0)
			if tt.a {
				av = 1
			}
			bv := int64(0)
			if tt.b {
				bv = 1
			}
			blob := buildBlob(
				[]blobFunc{{name: "f", offset: 0, length: code.Len(), params: 0, locals: 0, returns: 1, constOff: 0, constLen: 2}},
				[]blobConst{{kind: 1, value: av}, {kind: 1, value: bv}},
				code.Bytes(),
			)
			mod, err := RegisterModule(blob)
			if err != nil {
				t.Fatalf("RegisterModule: %v", err)
			}
			result, err := Call(mod, "f")
			if err != nil {
				t.Fatalf("Call: %v", err)
			}
			if result.(bool) != tt.want {
				t.Errorf("%s(%v, %v) = %v, want %v", tt.name, tt.a, tt.b, result, tt.want)
			}
		})
	}
}

func TestLNot(t *testing.T) {
	var code bytes.Buffer
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 0) // true
	emitOp(&code, isa.VM_LNOT)
	emitOp(&code, isa.VM_BACK)
	emitU8(&code, 1)

	blob := buildBlob(
		[]blobFunc{{name: "f", offset: 0, length: code.Len(), params: 0, locals: 0, returns: 1, constOff: 0, constLen: 1}},
		[]blobConst{{kind: 1, value: 1}},
		code.Bytes(),
	)
	mod, err := RegisterModule(blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	result, err := Call(mod, "f")
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	if result.(bool) != false {
		t.Errorf("!true = %v, want false", result)
	}
}

func TestVMSTOP(t *testing.T) {
	var code bytes.Buffer
	emitOp(&code, isa.VM_STOP)
	// Unreachable code after STOP.
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 0)

	blob := buildBlob(
		[]blobFunc{{name: "halt", offset: 0, length: code.Len(), params: 0, locals: 0, returns: 0, constOff: 0, constLen: 1}},
		[]blobConst{{kind: 0, value: 99}},
		code.Bytes(),
	)
	mod, err := RegisterModule(blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	result, err := Call(mod, "halt")
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	if result != nil {
		t.Errorf("halt() = %v, want nil", result)
	}
}

func TestTracerFires(t *testing.T) {
	// Verify that the tracer receives OnCall, OnStep and OnReturn events.
	var code bytes.Buffer
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 0)
	emitOp(&code, isa.VM_BACK)
	emitU8(&code, 1)

	blob := buildBlob(
		[]blobFunc{{name: "traced", offset: 0, length: code.Len(), params: 0, locals: 0, returns: 1, constOff: 0, constLen: 1}},
		[]blobConst{{kind: 0, value: 7}},
		code.Bytes(),
	)
	mod, err := RegisterModule(blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}

	var buf bytes.Buffer
	tr := NewLogTracer(&buf)
	old := GetTracer()
	SetTracer(tr)
	defer SetTracer(old)

	_, err = Call(mod, "traced")
	if err != nil {
		t.Fatalf("Call: %v", err)
	}

	output := buf.String()
	if !strings.Contains(output, "CALL traced") {
		t.Errorf("trace missing CALL: %s", output)
	}
	if !strings.Contains(output, "RETURN traced") {
		t.Errorf("trace missing RETURN: %s", output)
	}
	if !strings.Contains(output, "VM_IMM") {
		t.Errorf("trace missing VM_IMM step: %s", output)
	}
	if !strings.Contains(output, "VM_BACK") {
		t.Errorf("trace missing VM_BACK step: %s", output)
	}
}

func TestGlobalRegistry(t *testing.T) {
	ClearRegistry()
	defer ClearRegistry()

	var code bytes.Buffer
	emitOp(&code, isa.VM_STOP)

	blob := buildBlob(
		[]blobFunc{{name: "nop", offset: 0, length: code.Len(), params: 0, locals: 0, returns: 0}},
		nil,
		code.Bytes(),
	)

	_, err := RegisterModuleGlobal("test_mod", blob)
	if err != nil {
		t.Fatalf("RegisterModuleGlobal: %v", err)
	}
	mod := LookupModule("test_mod")
	if mod == nil {
		t.Fatal("LookupModule returned nil")
	}
	if mod.Name != "test_mod" {
		t.Errorf("Name = %q, want test_mod", mod.Name)
	}
	if LookupModule("nonexistent") != nil {
		t.Error("LookupModule should return nil for unknown name")
	}
}

func TestCopyAndDrop(t *testing.T) {
	// push 21, copy, add -> 42, return
	var code bytes.Buffer
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 0) // 21
	emitOp(&code, isa.VM_COPY)
	emitOp(&code, isa.VM_SUMI)
	emitOp(&code, isa.VM_BACK)
	emitU8(&code, 1)

	blob := buildBlob(
		[]blobFunc{{name: "f", offset: 0, length: code.Len(), params: 0, locals: 0, returns: 1, constOff: 0, constLen: 1}},
		[]blobConst{{kind: 0, value: 21}},
		code.Bytes(),
	)
	mod, err := RegisterModule(blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	result, err := Call(mod, "f")
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	if result.(int64) != 42 {
		t.Errorf("f() = %v, want 42", result)
	}
}

func TestIDLE(t *testing.T) {
	// NOP should not affect execution.
	var code bytes.Buffer
	emitOp(&code, isa.VM_IMM)
	emitU24(&code, 0)
	emitOp(&code, isa.VM_IDLE)
	emitOp(&code, isa.VM_IDLE)
	emitOp(&code, isa.VM_BACK)
	emitU8(&code, 1)

	blob := buildBlob(
		[]blobFunc{{name: "f", offset: 0, length: code.Len(), params: 0, locals: 0, returns: 1, constOff: 0, constLen: 1}},
		[]blobConst{{kind: 0, value: 99}},
		code.Bytes(),
	)
	mod, err := RegisterModule(blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	result, err := Call(mod, "f")
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	if result.(int64) != 99 {
		t.Errorf("f() = %v, want 99", result)
	}
}
