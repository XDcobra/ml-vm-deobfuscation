package obfuscate

import (
	"encoding/json"
	"math"
	"math/rand"
	"testing"

	"minivm/ir"
	"minivm/isa"
)

// ---------- helpers ----------

// makeSimpleFunction creates a simple function IR for testing:
//
//	func add(a, b int) int { return a + b }
//
// IR: LDL 0; LDL 1; SUMI; BACK 1
func makeSimpleFunction() *ir.FunctionIR {
	return &ir.FunctionIR{
		Name:      "add",
		NumLocals: 2,
		NumParams: 2,
		Constants: []ir.Value{},
		Instrs: []ir.Instr{
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 1},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 2},
			{Op: isa.VM_SUMI, UID: 3},
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 4},
		},
	}
}

// makeLoopFunction creates an IR with a loop for testing flattening:
//
//	func sumTo(n int) int {
//	    s := 0; i := 0
//	    for i < n { s = s + i; i = i + 1 }
//	    return s
//	}
//
// IR uses label-based jumps matching the lowering output. Label IDs:
//   1 = loop_top, 2 = loop_end, 3 = continue
//
//	    IMM 0; STL 1 (s=0)   ; block 0
//	    IMM 0; STL 2 (i=0)
//	    IDLE [1]              ; block 1 (loop condition, label 1 = loop_top)
//	    LDL 2; LDL 0; TLT; BRF 2 (-> loop_end)
//	    LDL 1; LDL 2; SUMI; STL 1  ; block 2 (loop body, fall-through)
//	    LDL 2; IMM 1; SUMI; STL 2
//	    IDLE [3]              ; label 3 = continue
//	    GOTO 1                ; -> loop_top
//	    IDLE [2]              ; block 3 (return, label 2 = loop_end)
//	    LDL 1; BACK 1
func makeLoopFunction() *ir.FunctionIR {
	fn := &ir.FunctionIR{
		Name:      "sumTo",
		NumLocals: 3, // n, s, i
		NumParams: 1,
		Constants: []ir.Value{
			ir.IntVal(0), // const 0
			ir.IntVal(1), // const 1
		},
		Instrs: []ir.Instr{
			// Block 0: initialization
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 1},  // push 0
			{Op: isa.VM_STL, Operands: []int{1}, UID: 2},  // s = 0
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 3},  // push 0
			{Op: isa.VM_STL, Operands: []int{2}, UID: 4},  // i = 0
			// Block 1: loop condition (label 1 = loop_top)
			{Op: isa.VM_IDLE, Operands: []int{1}, UID: 5},  // label: loop_top
			{Op: isa.VM_LDL, Operands: []int{2}, UID: 6},   // push i
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 7},   // push n
			{Op: isa.VM_TLT, UID: 8},                       // i < n
			{Op: isa.VM_BRF, Operands: []int{2}, UID: 9},   // if false, goto label 2 (loop_end)
			// Block 2: loop body (fall-through from BRF)
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 10},  // push s
			{Op: isa.VM_LDL, Operands: []int{2}, UID: 11},  // push i
			{Op: isa.VM_SUMI, UID: 12},                     // s + i
			{Op: isa.VM_STL, Operands: []int{1}, UID: 13},  // s = s + i
			{Op: isa.VM_LDL, Operands: []int{2}, UID: 14},  // push i
			{Op: isa.VM_IMM, Operands: []int{1}, UID: 15},  // push 1
			{Op: isa.VM_SUMI, UID: 16},                     // i + 1
			{Op: isa.VM_STL, Operands: []int{2}, UID: 17},  // i = i + 1
			// Continue label + back-edge
			{Op: isa.VM_IDLE, Operands: []int{3}, UID: 18}, // label: continue
			{Op: isa.VM_GOTO, Operands: []int{1}, UID: 19}, // goto label 1 (loop_top)
			// Block 3: return (label 2 = loop_end)
			{Op: isa.VM_IDLE, Operands: []int{2}, UID: 20}, // label: loop_end
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 21},  // push s
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 22},  // return s
		},
	}
	return fn
}

// makeImmFunction creates a function with several IMM instructions for encoding tests.
func makeImmFunction() *ir.FunctionIR {
	return &ir.FunctionIR{
		Name:      "consts",
		NumLocals: 1,
		NumParams: 1,
		Constants: []ir.Value{
			ir.IntVal(42),
			ir.IntVal(100),
			ir.IntVal(-7),
			ir.BoolVal(true),
		},
		Instrs: []ir.Instr{
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 1}, // push 42
			{Op: isa.VM_IMM, Operands: []int{1}, UID: 2}, // push 100
			{Op: isa.VM_SUMI, UID: 3},
			{Op: isa.VM_IMM, Operands: []int{2}, UID: 4}, // push -7
			{Op: isa.VM_SUMI, UID: 5},
			{Op: isa.VM_IMM, Operands: []int{3}, UID: 6}, // push true (bool, should not be encoded)
			{Op: isa.VM_DROP, UID: 7},
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 8},
		},
	}
}

// countDummy counts the number of instructions with a "junk:" comment prefix.
func countDummy(fn *ir.FunctionIR) int {
	count := 0
	for _, instr := range fn.Instrs {
		if len(instr.Comment) >= 5 && instr.Comment[:5] == "junk:" {
			count++
		}
	}
	return count
}

// ---------- Junk pass tests ----------

func TestJunkPass_InsertsInstructions(t *testing.T) {
	// Use a function that has VM_IMM and VM_DROP in the original ops,
	// so junk can insert without leaking new ops.
	fn := makeImmFunction()
	origLen := len(fn.Instrs)

	pass := &JunkPass{Density: 1.0} // always insert
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("consts", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("JunkPass.Apply failed: %v", err)
	}

	if len(fn.Instrs) <= origLen {
		t.Errorf("expected more instructions after junk pass, got %d (was %d)", len(fn.Instrs), origLen)
	}

	// Check that dummy groups were recorded.
	fl := labels.GetFunctionLabels("consts", 0)
	if len(fl.DummyGroups) == 0 {
		t.Error("expected dummy groups in labels")
	}
}

func TestJunkPass_ScratchLocals(t *testing.T) {
	fn := makeSimpleFunction()
	origLocals := fn.NumLocals

	pass := &JunkPass{Density: 0.5}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("add", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("JunkPass.Apply failed: %v", err)
	}

	if fn.NumLocals != origLocals+2 {
		t.Errorf("expected NumLocals=%d, got %d", origLocals+2, fn.NumLocals)
	}

	fl := labels.GetFunctionLabels("add", 0)
	if len(fl.ScratchLocals) != 2 {
		t.Errorf("expected 2 scratch locals, got %d", len(fl.ScratchLocals))
	}
}

func TestJunkPass_OnlyUsesOriginalOps(t *testing.T) {
	fn := makeSimpleFunction()

	// Collect original ops.
	origOps := make(map[isa.Op]bool)
	for _, instr := range fn.Instrs {
		origOps[instr.Op] = true
	}

	pass := &JunkPass{Density: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("add", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("JunkPass.Apply failed: %v", err)
	}

	// All junk instructions should use ops from the original set.
	for _, instr := range fn.Instrs {
		if len(instr.Comment) >= 5 && instr.Comment[:5] == "junk:" {
			if !origOps[instr.Op] {
				t.Errorf("junk instruction uses op %v not in original op set", isa.Lookup(instr.Op).Mnemonic)
			}
		}
	}
}

func TestJunkPass_DeadStoreUsesOnlyScratchLocals(t *testing.T) {
	fn := makeSimpleFunction()
	origLocals := fn.NumLocals

	pass := &JunkPass{Density: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("add", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("JunkPass.Apply failed: %v", err)
	}

	for _, instr := range fn.Instrs {
		if instr.Op == isa.VM_STL && len(instr.Comment) >= 5 && instr.Comment[:5] == "junk:" {
			slot := instr.Operands[0]
			if slot < origLocals {
				t.Errorf("junk STL writes to live local slot %d (orig locals: %d)", slot, origLocals)
			}
		}
	}
}

func TestJunkPass_DummyGroupUIDs(t *testing.T) {
	fn := makeSimpleFunction()

	pass := &JunkPass{Density: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("add", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("JunkPass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("add", 0)

	// Count total dummy instructions from groups.
	totalGroupUIDs := 0
	for _, g := range fl.DummyGroups {
		totalGroupUIDs += len(g.UIDs)
	}

	// Count dummy instructions in the IR.
	dummyCount := countDummy(fn)

	if totalGroupUIDs != dummyCount {
		t.Errorf("dummy group UID count (%d) != dummy instruction count (%d)", totalGroupUIDs, dummyCount)
	}
}

func TestJunkPass_Deterministic(t *testing.T) {
	fn1 := makeSimpleFunction()
	fn2 := makeSimpleFunction()

	pass := &JunkPass{Density: 0.5}

	rng1 := rand.New(rand.NewSource(42))
	labels1 := NewLabels(42, "test")
	labels1.GetFunctionLabels("add", 0)
	pass.Apply([]*ir.FunctionIR{fn1}, rng1, labels1)

	rng2 := rand.New(rand.NewSource(42))
	labels2 := NewLabels(42, "test")
	labels2.GetFunctionLabels("add", 0)
	pass.Apply([]*ir.FunctionIR{fn2}, rng2, labels2)

	if len(fn1.Instrs) != len(fn2.Instrs) {
		t.Errorf("determinism: different instruction counts: %d vs %d", len(fn1.Instrs), len(fn2.Instrs))
	}
}

// ---------- Opaque pass tests ----------

func TestOpaquePass_InsertsPredicates(t *testing.T) {
	fn := makeSimpleFunction()
	origLen := len(fn.Instrs)

	pass := &OpaquePass{Probability: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("add", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("OpaquePass.Apply failed: %v", err)
	}

	if len(fn.Instrs) <= origLen {
		t.Errorf("expected more instructions after opaque pass, got %d (was %d)", len(fn.Instrs), origLen)
	}

	fl := labels.GetFunctionLabels("add", 0)
	if len(fl.OpaquePreds) == 0 {
		t.Error("expected opaque predicates in labels")
	}
}

func TestOpaquePass_PredicateFamilies_AlwaysTrue(t *testing.T) {
	// Verify each predicate family is a tautology under int64 wraparound.
	testValues := []int64{0, 1, -1, math.MinInt64, math.MaxInt64, 42, -42, 1000000, -1000000}
	rng := rand.New(rand.NewSource(1337))
	for i := 0; i < 100; i++ {
		testValues = append(testValues, rng.Int63())
		testValues = append(testValues, -rng.Int63())
	}

	for _, x := range testValues {
		// sq_minus_x_even: (x*x - x) % 2 == 0
		v1 := (x*x - x) % 2
		if v1 != 0 {
			t.Errorf("sq_minus_x_even failed for x=%d: got %d", x, v1)
		}

		// sq_mod4_ne2: (x*x) % 4 != 2
		v2 := (x * x) % 4
		if v2 == 2 {
			t.Errorf("sq_mod4_ne2 failed for x=%d: got %d", x, v2)
		}

		// sq_plus_x_plus1_odd: (x*x + x + 1) % 2 != 0
		v3 := (x*x + x + 1) % 2
		if v3 == 0 {
			t.Errorf("sq_plus_x_plus1_odd failed for x=%d: got %d", x, v3)
		}
	}
}

func TestOpaquePass_SkipsFunctionsWithNoParams(t *testing.T) {
	fn := &ir.FunctionIR{
		Name:      "noParams",
		NumLocals: 0,
		NumParams: 0,
		Constants: []ir.Value{ir.IntVal(42)},
		Instrs: []ir.Instr{
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 1},
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 2},
		},
	}
	origLen := len(fn.Instrs)

	pass := &OpaquePass{Probability: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("noParams", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("OpaquePass.Apply failed: %v", err)
	}

	if len(fn.Instrs) != origLen {
		t.Errorf("expected no change for function with no params, got %d instrs (was %d)", len(fn.Instrs), origLen)
	}
}

// ---------- Flatten pass tests ----------

func TestFlattenPass_BasicBlocks(t *testing.T) {
	fn := makeLoopFunction()

	blocks := splitBasicBlocks(fn)

	// Should have at least 3 blocks: init, loop condition, loop body, return.
	if len(blocks) < 3 {
		t.Errorf("expected at least 3 basic blocks, got %d", len(blocks))
	}

	// Verify all instructions are accounted for.
	totalInstrs := 0
	for _, bb := range blocks {
		totalInstrs += len(bb.instrs)
	}
	if totalInstrs != len(fn.Instrs) {
		t.Errorf("block instructions sum (%d) != total instructions (%d)", totalInstrs, len(fn.Instrs))
	}
}

func TestFlattenPass_FlattensLoop(t *testing.T) {
	fn := makeLoopFunction()
	origLen := len(fn.Instrs)

	pass := &FlattenPass{MinBlocks: 3}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("sumTo", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("FlattenPass.Apply failed: %v", err)
	}

	if len(fn.Instrs) <= origLen {
		t.Errorf("expected more instructions after flattening, got %d (was %d)", len(fn.Instrs), origLen)
	}

	fl := labels.GetFunctionLabels("sumTo", 0)
	if !fl.Flattened {
		t.Error("expected Flattened=true")
	}
	if fl.StateLocal == nil {
		t.Error("expected StateLocal to be set")
	}
	if len(fl.CFGTrue) == 0 {
		t.Error("expected cfg_true to be recorded")
	}
	if len(fl.CFGObserved) == 0 {
		t.Error("expected cfg_observed to be recorded")
	}

	// Check that the observed CFG has a dispatcher block.
	foundDispatcher := false
	for _, cb := range fl.CFGObserved {
		if cb.Role == "dispatcher" {
			foundDispatcher = true
			break
		}
	}
	if !foundDispatcher {
		t.Error("expected a dispatcher block in cfg_observed")
	}
}

func TestFlattenPass_SkipsSmallFunctions(t *testing.T) {
	fn := makeSimpleFunction() // no branches, just 1 block

	pass := &FlattenPass{MinBlocks: 3}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("add", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("FlattenPass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("add", 0)
	if fl.Flattened {
		t.Error("expected Flattened=false for small function")
	}
}

func TestFlattenPass_StateIDsUnique(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	ids := assignStateIDs(rng, 20)

	seen := make(map[int]bool)
	for _, id := range ids {
		if id <= 0 || id >= (1<<20) {
			t.Errorf("state ID %d out of range [1, 2^20)", id)
		}
		if seen[id] {
			t.Errorf("duplicate state ID %d", id)
		}
		seen[id] = true
	}
}

// ---------- Encode pass tests ----------

func TestEncodePass_EncodesIntConstants(t *testing.T) {
	fn := makeImmFunction()
	origLen := len(fn.Instrs)

	pass := &EncodePass{Probability: 1.0, SplitWeight: 0.5}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("EncodePass.Apply failed: %v", err)
	}

	if len(fn.Instrs) <= origLen {
		t.Errorf("expected more instructions after encoding, got %d (was %d)", len(fn.Instrs), origLen)
	}
}

func TestEncodePass_SplitAdd_Correctness(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")

	testValues := []int64{0, 1, -1, 42, -42, math.MaxInt64, math.MinInt64, 1000000}
	for _, val := range testValues {
		fn := &ir.FunctionIR{
			Constants: []ir.Value{},
		}
		instrs, _ := encodeSplitAdd(rng, labels, fn, val)
		if len(instrs) != 3 {
			t.Errorf("split_add should produce 3 instructions, got %d", len(instrs))
			continue
		}
		// Verify: const[instrs[0].Operands[0]] + const[instrs[1].Operands[0]] == val
		a := fn.Constants[instrs[0].Operands[0]].I64
		b := fn.Constants[instrs[1].Operands[0]].I64
		if a+b != val {
			t.Errorf("split_add: %d + %d = %d, want %d", a, b, a+b, val)
		}
	}
}

func TestEncodePass_Affine_Correctness(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")

	testValues := []int64{0, 1, -1, 42, -42, 1000, -1000}
	for _, val := range testValues {
		fn := &ir.FunctionIR{
			Constants: []ir.Value{},
		}
		instrs, _ := encodeAffine(rng, labels, fn, val)
		if len(instrs) != 5 {
			t.Errorf("affine should produce 5 instructions, got %d", len(instrs))
			continue
		}
		// Verify: const[a] * const[b] + const[c] == val
		a := fn.Constants[instrs[0].Operands[0]].I64
		b := fn.Constants[instrs[1].Operands[0]].I64
		c := fn.Constants[instrs[3].Operands[0]].I64
		if a*b+c != val {
			t.Errorf("affine: %d * %d + %d = %d, want %d", a, b, c, a*b+c, val)
		}
	}
}

func TestEncodePass_LeavesBoolConstants(t *testing.T) {
	fn := makeImmFunction()

	pass := &EncodePass{Probability: 1.0, SplitWeight: 0.5}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("EncodePass.Apply failed: %v", err)
	}

	// The boolean constant (index 3, true) should have been left alone.
	// Check that a plain VM_IMM with operand 3 still exists (not replaced).
	foundBoolIMM := false
	for _, instr := range fn.Instrs {
		if instr.Op == isa.VM_IMM && len(instr.Operands) > 0 && instr.Operands[0] == 3 {
			if len(instr.Comment) < 7 || instr.Comment[:7] != "encode:" {
				foundBoolIMM = true
			}
		}
	}
	if !foundBoolIMM {
		t.Error("expected boolean IMM to be left unencoded")
	}
}

// ---------- Permute pass tests ----------

func TestPermutePass_AssignsBytesCorrectly(t *testing.T) {
	fn := makeSimpleFunction()

	pass := NewPermutePass()
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("PermutePass.Apply failed: %v", err)
	}

	// Check that the opcode permutation was recorded.
	if len(labels.OpcodePermutation) == 0 {
		t.Error("expected opcode permutation to be recorded")
	}

	// Build decode table and verify it decodes all mapped bytes.
	decTable := BuildDecodeTable(labels.OpcodePermutation)
	for byteStr, mnemonic := range labels.OpcodePermutation {
		var b int
		n, _ := json.Number(byteStr).Int64()
		b = int(n)
		semOp := decTable[b]
		if semOp == 0xFF {
			t.Errorf("byte %d mapped to %s but decode table says 0xFF", b, mnemonic)
		}
		info := isa.Lookup(isa.Op(semOp))
		if info.Mnemonic != mnemonic {
			t.Errorf("byte %d: decode says %s, permutation says %s", b, info.Mnemonic, mnemonic)
		}
	}
}

func TestPermutePass_ByteRangeRespected(t *testing.T) {
	fn := makeSimpleFunction()

	pass := &PermutePass{
		ByteRangeLo:      0x20,
		ByteRangeHi:      0xEF,
		NumDuplicatedOps: 2,
		AliasesMin:       2,
		AliasesMax:       2,
	}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("PermutePass.Apply failed: %v", err)
	}

	for byteStr := range labels.OpcodePermutation {
		var b int64
		b, _ = json.Number(byteStr).Int64()
		if b < 0x20 || b > 0xEF {
			t.Errorf("byte %d is outside range [0x20, 0xEF]", b)
		}
	}
}

func TestPermutePass_DuplicatesHotOps(t *testing.T) {
	fn := makeSimpleFunction()

	pass := &PermutePass{
		ByteRangeLo:      0x10,
		ByteRangeHi:      0xFF,
		NumDuplicatedOps: 2,
		AliasesMin:       2,
		AliasesMax:       3,
	}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("PermutePass.Apply failed: %v", err)
	}

	// Count how many physical bytes each mnemonic has.
	mnemonicBytes := make(map[string]int)
	for _, mnemonic := range labels.OpcodePermutation {
		mnemonicBytes[mnemonic]++
	}

	// At least 2 ops should have more than 1 byte.
	duplicated := 0
	for _, count := range mnemonicBytes {
		if count > 1 {
			duplicated++
		}
	}
	if duplicated < 2 {
		t.Errorf("expected at least 2 duplicated ops, got %d", duplicated)
	}
}

// ---------- Pipeline tests ----------

func TestRunPipeline_Empty(t *testing.T) {
	fn := makeSimpleFunction()
	origLen := len(fn.Instrs)

	labels, err := RunPipeline([]*ir.FunctionIR{fn}, nil, 42)
	if err != nil {
		t.Fatalf("RunPipeline failed: %v", err)
	}

	if labels.Tier != "T1" {
		t.Errorf("expected tier T1, got %s", labels.Tier)
	}
	if len(fn.Instrs) != origLen {
		t.Errorf("empty pipeline should not change instructions")
	}
}

func TestRunPipeline_SinglePass(t *testing.T) {
	fn := makeSimpleFunction()

	passes := []Pass{NewJunkPass()}
	labels, err := RunPipeline([]*ir.FunctionIR{fn}, passes, 42)
	if err != nil {
		t.Fatalf("RunPipeline failed: %v", err)
	}

	if labels.Tier != "T2" {
		t.Errorf("expected tier T2, got %s", labels.Tier)
	}
	if labels.Config != "J" {
		t.Errorf("expected config J, got %s", labels.Config)
	}
	if len(labels.Passes) != 1 || labels.Passes[0] != "junk" {
		t.Errorf("expected passes [junk], got %v", labels.Passes)
	}
}

func TestRunPipeline_MultiplePasses(t *testing.T) {
	fn := makeSimpleFunction()

	passes := []Pass{
		NewJunkPass(),
		&OpaquePass{Probability: 0.5},
		NewEncodePass(),
		NewPermutePass(),
	}
	labels, err := RunPipeline([]*ir.FunctionIR{fn}, passes, 1337)
	if err != nil {
		t.Fatalf("RunPipeline failed: %v", err)
	}

	if labels.Tier != "T2" {
		t.Errorf("expected tier T2, got %s", labels.Tier)
	}
	if labels.Config != "J+O+E+P" {
		t.Errorf("expected config J+O+E+P, got %s", labels.Config)
	}
}

func TestRunPipeline_IndependentRNG(t *testing.T) {
	// Verify that enabling an additional pass does not change the output
	// of the first pass (stream independence).
	fn1 := makeSimpleFunction()
	fn2 := makeSimpleFunction()

	junk := &JunkPass{Density: 0.5}

	// Run with junk only.
	labels1, err := RunPipeline([]*ir.FunctionIR{fn1}, []Pass{junk}, 42)
	if err != nil {
		t.Fatalf("pipeline 1 failed: %v", err)
	}

	// Run with junk + encode.
	junk2 := &JunkPass{Density: 0.5}
	labels2, err := RunPipeline([]*ir.FunctionIR{fn2}, []Pass{junk2, NewEncodePass()}, 42)
	if err != nil {
		t.Fatalf("pipeline 2 failed: %v", err)
	}

	// The junk pass should produce the same dummy groups in both runs.
	fl1 := labels1.GetFunctionLabels("add", 0)
	fl2 := labels2.GetFunctionLabels("add", 0)
	if len(fl1.DummyGroups) != len(fl2.DummyGroups) {
		t.Errorf("stream independence: junk groups differ: %d vs %d", len(fl1.DummyGroups), len(fl2.DummyGroups))
	}
	for i := range fl1.DummyGroups {
		if i >= len(fl2.DummyGroups) {
			break
		}
		if fl1.DummyGroups[i].Kind != fl2.DummyGroups[i].Kind {
			t.Errorf("stream independence: group %d kind differs: %s vs %s",
				i, fl1.DummyGroups[i].Kind, fl2.DummyGroups[i].Kind)
		}
	}
}

func TestRunPipeline_Deterministic(t *testing.T) {
	fn1 := makeSimpleFunction()
	fn2 := makeSimpleFunction()

	passes1 := []Pass{NewJunkPass(), NewEncodePass(), NewPermutePass()}
	passes2 := []Pass{NewJunkPass(), NewEncodePass(), NewPermutePass()}

	labels1, err := RunPipeline([]*ir.FunctionIR{fn1}, passes1, 42)
	if err != nil {
		t.Fatalf("pipeline 1 failed: %v", err)
	}

	labels2, err := RunPipeline([]*ir.FunctionIR{fn2}, passes2, 42)
	if err != nil {
		t.Fatalf("pipeline 2 failed: %v", err)
	}

	// Instructions should be identical.
	if len(fn1.Instrs) != len(fn2.Instrs) {
		t.Errorf("determinism: different instruction counts: %d vs %d", len(fn1.Instrs), len(fn2.Instrs))
	}

	// Labels should be identical.
	j1, _ := json.Marshal(labels1.OpcodePermutation)
	j2, _ := json.Marshal(labels2.OpcodePermutation)
	if string(j1) != string(j2) {
		t.Error("determinism: opcode permutation differs")
	}
}

// ---------- Labels tests ----------

func TestLabels_AllocUID(t *testing.T) {
	labels := NewLabels(42, "test")

	uid1 := labels.AllocUID()
	uid2 := labels.AllocUID()

	if uid1 != 1_000_000 {
		t.Errorf("expected first UID 1000000, got %d", uid1)
	}
	if uid2 != 1_000_001 {
		t.Errorf("expected second UID 1000001, got %d", uid2)
	}
}

func TestLabels_AllocUIDs(t *testing.T) {
	labels := NewLabels(42, "test")

	uids := labels.AllocUIDs(5)
	if len(uids) != 5 {
		t.Errorf("expected 5 UIDs, got %d", len(uids))
	}
	for i := 0; i < 5; i++ {
		if uids[i] != 1_000_000+i {
			t.Errorf("UID[%d]: expected %d, got %d", i, 1_000_000+i, uids[i])
		}
	}

	// Next alloc should be after.
	next := labels.AllocUID()
	if next != 1_000_005 {
		t.Errorf("expected next UID 1000005, got %d", next)
	}
}

func TestLabels_JSONSerialization(t *testing.T) {
	labels := NewLabels(1337, "testisa")
	labels.Tier = "T2"
	labels.Config = "J+E"
	labels.Passes = []string{"junk", "encode"}

	fl := labels.GetFunctionLabels("test_fn", 0)
	fl.Params = 2
	fl.Locals = 4
	fl.Returns = 1
	fl.ScratchLocals = []int{2, 3}

	data, err := json.MarshalIndent(labels, "", "  ")
	if err != nil {
		t.Fatalf("JSON marshal failed: %v", err)
	}

	// Verify it parses back.
	var parsed Labels
	if err := json.Unmarshal(data, &parsed); err != nil {
		t.Fatalf("JSON unmarshal failed: %v", err)
	}

	if parsed.Schema != "minivm-labels/1" {
		t.Errorf("expected schema minivm-labels/1, got %s", parsed.Schema)
	}
	if parsed.BuildSeed != 1337 {
		t.Errorf("expected build_seed 1337, got %d", parsed.BuildSeed)
	}
	if len(parsed.Functions) != 1 {
		t.Errorf("expected 1 function, got %d", len(parsed.Functions))
	}
}

// ---------- derivePassSeed test ----------

func TestDerivePassSeed_Independent(t *testing.T) {
	s1 := derivePassSeed(42, "junk")
	s2 := derivePassSeed(42, "encode")
	s3 := derivePassSeed(42, "junk")

	if s1 == s2 {
		t.Error("expected different seeds for different pass names")
	}
	if s1 != s3 {
		t.Error("expected same seed for same pass name and build seed")
	}

	// Different build seed.
	s4 := derivePassSeed(43, "junk")
	if s1 == s4 {
		t.Error("expected different seeds for different build seeds")
	}
}

// ---------- Basic block splitting test ----------

func TestSplitBasicBlocks_SimpleFunction(t *testing.T) {
	fn := makeSimpleFunction()
	blocks := splitBasicBlocks(fn)

	// Simple function with no branches should be 1 block.
	if len(blocks) != 1 {
		t.Errorf("expected 1 basic block for simple function, got %d", len(blocks))
	}
	if len(blocks) > 0 && len(blocks[0].instrs) != len(fn.Instrs) {
		t.Errorf("single block should contain all instructions")
	}
}

func TestSplitBasicBlocks_LoopFunction(t *testing.T) {
	fn := makeLoopFunction()
	blocks := splitBasicBlocks(fn)

	// Should have 4 blocks: init, loop-cond, loop-body, return.
	if len(blocks) < 3 {
		t.Errorf("expected at least 3 basic blocks for loop function, got %d", len(blocks))
	}

	// Verify successor relationships make sense.
	for _, bb := range blocks {
		for _, s := range bb.succs {
			if s < 0 || s >= len(blocks) {
				t.Errorf("block %d has out-of-range successor %d", bb.id, s)
			}
		}
	}
}
