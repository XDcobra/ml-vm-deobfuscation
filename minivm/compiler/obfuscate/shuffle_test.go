package obfuscate

import (
	"math/rand"
	"testing"

	"minivm/ir"
	"minivm/isa"
)

// makeShuffleFunction creates a function with parameters and non-parameter locals
// for testing the shuffle pass:
//
//	func f(a, b int) int {
//	    x := a + b
//	    y := x * 2
//	    return y
//	}
//
// NumParams=2 (slots 0,1), NumLocals=4 (slots 0,1 = params; 2,3 = locals x,y).
func makeShuffleFunction() *ir.FunctionIR {
	return &ir.FunctionIR{
		Name:      "shuffleTest",
		NumLocals: 4,
		NumParams: 2,
		Constants: []ir.Value{
			ir.IntVal(2), // const 0 = 2
		},
		Instrs: []ir.Instr{
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 1},  // load a
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 2},  // load b
			{Op: isa.VM_SUMI, UID: 3},                     // a + b
			{Op: isa.VM_STL, Operands: []int{2}, UID: 4},  // x = a + b
			{Op: isa.VM_LDL, Operands: []int{2}, UID: 5},  // load x
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 6},  // push 2
			{Op: isa.VM_PRDI, UID: 7},                     // x * 2
			{Op: isa.VM_STL, Operands: []int{3}, UID: 8},  // y = x * 2
			{Op: isa.VM_LDL, Operands: []int{3}, UID: 9},  // load y
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 10}, // return y
		},
	}
}

func TestShufflePass_ParameterSlotsUnchanged(t *testing.T) {
	fn := makeShuffleFunction()

	pass := NewShufflePass()
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("shuffleTest", 0)

	if err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("ShufflePass.Apply failed: %v", err)
	}

	// Instructions that originally referenced parameter slots (0, 1) must still
	// reference those same slots.
	// UID 1 was LDL 0, UID 2 was LDL 1.
	for _, instr := range fn.Instrs {
		if instr.UID == 1 {
			if instr.Operands[0] != 0 {
				t.Errorf("UID 1 (LDL param a): expected slot 0, got %d", instr.Operands[0])
			}
		}
		if instr.UID == 2 {
			if instr.Operands[0] != 1 {
				t.Errorf("UID 2 (LDL param b): expected slot 1, got %d", instr.Operands[0])
			}
		}
	}
}

func TestShufflePass_NonParameterSlotsRemapped(t *testing.T) {
	fn := makeShuffleFunction()

	pass := NewShufflePass()
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("shuffleTest", 0)

	if err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("ShufflePass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("shuffleTest", 0)

	// At least verify that the slot permutation was recorded and is correct length.
	if len(fl.SlotPermutation) != 4 {
		t.Fatalf("expected SlotPermutation length 4, got %d", len(fl.SlotPermutation))
	}

	// Parameter slots must be identity.
	if fl.SlotPermutation[0] != 0 {
		t.Errorf("SlotPermutation[0] = %d, want 0", fl.SlotPermutation[0])
	}
	if fl.SlotPermutation[1] != 1 {
		t.Errorf("SlotPermutation[1] = %d, want 1", fl.SlotPermutation[1])
	}

	// Non-param slots must be in range [nParams, nLocals) = [2, 4).
	for i := 2; i < 4; i++ {
		mapped := fl.SlotPermutation[i]
		if mapped < 2 || mapped > 3 {
			t.Errorf("SlotPermutation[%d] = %d, out of range [2, 3]", i, mapped)
		}
	}

	// Check that all LDL/STL operands for non-param slots were actually remapped
	// according to the permutation.
	origSlots := map[int]int{ // UID -> original slot
		4: 2, 5: 2, 8: 3, 9: 3,
	}
	for _, instr := range fn.Instrs {
		if origSlot, ok := origSlots[instr.UID]; ok {
			expected := fl.SlotPermutation[origSlot]
			if instr.Operands[0] != expected {
				t.Errorf("UID %d: expected remapped slot %d, got %d", instr.UID, expected, instr.Operands[0])
			}
		}
	}
}

func TestShufflePass_PermutationIsBijection(t *testing.T) {
	fn := makeShuffleFunction()

	pass := NewShufflePass()
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("shuffleTest", 0)

	if err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("ShufflePass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("shuffleTest", 0)
	perm := fl.SlotPermutation

	// Check that the non-parameter portion is a bijection.
	nParams := 2
	seen := make(map[int]bool)
	for i := nParams; i < len(perm); i++ {
		v := perm[i]
		if v < nParams || v >= len(perm) {
			t.Errorf("SlotPermutation[%d] = %d out of range [%d, %d)", i, v, nParams, len(perm))
		}
		if seen[v] {
			t.Errorf("SlotPermutation: duplicate target %d", v)
		}
		seen[v] = true
	}

	// All targets in [nParams, len(perm)) must be hit.
	for i := nParams; i < len(perm); i++ {
		if !seen[i] {
			t.Errorf("SlotPermutation: target %d not hit (not a bijection)", i)
		}
	}
}

func TestShufflePass_PaddingSlotsAdded(t *testing.T) {
	// Use a seed that produces padding > 0. Run several seeds and check at least
	// one has padding.
	foundPadding := false
	for seed := int64(0); seed < 20; seed++ {
		fn := makeShuffleFunction()
		pass := &ShufflePass{PaddingMax: 2}
		rng := rand.New(rand.NewSource(seed))
		labels := NewLabels(seed, "test")
		labels.GetFunctionLabels("shuffleTest", 0)

		if err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
			t.Fatalf("seed %d: ShufflePass.Apply failed: %v", seed, err)
		}

		fl := labels.GetFunctionLabels("shuffleTest", 0)
		if len(fl.PaddingSlots) > 0 {
			foundPadding = true
			// Padding slots must be >= original NumLocals (4).
			for _, ps := range fl.PaddingSlots {
				if ps < 4 {
					t.Errorf("seed %d: padding slot %d < original NumLocals 4", seed, ps)
				}
				if ps >= fn.NumLocals {
					t.Errorf("seed %d: padding slot %d >= NumLocals %d", seed, ps, fn.NumLocals)
				}
			}
			// NumLocals should have increased.
			if fn.NumLocals <= 4 {
				t.Errorf("seed %d: NumLocals not increased (%d)", seed, fn.NumLocals)
			}
		}
	}

	if !foundPadding {
		t.Error("no seed in [0, 20) produced padding; expected at least one")
	}
}

func TestShufflePass_PaddingMaxZero(t *testing.T) {
	fn := makeShuffleFunction()
	origLocals := fn.NumLocals

	pass := &ShufflePass{PaddingMax: 0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("shuffleTest", 0)

	if err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("ShufflePass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("shuffleTest", 0)
	if len(fl.PaddingSlots) != 0 {
		t.Errorf("expected no padding slots with PaddingMax=0, got %d", len(fl.PaddingSlots))
	}
	if fn.NumLocals != origLocals {
		t.Errorf("expected NumLocals unchanged at %d, got %d", origLocals, fn.NumLocals)
	}
}

func TestShufflePass_Deterministic(t *testing.T) {
	fn1 := makeShuffleFunction()
	fn2 := makeShuffleFunction()

	pass := NewShufflePass()

	rng1 := rand.New(rand.NewSource(42))
	labels1 := NewLabels(42, "test")
	labels1.GetFunctionLabels("shuffleTest", 0)
	if err := pass.Apply([]*ir.FunctionIR{fn1}, rng1, labels1); err != nil {
		t.Fatalf("run 1 failed: %v", err)
	}

	rng2 := rand.New(rand.NewSource(42))
	labels2 := NewLabels(42, "test")
	labels2.GetFunctionLabels("shuffleTest", 0)
	if err := pass.Apply([]*ir.FunctionIR{fn2}, rng2, labels2); err != nil {
		t.Fatalf("run 2 failed: %v", err)
	}

	// Instructions must be identical.
	if len(fn1.Instrs) != len(fn2.Instrs) {
		t.Fatalf("determinism: instruction count differs: %d vs %d", len(fn1.Instrs), len(fn2.Instrs))
	}
	for i := range fn1.Instrs {
		a, b := fn1.Instrs[i], fn2.Instrs[i]
		if a.Op != b.Op || a.UID != b.UID {
			t.Errorf("determinism: instr %d differs", i)
		}
		if len(a.Operands) != len(b.Operands) {
			t.Errorf("determinism: instr %d operand count differs", i)
			continue
		}
		for j := range a.Operands {
			if a.Operands[j] != b.Operands[j] {
				t.Errorf("determinism: instr %d operand %d: %d vs %d", i, j, a.Operands[j], b.Operands[j])
			}
		}
	}

	// Permutations must be identical.
	fl1 := labels1.GetFunctionLabels("shuffleTest", 0)
	fl2 := labels2.GetFunctionLabels("shuffleTest", 0)
	if len(fl1.SlotPermutation) != len(fl2.SlotPermutation) {
		t.Fatalf("determinism: slot permutation length differs")
	}
	for i := range fl1.SlotPermutation {
		if fl1.SlotPermutation[i] != fl2.SlotPermutation[i] {
			t.Errorf("determinism: slot permutation[%d]: %d vs %d", i, fl1.SlotPermutation[i], fl2.SlotPermutation[i])
		}
	}
}

func TestShufflePass_SkipsNoLocals(t *testing.T) {
	// A function with NumLocals == NumParams has no non-parameter locals.
	fn := makeSimpleFunction() // add: NumLocals=2, NumParams=2

	pass := NewShufflePass()
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("add", 0)

	if err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("ShufflePass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("add", 0)
	if fl.Shuffled {
		t.Error("expected Shuffled=false for function with no non-param locals")
	}
	if fl.SlotPermutation != nil {
		t.Error("expected nil SlotPermutation for skipped function")
	}
}

func TestShufflePass_ShuffledFlag(t *testing.T) {
	fn := makeShuffleFunction()

	pass := NewShufflePass()
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("shuffleTest", 0)

	if err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("ShufflePass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("shuffleTest", 0)
	if !fl.Shuffled {
		t.Error("expected Shuffled=true")
	}
}

func TestShufflePass_PassParams(t *testing.T) {
	fn := makeShuffleFunction()

	pass := &ShufflePass{PaddingMax: 3}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("shuffleTest", 0)

	if err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("ShufflePass.Apply failed: %v", err)
	}

	params, ok := labels.PassParams["shuffle"]
	if !ok {
		t.Fatal("expected pass params recorded for shuffle")
	}
	m, ok := params.(map[string]interface{})
	if !ok {
		t.Fatalf("expected map, got %T", params)
	}
	if pm, ok := m["padding_max"]; !ok || pm != 3 {
		t.Errorf("expected padding_max=3, got %v", pm)
	}
}

func TestShufflePass_PipelineConfig(t *testing.T) {
	fn := makeShuffleFunction()

	passes := []Pass{NewShufflePass(), NewJunkPass()}
	labels, err := RunPipeline([]*ir.FunctionIR{fn}, passes, 42)
	if err != nil {
		t.Fatalf("RunPipeline failed: %v", err)
	}

	if labels.Config != "L+J" {
		t.Errorf("expected config L+J, got %s", labels.Config)
	}
}
