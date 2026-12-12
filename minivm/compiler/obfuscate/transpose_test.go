package obfuscate

import (
	"math/rand"
	"testing"

	"minivm/ir"
	"minivm/isa"
)

// ---------- TransposePass tests ----------

func TestTransposePass_Block0StaysFirst(t *testing.T) {
	fn := makeLoopFunction()

	// Record block 0's first instruction UID.
	blocks := splitBasicBlocks(fn)
	block0FirstUID := blocks[0].instrs[0].UID

	pass := NewTransposePass()
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("sumTo", 0)

	if err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("TransposePass.Apply failed: %v", err)
	}

	// The first instruction in the output must still be block 0's first instruction.
	if fn.Instrs[0].UID != block0FirstUID {
		t.Errorf("block 0 did not stay first: expected first UID %d, got %d",
			block0FirstUID, fn.Instrs[0].UID)
	}

	fl := labels.GetFunctionLabels("sumTo", 0)
	if !fl.Transposed {
		t.Error("expected Transposed=true")
	}
	if len(fl.BlockPermutation) == 0 {
		t.Error("expected BlockPermutation to be recorded")
	}
	if fl.BlockPermutation[0] != 0 {
		t.Errorf("block 0 should map to position 0, got %d", fl.BlockPermutation[0])
	}
}

func TestTransposePass_PreservesOriginalInstructions(t *testing.T) {
	fn := makeLoopFunction()

	// Collect all original UIDs.
	origUIDs := make(map[int]bool)
	for _, instr := range fn.Instrs {
		origUIDs[instr.UID] = true
	}
	origCount := len(origUIDs)

	pass := NewTransposePass()
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("sumTo", 0)

	if err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("TransposePass.Apply failed: %v", err)
	}

	// Every original UID must still be present.
	found := 0
	for _, instr := range fn.Instrs {
		if origUIDs[instr.UID] {
			found++
		}
	}
	if found != origCount {
		t.Errorf("expected all %d original instructions preserved, found %d", origCount, found)
	}

	// No original UID should appear more than once.
	seen := make(map[int]int)
	for _, instr := range fn.Instrs {
		seen[instr.UID]++
	}
	for uid, count := range seen {
		if origUIDs[uid] && count > 1 {
			t.Errorf("original UID %d duplicated (%d times)", uid, count)
		}
	}
}

func TestTransposePass_InsertedInstructionsTagged(t *testing.T) {
	fn := makeLoopFunction()

	origUIDs := make(map[int]bool)
	for _, instr := range fn.Instrs {
		origUIDs[instr.UID] = true
	}

	pass := NewTransposePass()
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("sumTo", 0)

	if err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("TransposePass.Apply failed: %v", err)
	}

	for _, instr := range fn.Instrs {
		if !origUIDs[instr.UID] {
			// New instruction must have a "transpose:" comment.
			if len(instr.Comment) < 10 || instr.Comment[:10] != "transpose:" {
				t.Errorf("inserted instruction UID %d has non-transpose comment %q",
					instr.UID, instr.Comment)
			}
			// Must be VM_GOTO (fallthrough_jump) or VM_IDLE (block_label).
			if instr.Op != isa.VM_GOTO && instr.Op != isa.VM_IDLE {
				t.Errorf("inserted instruction UID %d has unexpected op %s",
					instr.UID, isa.Lookup(instr.Op).Mnemonic)
			}
		}
	}
}

func TestTransposePass_PermutationRecorded(t *testing.T) {
	fn := makeLoopFunction()

	blocks := splitBasicBlocks(fn)
	nBlocks := len(blocks)

	pass := NewTransposePass()
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("sumTo", 0)

	if err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("TransposePass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("sumTo", 0)
	if len(fl.BlockPermutation) != nBlocks {
		t.Fatalf("expected permutation of length %d, got %d", nBlocks, len(fl.BlockPermutation))
	}

	// The permutation must be a valid permutation of [0, nBlocks).
	posUsed := make(map[int]bool)
	for origBlock, newPos := range fl.BlockPermutation {
		if newPos < 0 || newPos >= nBlocks {
			t.Errorf("block %d mapped to out-of-range position %d", origBlock, newPos)
		}
		if posUsed[newPos] {
			t.Errorf("position %d used by multiple blocks", newPos)
		}
		posUsed[newPos] = true
	}
}

func TestTransposePass_Deterministic(t *testing.T) {
	fn1 := makeLoopFunction()
	fn2 := makeLoopFunction()

	pass := NewTransposePass()

	rng1 := rand.New(rand.NewSource(42))
	labels1 := NewLabels(42, "test")
	labels1.GetFunctionLabels("sumTo", 0)
	pass.Apply([]*ir.FunctionIR{fn1}, rng1, labels1)

	rng2 := rand.New(rand.NewSource(42))
	labels2 := NewLabels(42, "test")
	labels2.GetFunctionLabels("sumTo", 0)
	pass.Apply([]*ir.FunctionIR{fn2}, rng2, labels2)

	if len(fn1.Instrs) != len(fn2.Instrs) {
		t.Fatalf("determinism: different instruction counts: %d vs %d",
			len(fn1.Instrs), len(fn2.Instrs))
	}
	for i := range fn1.Instrs {
		if fn1.Instrs[i].UID != fn2.Instrs[i].UID {
			t.Errorf("determinism: instr %d UID differs: %d vs %d",
				i, fn1.Instrs[i].UID, fn2.Instrs[i].UID)
			break
		}
		if fn1.Instrs[i].Op != fn2.Instrs[i].Op {
			t.Errorf("determinism: instr %d Op differs: %v vs %v",
				i, fn1.Instrs[i].Op, fn2.Instrs[i].Op)
			break
		}
	}

	fl1 := labels1.GetFunctionLabels("sumTo", 0)
	fl2 := labels2.GetFunctionLabels("sumTo", 0)
	if len(fl1.BlockPermutation) != len(fl2.BlockPermutation) {
		t.Fatalf("determinism: permutation lengths differ")
	}
	for i := range fl1.BlockPermutation {
		if fl1.BlockPermutation[i] != fl2.BlockPermutation[i] {
			t.Errorf("determinism: permutation[%d] differs: %d vs %d",
				i, fl1.BlockPermutation[i], fl2.BlockPermutation[i])
		}
	}
}

func TestTransposePass_SkipsSingleBlock(t *testing.T) {
	fn := makeSimpleFunction() // single block: LDL, LDL, SUMI, BACK
	origLen := len(fn.Instrs)

	pass := NewTransposePass()
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("add", 0)

	if err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("TransposePass.Apply failed: %v", err)
	}

	if len(fn.Instrs) != origLen {
		t.Errorf("expected no change for single-block function, got %d instrs (was %d)",
			len(fn.Instrs), origLen)
	}

	fl := labels.GetFunctionLabels("add", 0)
	if fl.Transposed {
		t.Error("expected Transposed=false for single-block function")
	}
}

func TestTransposePass_FallthroughJumpsPresent(t *testing.T) {
	// Use a fixed seed that is likely to shuffle blocks, then verify
	// that for every VM_GOTO with "transpose:fallthrough_jump", its
	// target label exists somewhere in the instruction stream.
	fn := makeLoopFunction()

	pass := NewTransposePass()
	rng := rand.New(rand.NewSource(99))
	labels := NewLabels(99, "test")
	labels.GetFunctionLabels("sumTo", 0)

	if err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("TransposePass.Apply failed: %v", err)
	}

	// Build a set of defined label IDs.
	definedLabels := make(map[int]bool)
	for _, instr := range fn.Instrs {
		if instr.Op == isa.VM_IDLE && len(instr.Operands) > 0 {
			definedLabels[instr.Operands[0]] = true
		}
	}

	for _, instr := range fn.Instrs {
		if instr.Comment == "transpose:fallthrough_jump" {
			if instr.Op != isa.VM_GOTO {
				t.Errorf("fallthrough_jump instruction is not VM_GOTO: %s",
					isa.Lookup(instr.Op).Mnemonic)
			}
			if len(instr.Operands) == 0 {
				t.Error("fallthrough_jump has no operands")
				continue
			}
			targetLabel := instr.Operands[0]
			if !definedLabels[targetLabel] {
				t.Errorf("fallthrough_jump targets label %d which is not defined", targetLabel)
			}
		}
	}
}

func TestTransposePass_InPipeline(t *testing.T) {
	fn := makeLoopFunction()

	passes := []Pass{
		NewTransposePass(),
	}
	labels, err := RunPipeline([]*ir.FunctionIR{fn}, passes, 42)
	if err != nil {
		t.Fatalf("RunPipeline failed: %v", err)
	}

	if labels.Config != "T" {
		t.Errorf("expected config T, got %s", labels.Config)
	}
	if len(labels.Passes) != 1 || labels.Passes[0] != "transpose" {
		t.Errorf("expected passes [transpose], got %v", labels.Passes)
	}
}

func TestTransposePass_WithFlatten(t *testing.T) {
	// Transpose then flatten: the pipeline order from the spec.
	fn := makeLoopFunction()

	passes := []Pass{
		NewTransposePass(),
		NewFlattenPass(),
	}
	labels, err := RunPipeline([]*ir.FunctionIR{fn}, passes, 42)
	if err != nil {
		t.Fatalf("RunPipeline failed: %v", err)
	}

	if labels.Config != "T+F" {
		t.Errorf("expected config T+F, got %s", labels.Config)
	}

	fl := labels.GetFunctionLabels("sumTo", 0)
	if !fl.Transposed {
		t.Error("expected Transposed=true")
	}
	if !fl.Flattened {
		t.Error("expected Flattened=true")
	}
}
