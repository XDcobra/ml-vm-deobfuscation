package obfuscate

import (
	"math/rand"
	"strings"
	"testing"

	"minivm/ir"
	"minivm/isa"
)

// makeBogusEligibleFunction creates a function that uses all ops needed by the
// bogus loop scaffold and all three templates: IMM, STL, LDL, TGT, BRF, GOTO,
// IDLE, DIFI, SUMI, PRDI, REMI, TEQ.
//
// Semantically it computes a sum/product countdown loop with a parity check,
// but the exact semantics don't matter — the function exists so that the
// op-identity constraint allows bogus loop injection.
func makeBogusEligibleFunction() *ir.FunctionIR {
	return &ir.FunctionIR{
		Name:      "compute",
		NumLocals: 3, // n, result, temp
		NumParams: 1,
		Constants: []ir.Value{
			ir.IntVal(0), // 0
			ir.IntVal(1), // 1
			ir.IntVal(2), // 2
		},
		Instrs: []ir.Instr{
			// Init: result = 0
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 1},
			{Op: isa.VM_STL, Operands: []int{1}, UID: 2},
			// Init: temp = 1
			{Op: isa.VM_IMM, Operands: []int{1}, UID: 3},
			{Op: isa.VM_STL, Operands: []int{2}, UID: 4},
			// Loop head
			{Op: isa.VM_IDLE, Operands: []int{100}, UID: 5},
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 6},
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 7},
			{Op: isa.VM_TGT, UID: 8},
			{Op: isa.VM_BRF, Operands: []int{101}, UID: 9},
			// Body: result = result + n
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 10},
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 11},
			{Op: isa.VM_SUMI, UID: 12},
			{Op: isa.VM_STL, Operands: []int{1}, UID: 13},
			// temp = temp * n
			{Op: isa.VM_LDL, Operands: []int{2}, UID: 14},
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 15},
			{Op: isa.VM_PRDI, UID: 16},
			{Op: isa.VM_STL, Operands: []int{2}, UID: 17},
			// Check: n % 2 == 0 (result discarded)
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 18},
			{Op: isa.VM_IMM, Operands: []int{2}, UID: 19},
			{Op: isa.VM_REMI, UID: 20},
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 21},
			{Op: isa.VM_TEQ, UID: 22},
			{Op: isa.VM_DROP, UID: 23},
			// Decrement: n = n - 1
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 24},
			{Op: isa.VM_IMM, Operands: []int{1}, UID: 25},
			{Op: isa.VM_DIFI, UID: 26},
			{Op: isa.VM_STL, Operands: []int{0}, UID: 27},
			// Loop back
			{Op: isa.VM_GOTO, Operands: []int{100}, UID: 28},
			// Exit
			{Op: isa.VM_IDLE, Operands: []int{101}, UID: 29},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 30},
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 31},
		},
	}
}

// ---------- Bogus pass tests ----------

func TestBogusPass_InsertsLoops(t *testing.T) {
	fn := makeBogusEligibleFunction()
	origLen := len(fn.Instrs)

	pass := &BogusPass{Density: 1.0, MinIter: 3, MaxIter: 6}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("compute", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	if len(fn.Instrs) <= origLen {
		t.Errorf("expected more instructions after bogus pass, got %d (was %d)", len(fn.Instrs), origLen)
	}

	fl := labels.GetFunctionLabels("compute", 0)
	if len(fl.DummyGroups) == 0 {
		t.Error("expected dummy groups in labels")
	}
	for _, g := range fl.DummyGroups {
		if g.Kind != "bogus_loop" {
			t.Errorf("expected dummy group kind bogus_loop, got %s", g.Kind)
		}
	}
}

func TestBogusPass_StackNeutral(t *testing.T) {
	fn := makeBogusEligibleFunction()
	origInstrs := make([]ir.Instr, len(fn.Instrs))
	copy(origInstrs, fn.Instrs)
	origDepths := simulateStackDepths(origInstrs)

	pass := &BogusPass{Density: 1.0, MinIter: 3, MaxIter: 3}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("compute", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	newDepths := simulateStackDepths(fn.Instrs)

	// Verify that original instructions have the same stack depth before and
	// after the pass. This confirms each inserted bogus loop is stack-neutral.
	origIdx := 0
	for newIdx, instr := range fn.Instrs {
		if origIdx < len(origInstrs) && instr.UID == origInstrs[origIdx].UID {
			if newDepths[newIdx] != origDepths[origIdx] {
				t.Errorf("original instr UID %d (op %s): depth changed from %d to %d",
					instr.UID, isa.Lookup(instr.Op).Mnemonic,
					origDepths[origIdx], newDepths[newIdx])
			}
			origIdx++
		}
	}
	if origIdx != len(origInstrs) {
		t.Errorf("not all original instructions found: matched %d of %d", origIdx, len(origInstrs))
	}
}

func TestBogusPass_OpIdentityConstraint(t *testing.T) {
	fn := makeBogusEligibleFunction()

	// Collect original ops.
	origOps := make(map[isa.Op]bool)
	for _, instr := range fn.Instrs {
		origOps[instr.Op] = true
	}

	pass := &BogusPass{Density: 1.0, MinIter: 3, MaxIter: 6}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("compute", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	// All bogus instructions should use ops from the original set.
	for _, instr := range fn.Instrs {
		if strings.HasPrefix(instr.Comment, "junk:bogus_loop:") {
			if !origOps[instr.Op] {
				t.Errorf("bogus instruction uses op %s not in original op set",
					isa.Lookup(instr.Op).Mnemonic)
			}
		}
	}
}

func TestBogusPass_DummyGroupUIDs(t *testing.T) {
	fn := makeBogusEligibleFunction()

	pass := &BogusPass{Density: 1.0, MinIter: 3, MaxIter: 3}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("compute", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("compute", 0)

	// Count total UIDs in dummy groups.
	totalGroupUIDs := 0
	groupUIDs := make(map[int]bool)
	for _, g := range fl.DummyGroups {
		totalGroupUIDs += len(g.UIDs)
		for _, uid := range g.UIDs {
			groupUIDs[uid] = true
		}
	}

	// Count bogus instructions in the IR.
	bogusCount := 0
	for _, instr := range fn.Instrs {
		if strings.HasPrefix(instr.Comment, "junk:bogus_loop:") {
			bogusCount++
			if !groupUIDs[instr.UID] {
				t.Errorf("bogus instruction UID %d not found in any DummyGroup", instr.UID)
			}
		}
	}

	if totalGroupUIDs != bogusCount {
		t.Errorf("dummy group UID count (%d) != bogus instruction count (%d)", totalGroupUIDs, bogusCount)
	}
}

func TestBogusPass_IterationCount(t *testing.T) {
	fn := makeBogusEligibleFunction()

	minIter := 4
	maxIter := 5
	pass := &BogusPass{Density: 1.0, MinIter: minIter, MaxIter: maxIter}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("compute", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	// Find the counter init IMM instructions and check their constant values.
	for _, instr := range fn.Instrs {
		if strings.HasSuffix(instr.Comment, ":init_ctr_push") {
			if len(instr.Operands) == 0 {
				t.Fatal("init_ctr_push has no operands")
			}
			constIdx := instr.Operands[0]
			if constIdx < 0 || constIdx >= len(fn.Constants) {
				t.Fatalf("init_ctr_push operand %d out of range", constIdx)
			}
			val := fn.Constants[constIdx].I64
			if val < int64(minIter) || val > int64(maxIter) {
				t.Errorf("iteration count %d not in [%d, %d]", val, minIter, maxIter)
			}
		}
	}
}

func TestBogusPass_Deterministic(t *testing.T) {
	fn1 := makeBogusEligibleFunction()
	fn2 := makeBogusEligibleFunction()

	pass := &BogusPass{Density: 0.5, MinIter: 3, MaxIter: 6}

	rng1 := rand.New(rand.NewSource(42))
	labels1 := NewLabels(42, "test")
	labels1.GetFunctionLabels("compute", 0)
	pass.Apply([]*ir.FunctionIR{fn1}, rng1, labels1)

	rng2 := rand.New(rand.NewSource(42))
	labels2 := NewLabels(42, "test")
	labels2.GetFunctionLabels("compute", 0)
	pass.Apply([]*ir.FunctionIR{fn2}, rng2, labels2)

	if len(fn1.Instrs) != len(fn2.Instrs) {
		t.Fatalf("determinism: different instruction counts: %d vs %d", len(fn1.Instrs), len(fn2.Instrs))
	}
	for i := range fn1.Instrs {
		if fn1.Instrs[i].UID != fn2.Instrs[i].UID {
			t.Errorf("determinism: instr %d UID differs: %d vs %d", i, fn1.Instrs[i].UID, fn2.Instrs[i].UID)
			break
		}
		if fn1.Instrs[i].Op != fn2.Instrs[i].Op {
			t.Errorf("determinism: instr %d Op differs: %v vs %v", i, fn1.Instrs[i].Op, fn2.Instrs[i].Op)
			break
		}
	}

	fl1 := labels1.GetFunctionLabels("compute", 0)
	fl2 := labels2.GetFunctionLabels("compute", 0)
	if len(fl1.DummyGroups) != len(fl2.DummyGroups) {
		t.Errorf("determinism: dummy group counts differ: %d vs %d",
			len(fl1.DummyGroups), len(fl2.DummyGroups))
	}
}

func TestBogusPass_DensityZero_NoLoops(t *testing.T) {
	fn := makeBogusEligibleFunction()
	origLen := len(fn.Instrs)

	pass := &BogusPass{Density: 0, MinIter: 3, MaxIter: 6}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("compute", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	// With density=0, no bogus loops should be inserted.
	// However, 3 scratch locals are still allocated for eligible functions.
	for _, instr := range fn.Instrs {
		if strings.HasPrefix(instr.Comment, "junk:bogus_loop:") {
			t.Error("expected no bogus instructions with density=0")
			break
		}
	}

	fl := labels.GetFunctionLabels("compute", 0)
	if len(fl.DummyGroups) != 0 {
		t.Errorf("expected 0 dummy groups with density=0, got %d", len(fl.DummyGroups))
	}

	// Original instructions should be unchanged (instruction count may differ
	// only by the fact that no bogus instructions were added).
	origFn := makeBogusEligibleFunction()
	if len(fn.Instrs) != origLen {
		t.Errorf("expected %d instructions with density=0, got %d", len(origFn.Instrs), len(fn.Instrs))
	}
}

func TestBogusPass_SkipsFunctionWithoutScaffoldOps(t *testing.T) {
	// makeSimpleFunction only has LDL, SUMI, BACK — missing TGT, BRF, GOTO,
	// IDLE, DIFI. The pass should skip it entirely.
	fn := makeSimpleFunction()
	origLen := len(fn.Instrs)
	origLocals := fn.NumLocals

	pass := &BogusPass{Density: 1.0, MinIter: 3, MaxIter: 6}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("add", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	if len(fn.Instrs) != origLen {
		t.Errorf("expected no change for function without scaffold ops, got %d instrs (was %d)",
			len(fn.Instrs), origLen)
	}
	if fn.NumLocals != origLocals {
		t.Errorf("expected no scratch local allocation for skipped function, NumLocals changed from %d to %d",
			origLocals, fn.NumLocals)
	}

	fl := labels.GetFunctionLabels("add", 0)
	if len(fl.BogusLocals) != 0 {
		t.Errorf("expected no BogusLocals for skipped function, got %v", fl.BogusLocals)
	}
}

func TestBogusPass_SkipsFunctionMissingTemplateOps(t *testing.T) {
	// Create a function that has all scaffold ops but none of the template
	// extra ops (no SUMI, PRDI, REMI, TEQ). The pass should skip it because
	// no templates are available.
	fn := &ir.FunctionIR{
		Name:      "scaffoldOnly",
		NumLocals: 2,
		NumParams: 1,
		Constants: []ir.Value{
			ir.IntVal(0),
			ir.IntVal(1),
		},
		Instrs: []ir.Instr{
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 1},
			{Op: isa.VM_STL, Operands: []int{1}, UID: 2},
			{Op: isa.VM_IDLE, Operands: []int{10}, UID: 3},
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 4},
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 5},
			{Op: isa.VM_TGT, UID: 6},
			{Op: isa.VM_BRF, Operands: []int{11}, UID: 7},
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 8},
			{Op: isa.VM_IMM, Operands: []int{1}, UID: 9},
			{Op: isa.VM_DIFI, UID: 10},
			{Op: isa.VM_STL, Operands: []int{0}, UID: 11},
			{Op: isa.VM_GOTO, Operands: []int{10}, UID: 12},
			{Op: isa.VM_IDLE, Operands: []int{11}, UID: 13},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 14},
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 15},
		},
	}

	origLen := len(fn.Instrs)
	origLocals := fn.NumLocals

	pass := &BogusPass{Density: 1.0, MinIter: 3, MaxIter: 6}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("scaffoldOnly", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	if len(fn.Instrs) != origLen {
		t.Errorf("expected no change for function without template ops, got %d instrs (was %d)",
			len(fn.Instrs), origLen)
	}
	if fn.NumLocals != origLocals {
		t.Errorf("expected no scratch allocation, NumLocals changed from %d to %d",
			origLocals, fn.NumLocals)
	}
}

func TestBogusPass_ScratchLocalsAllocated(t *testing.T) {
	fn := makeBogusEligibleFunction()
	origLocals := fn.NumLocals

	pass := &BogusPass{Density: 0.5, MinIter: 3, MaxIter: 6}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("compute", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	// Should have allocated 3 scratch locals.
	if fn.NumLocals != origLocals+3 {
		t.Errorf("expected NumLocals=%d, got %d", origLocals+3, fn.NumLocals)
	}

	fl := labels.GetFunctionLabels("compute", 0)
	if len(fl.BogusLocals) != 3 {
		t.Fatalf("expected 3 bogus locals, got %d", len(fl.BogusLocals))
	}
	if fl.BogusLocals[0] != origLocals {
		t.Errorf("bogus local 0: expected %d, got %d", origLocals, fl.BogusLocals[0])
	}
	if fl.BogusLocals[1] != origLocals+1 {
		t.Errorf("bogus local 1: expected %d, got %d", origLocals+1, fl.BogusLocals[1])
	}
	if fl.BogusLocals[2] != origLocals+2 {
		t.Errorf("bogus local 2: expected %d, got %d", origLocals+2, fl.BogusLocals[2])
	}
}

func TestBogusPass_ScratchLocalsNotOverlappingReal(t *testing.T) {
	fn := makeBogusEligibleFunction()
	origLocals := fn.NumLocals

	pass := &BogusPass{Density: 1.0, MinIter: 3, MaxIter: 3}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("compute", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	// All bogus STL/LDL should reference scratch slots beyond original locals.
	for _, instr := range fn.Instrs {
		if strings.HasPrefix(instr.Comment, "junk:bogus_loop:") {
			if (instr.Op == isa.VM_STL || instr.Op == isa.VM_LDL) && len(instr.Operands) > 0 {
				slot := instr.Operands[0]
				if slot < origLocals {
					t.Errorf("bogus %s writes to real local slot %d (orig locals: %d)",
						isa.Lookup(instr.Op).Mnemonic, slot, origLocals)
				}
			}
		}
	}
}

func TestBogusPass_CommentPrefix(t *testing.T) {
	fn := makeBogusEligibleFunction()

	pass := &BogusPass{Density: 1.0, MinIter: 3, MaxIter: 3}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("compute", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	// All bogus instructions should have the "junk:bogus_loop:" comment prefix.
	foundBogus := false
	for _, instr := range fn.Instrs {
		if instr.UID >= 1_000_000 && !strings.HasPrefix(instr.Comment, "junk:bogus_loop:") {
			// This would be a pass-inserted instruction without the right prefix.
			// (Only check UIDs >= passUIDBase since original instructions have lower UIDs.)
			t.Errorf("pass-inserted instruction UID %d has unexpected comment %q",
				instr.UID, instr.Comment)
		}
		if strings.HasPrefix(instr.Comment, "junk:bogus_loop:") {
			foundBogus = true
		}
	}
	if !foundBogus {
		t.Error("expected at least one instruction with junk:bogus_loop: prefix")
	}
}

func TestBogusPass_AllTemplatesUsed(t *testing.T) {
	// With high density and enough instructions, all three templates should
	// appear at least once over multiple runs with different seeds.
	templatesSeen := make(map[string]bool)

	for seed := int64(0); seed < 100; seed++ {
		fn := makeBogusEligibleFunction()
		pass := &BogusPass{Density: 1.0, MinIter: 3, MaxIter: 3}
		rng := rand.New(rand.NewSource(seed))
		labels := NewLabels(seed, "test")
		labels.GetFunctionLabels("compute", 0)

		pass.Apply([]*ir.FunctionIR{fn}, rng, labels)

		for _, instr := range fn.Instrs {
			c := instr.Comment
			if strings.Contains(c, "counter_sum") {
				templatesSeen["counter_sum"] = true
			}
			if strings.Contains(c, "counter_product") {
				templatesSeen["counter_product"] = true
			}
			if strings.Contains(c, "conditional_step") {
				templatesSeen["conditional_step"] = true
			}
		}
		if len(templatesSeen) == 3 {
			break
		}
	}

	for _, name := range []string{"counter_sum", "counter_product", "conditional_step"} {
		if !templatesSeen[name] {
			t.Errorf("template %q was never used across 100 seeds", name)
		}
	}
}

func TestBogusPass_LoopStructure(t *testing.T) {
	fn := makeBogusEligibleFunction()

	pass := &BogusPass{Density: 1.0, MinIter: 4, MaxIter: 4}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("compute", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	// Find the first bogus loop by looking for ":init_acc_push".
	loopStart := -1
	for i, instr := range fn.Instrs {
		if strings.HasSuffix(instr.Comment, ":init_acc_push") {
			loopStart = i
			break
		}
	}
	if loopStart < 0 {
		t.Fatal("no bogus loop found")
	}

	// Verify init structure: IMM + STL (acc), IMM + STL (ctr)
	if fn.Instrs[loopStart].Op != isa.VM_IMM {
		t.Errorf("expected IMM at loop start, got %s", isa.Lookup(fn.Instrs[loopStart].Op).Mnemonic)
	}
	if fn.Instrs[loopStart+1].Op != isa.VM_STL {
		t.Errorf("expected STL at loop start+1, got %s", isa.Lookup(fn.Instrs[loopStart+1].Op).Mnemonic)
	}
	if fn.Instrs[loopStart+2].Op != isa.VM_IMM {
		t.Errorf("expected IMM at loop start+2, got %s", isa.Lookup(fn.Instrs[loopStart+2].Op).Mnemonic)
	}
	if fn.Instrs[loopStart+3].Op != isa.VM_STL {
		t.Errorf("expected STL at loop start+3, got %s", isa.Lookup(fn.Instrs[loopStart+3].Op).Mnemonic)
	}

	// Verify loop head: IDLE + LDL + IMM + TGT + BRF
	if fn.Instrs[loopStart+4].Op != isa.VM_IDLE {
		t.Errorf("expected IDLE at loop start+4, got %s", isa.Lookup(fn.Instrs[loopStart+4].Op).Mnemonic)
	}
	if fn.Instrs[loopStart+5].Op != isa.VM_LDL {
		t.Errorf("expected LDL at loop start+5, got %s", isa.Lookup(fn.Instrs[loopStart+5].Op).Mnemonic)
	}
	if fn.Instrs[loopStart+6].Op != isa.VM_IMM {
		t.Errorf("expected IMM at loop start+6, got %s", isa.Lookup(fn.Instrs[loopStart+6].Op).Mnemonic)
	}
	if fn.Instrs[loopStart+7].Op != isa.VM_TGT {
		t.Errorf("expected TGT at loop start+7, got %s", isa.Lookup(fn.Instrs[loopStart+7].Op).Mnemonic)
	}
	if fn.Instrs[loopStart+8].Op != isa.VM_BRF {
		t.Errorf("expected BRF at loop start+8, got %s", isa.Lookup(fn.Instrs[loopStart+8].Op).Mnemonic)
	}

	// Find the loop exit: search for ":exit" comment in this loop's instructions.
	loopEnd := -1
	for i := loopStart; i < len(fn.Instrs); i++ {
		if strings.HasSuffix(fn.Instrs[i].Comment, ":exit") &&
			strings.HasPrefix(fn.Instrs[i].Comment, "junk:bogus_loop:") {
			loopEnd = i
			break
		}
	}
	if loopEnd < 0 {
		t.Fatal("no exit label found for bogus loop")
	}

	// The instruction before the exit IDLE should be a GOTO.
	if fn.Instrs[loopEnd-1].Op != isa.VM_GOTO {
		t.Errorf("expected GOTO before exit label, got %s",
			isa.Lookup(fn.Instrs[loopEnd-1].Op).Mnemonic)
	}

	// The exit label should be an IDLE instruction.
	if fn.Instrs[loopEnd].Op != isa.VM_IDLE {
		t.Errorf("expected IDLE at exit label, got %s",
			isa.Lookup(fn.Instrs[loopEnd].Op).Mnemonic)
	}

	// Verify the GOTO targets the loop head IDLE, and the BRF targets the exit IDLE.
	headLabelID := fn.Instrs[loopStart+4].Operands[0]
	exitLabelID := fn.Instrs[loopEnd].Operands[0]
	gotoTarget := fn.Instrs[loopEnd-1].Operands[0]
	brfTarget := fn.Instrs[loopStart+8].Operands[0]

	if gotoTarget != headLabelID {
		t.Errorf("GOTO target (%d) != loop head label (%d)", gotoTarget, headLabelID)
	}
	if brfTarget != exitLabelID {
		t.Errorf("BRF target (%d) != exit label (%d)", brfTarget, exitLabelID)
	}
}

// ---------- Pipeline integration ----------

func TestBogusPass_InPipeline(t *testing.T) {
	fn := makeBogusEligibleFunction()

	passes := []Pass{
		NewJunkPass(),
		NewBogusPass(),
	}
	labels, err := RunPipeline([]*ir.FunctionIR{fn}, passes, 42)
	if err != nil {
		t.Fatalf("RunPipeline failed: %v", err)
	}

	if labels.Config != "J+B" {
		t.Errorf("expected config J+B, got %s", labels.Config)
	}
	if len(labels.Passes) != 2 || labels.Passes[1] != "bogus" {
		t.Errorf("expected passes [junk, bogus], got %v", labels.Passes)
	}
}

func TestBogusPass_AdaptiveScaffold(t *testing.T) {
	// Function that has SUMI (but NOT DIFI) and TNE (but NOT TGT).
	// The adaptive scaffold should use SUMI with -1 and TNE with 0.
	fn := &ir.FunctionIR{
		Name:      "sumiOnly",
		NumLocals: 2,
		NumParams: 1,
		Constants: []ir.Value{
			ir.IntVal(0), // 0
			ir.IntVal(1), // 1
		},
		Instrs: []ir.Instr{
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 1},
			{Op: isa.VM_STL, Operands: []int{1}, UID: 2},
			{Op: isa.VM_IDLE, Operands: []int{10}, UID: 3},
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 4},
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 5},
			{Op: isa.VM_TNE, UID: 6},
			{Op: isa.VM_BRF, Operands: []int{11}, UID: 7},
			// Body: result += n
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 8},
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 9},
			{Op: isa.VM_SUMI, UID: 10},
			{Op: isa.VM_STL, Operands: []int{1}, UID: 11},
			// Decrement: n = n + (-1)
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 12},
			{Op: isa.VM_IMM, Operands: []int{1}, UID: 13},
			{Op: isa.VM_SUMI, UID: 14},
			{Op: isa.VM_STL, Operands: []int{0}, UID: 15},
			{Op: isa.VM_GOTO, Operands: []int{10}, UID: 16},
			{Op: isa.VM_IDLE, Operands: []int{11}, UID: 17},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 18},
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 19},
		},
	}
	origLen := len(fn.Instrs)

	pass := &BogusPass{Density: 1.0, MinIter: 3, MaxIter: 3}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("sumiOnly", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	if len(fn.Instrs) <= origLen {
		t.Fatalf("expected bogus loops inserted, got %d instrs (was %d)", len(fn.Instrs), origLen)
	}

	// Verify the decrement uses SUMI, not DIFI.
	for _, instr := range fn.Instrs {
		if strings.HasSuffix(instr.Comment, ":dec_op") {
			if instr.Op != isa.VM_SUMI {
				t.Errorf("expected SUMI for decrement, got %s", isa.Lookup(instr.Op).Mnemonic)
			}
		}
	}

	// Verify the comparison uses TNE, not TGT.
	for _, instr := range fn.Instrs {
		if strings.HasSuffix(instr.Comment, ":cmp") {
			if instr.Op != isa.VM_TNE {
				t.Errorf("expected TNE for comparison, got %s", isa.Lookup(instr.Op).Mnemonic)
			}
		}
	}

	// Verify the decrement constant is -1 (for SUMI).
	for _, instr := range fn.Instrs {
		if strings.HasSuffix(instr.Comment, ":dec_push") {
			constIdx := instr.Operands[0]
			val := fn.Constants[constIdx].I64
			if val != -1 {
				t.Errorf("expected decrement constant -1, got %d", val)
			}
		}
	}

	// Verify the comparison constant is 0 (TNE: ctr != 0).
	for _, instr := range fn.Instrs {
		if strings.HasSuffix(instr.Comment, ":push_cmp_const") {
			constIdx := instr.Operands[0]
			val := fn.Constants[constIdx].I64
			if val != 0 {
				t.Errorf("expected comparison constant 0, got %d", val)
			}
		}
	}

	fl := labels.GetFunctionLabels("sumiOnly", 0)
	if len(fl.DummyGroups) == 0 {
		t.Error("expected dummy groups in labels")
	}
}

func TestBogusPass_AdaptiveScaffold_Reversed(t *testing.T) {
	// Function with SUMI, TLT (but no TGT/TNE/TGE) — forces reversed comparison.
	fn := &ir.FunctionIR{
		Name:      "reversedCmp",
		NumLocals: 2,
		NumParams: 1,
		Constants: []ir.Value{
			ir.IntVal(0),
			ir.IntVal(1),
		},
		Instrs: []ir.Instr{
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 1},
			{Op: isa.VM_STL, Operands: []int{1}, UID: 2},
			{Op: isa.VM_IDLE, Operands: []int{10}, UID: 3},
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 4},
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 5},
			{Op: isa.VM_TLT, UID: 6},
			{Op: isa.VM_BRF, Operands: []int{11}, UID: 7},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 8},
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 9},
			{Op: isa.VM_SUMI, UID: 10},
			{Op: isa.VM_STL, Operands: []int{1}, UID: 11},
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 12},
			{Op: isa.VM_IMM, Operands: []int{1}, UID: 13},
			{Op: isa.VM_SUMI, UID: 14},
			{Op: isa.VM_STL, Operands: []int{0}, UID: 15},
			{Op: isa.VM_GOTO, Operands: []int{10}, UID: 16},
			{Op: isa.VM_IDLE, Operands: []int{11}, UID: 17},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 18},
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 19},
		},
	}

	pass := &BogusPass{Density: 1.0, MinIter: 3, MaxIter: 3}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("reversedCmp", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	// Find loop head — with reversed comparison the order is: IDLE, IMM, LDL, TLT, BRF.
	loopStart := -1
	for i, instr := range fn.Instrs {
		if strings.HasSuffix(instr.Comment, ":init_acc_push") {
			loopStart = i
			break
		}
	}
	if loopStart < 0 {
		t.Fatal("no bogus loop found")
	}

	// +4 = IDLE (head), +5 = IMM (const pushed first for reversed), +6 = LDL (ctr), +7 = TLT, +8 = BRF
	if fn.Instrs[loopStart+5].Op != isa.VM_IMM {
		t.Errorf("reversed: expected IMM at +5, got %s", isa.Lookup(fn.Instrs[loopStart+5].Op).Mnemonic)
	}
	if fn.Instrs[loopStart+6].Op != isa.VM_LDL {
		t.Errorf("reversed: expected LDL at +6, got %s", isa.Lookup(fn.Instrs[loopStart+6].Op).Mnemonic)
	}
	if fn.Instrs[loopStart+7].Op != isa.VM_TLT {
		t.Errorf("reversed: expected TLT at +7, got %s", isa.Lookup(fn.Instrs[loopStart+7].Op).Mnemonic)
	}
}

func TestBogusPass_NoDIFI_NoSUMI_Skipped(t *testing.T) {
	// Function with TGT but neither DIFI nor SUMI — cannot decrement, should be skipped.
	fn := &ir.FunctionIR{
		Name:      "noDec",
		NumLocals: 2,
		NumParams: 1,
		Constants: []ir.Value{ir.IntVal(0), ir.IntVal(1)},
		Instrs: []ir.Instr{
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 1},
			{Op: isa.VM_STL, Operands: []int{1}, UID: 2},
			{Op: isa.VM_IDLE, Operands: []int{10}, UID: 3},
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 4},
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 5},
			{Op: isa.VM_TGT, UID: 6},
			{Op: isa.VM_BRF, Operands: []int{11}, UID: 7},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 8},
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 9},
			{Op: isa.VM_PRDI, UID: 10},
			{Op: isa.VM_STL, Operands: []int{1}, UID: 11},
			{Op: isa.VM_GOTO, Operands: []int{10}, UID: 12},
			{Op: isa.VM_IDLE, Operands: []int{11}, UID: 13},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 14},
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 15},
		},
	}
	origLen := len(fn.Instrs)

	pass := &BogusPass{Density: 1.0, MinIter: 3, MaxIter: 6}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("noDec", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	if len(fn.Instrs) != origLen {
		t.Errorf("expected no change for function without decrement ops, got %d (was %d)",
			len(fn.Instrs), origLen)
	}
}

func TestBogusPass_PassParamsRecorded(t *testing.T) {
	fn := makeBogusEligibleFunction()

	pass := &BogusPass{Density: 0.08, MinIter: 3, MaxIter: 6}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("compute", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("BogusPass.Apply failed: %v", err)
	}

	params, ok := labels.PassParams["bogus"]
	if !ok {
		t.Fatal("expected bogus pass params to be recorded")
	}
	pm, ok := params.(map[string]interface{})
	if !ok {
		t.Fatal("expected bogus pass params to be a map")
	}
	if pm["density"] != 0.08 {
		t.Errorf("expected density=0.08, got %v", pm["density"])
	}
	if pm["min_iter"] != 3 {
		t.Errorf("expected min_iter=3, got %v", pm["min_iter"])
	}
	if pm["max_iter"] != 6 {
		t.Errorf("expected max_iter=6, got %v", pm["max_iter"])
	}
}
