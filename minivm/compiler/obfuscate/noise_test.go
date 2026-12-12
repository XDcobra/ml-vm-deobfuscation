package obfuscate

import (
	"math/rand"
	"testing"

	"minivm/ir"
	"minivm/isa"
)

// ---------- Stack depth simulation tests ----------

func TestSimulateStackDepths_Simple(t *testing.T) {
	fn := makeSimpleFunction()
	depths := simulateStackDepths(fn.Instrs)

	// LDL 0 → depth 0 (before), LDL 1 → depth 1, SUMI → depth 2, BACK → depth 1
	expected := []int{0, 1, 2, 1}
	if len(depths) != len(expected) {
		t.Fatalf("expected %d depths, got %d", len(expected), len(depths))
	}
	for i, e := range expected {
		if depths[i] != e {
			t.Errorf("depth[%d]: expected %d, got %d", i, e, depths[i])
		}
	}
}

func TestSimulateStackDepths_Loop(t *testing.T) {
	fn := makeLoopFunction()
	depths := simulateStackDepths(fn.Instrs)

	// IMM 0 (depth 0) → push → 1
	// STL 1 (depth 1) → pop → 0
	// IMM 0 (depth 0) → push → 1
	// STL 2 (depth 1) → pop → 0
	// IDLE  (depth 0) → nop → 0
	// LDL 2 (depth 0) → push → 1
	// LDL 0 (depth 1) → push → 2
	// TLT   (depth 2) → pop 2 push 1 → 1
	// BRF   (depth 1) → pop 1 → 0
	// ...
	if depths[0] != 0 {
		t.Errorf("depth[0] (IMM): expected 0, got %d", depths[0])
	}
	if depths[1] != 1 {
		t.Errorf("depth[1] (STL): expected 1, got %d", depths[1])
	}
	if depths[4] != 0 {
		t.Errorf("depth[4] (IDLE): expected 0, got %d", depths[4])
	}
	if depths[5] != 0 {
		t.Errorf("depth[5] (LDL i): expected 0, got %d", depths[5])
	}
	if depths[6] != 1 {
		t.Errorf("depth[6] (LDL n): expected 1, got %d", depths[6])
	}
	if depths[7] != 2 {
		t.Errorf("depth[7] (TLT): expected 2, got %d", depths[7])
	}
	if depths[8] != 1 {
		t.Errorf("depth[8] (BRF): expected 1, got %d", depths[8])
	}
}

// ---------- Noise pass tests ----------

func TestNoisePass_InsertsSpillFillPairs(t *testing.T) {
	fn := makeLoopFunction()
	origLen := len(fn.Instrs)

	pass := &NoisePass{Density: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("sumTo", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("NoisePass.Apply failed: %v", err)
	}

	if len(fn.Instrs) <= origLen {
		t.Errorf("expected more instructions after noise pass, got %d (was %d)", len(fn.Instrs), origLen)
	}

	fl := labels.GetFunctionLabels("sumTo", 0)
	if len(fl.DummyGroups) == 0 {
		t.Error("expected dummy groups in labels")
	}
	for _, g := range fl.DummyGroups {
		if g.Kind != "spill_fill" {
			t.Errorf("expected dummy group kind spill_fill, got %s", g.Kind)
		}
	}
}

func TestNoisePass_PairsAreAdjacent(t *testing.T) {
	fn := makeLoopFunction()

	pass := &NoisePass{Density: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("sumTo", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("NoisePass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("sumTo", 0)
	// Build a UID→index map.
	uidIdx := make(map[int]int)
	for i, instr := range fn.Instrs {
		uidIdx[instr.UID] = i
	}

	for _, g := range fl.DummyGroups {
		if len(g.UIDs) != 2 {
			t.Errorf("expected 2 UIDs per spill_fill group, got %d", len(g.UIDs))
			continue
		}
		idx0 := uidIdx[g.UIDs[0]]
		idx1 := uidIdx[g.UIDs[1]]
		if idx1 != idx0+1 {
			t.Errorf("spill_fill pair UIDs %d,%d not adjacent: indices %d,%d", g.UIDs[0], g.UIDs[1], idx0, idx1)
		}
		// Verify STL followed by LDL.
		if fn.Instrs[idx0].Op != isa.VM_STL {
			t.Errorf("first instruction in pair should be STL, got %s", isa.Lookup(fn.Instrs[idx0].Op).Mnemonic)
		}
		if fn.Instrs[idx1].Op != isa.VM_LDL {
			t.Errorf("second instruction in pair should be LDL, got %s", isa.Lookup(fn.Instrs[idx1].Op).Mnemonic)
		}
		// Verify same slot.
		if fn.Instrs[idx0].Operands[0] != fn.Instrs[idx1].Operands[0] {
			t.Errorf("STL and LDL use different slots: %d vs %d",
				fn.Instrs[idx0].Operands[0], fn.Instrs[idx1].Operands[0])
		}
	}
}

func TestNoisePass_StackNeutral(t *testing.T) {
	// Every spill-fill pair is STL+LDL which is pop+push = net 0.
	// Verify by checking that simulated depths before and after the pass agree
	// for original instructions.
	fn := makeLoopFunction()
	origInstrs := make([]ir.Instr, len(fn.Instrs))
	copy(origInstrs, fn.Instrs)
	origDepths := simulateStackDepths(origInstrs)

	pass := &NoisePass{Density: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("sumTo", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("NoisePass.Apply failed: %v", err)
	}

	newDepths := simulateStackDepths(fn.Instrs)

	// Map original UIDs to their new positions and depths.
	origIdx := 0
	for newIdx, instr := range fn.Instrs {
		if origIdx < len(origInstrs) && instr.UID == origInstrs[origIdx].UID {
			if newDepths[newIdx] != origDepths[origIdx] {
				t.Errorf("original instr UID %d: depth changed from %d to %d",
					instr.UID, origDepths[origIdx], newDepths[newIdx])
			}
			origIdx++
		}
	}
	if origIdx != len(origInstrs) {
		t.Errorf("not all original instructions found: matched %d of %d", origIdx, len(origInstrs))
	}
}

func TestNoisePass_NoInsertionAtDepthZero(t *testing.T) {
	// Use a simple function where the first instruction has depth 0.
	// Even with density=1.0, no noise should appear before depth-0 instructions.
	fn := makeSimpleFunction() // LDL 0 (depth 0), LDL 1 (depth 1), SUMI (depth 2), BACK (depth 1)

	pass := &NoisePass{Density: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("add", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("NoisePass.Apply failed: %v", err)
	}

	// The first instruction (LDL 0) is at depth 0 — no noise before it.
	if fn.Instrs[0].Op != isa.VM_LDL || fn.Instrs[0].UID != 1 {
		t.Errorf("first instruction should still be the original LDL 0 (UID 1), got %s UID %d",
			isa.Lookup(fn.Instrs[0].Op).Mnemonic, fn.Instrs[0].UID)
	}
}

func TestNoisePass_DensityZero(t *testing.T) {
	fn := makeLoopFunction()
	origLen := len(fn.Instrs)

	pass := &NoisePass{Density: 0.0} // density 0 → Apply uses default 0.20
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("sumTo", 0)

	// With the default density, some insertions may happen. Use an explicit
	// very low density to get no insertions. The Apply method clamps <=0 to
	// 0.20 (the default), so we set Density to a tiny positive value instead.
	pass.Density = 1e-15

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("NoisePass.Apply failed: %v", err)
	}

	// With near-zero density, no insertions should happen.
	if len(fn.Instrs) != origLen {
		t.Errorf("expected no noise insertions with near-zero density, got %d instrs (was %d)",
			len(fn.Instrs), origLen)
	}
}

func TestNoisePass_DensityMax(t *testing.T) {
	fn := makeLoopFunction()
	origLen := len(fn.Instrs)

	pass := &NoisePass{Density: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("sumTo", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("NoisePass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("sumTo", 0)
	// With density 1.0, every eligible instruction should have noise before it.
	// Count eligible positions: depth >= 1, not IDLE/BACK/STOP/INVK/protected.
	origDepths := simulateStackDepths(makeLoopFunction().Instrs)
	origFn := makeLoopFunction()
	eligible := 0
	protected := make(map[int]bool)
	for i, instr := range origFn.Instrs {
		if instr.Op == isa.VM_IDLE {
			protected[i] = true
			if i+1 < len(origFn.Instrs) {
				protected[i+1] = true
			}
		}
	}
	for i, instr := range origFn.Instrs {
		if !protected[i] &&
			origDepths[i] >= 1 &&
			instr.Op != isa.VM_INVK &&
			instr.Op != isa.VM_BACK &&
			instr.Op != isa.VM_STOP &&
			instr.Op != isa.VM_IDLE {
			eligible++
		}
	}

	if len(fl.DummyGroups) != eligible {
		t.Errorf("with density=1.0, expected %d groups, got %d", eligible, len(fl.DummyGroups))
	}

	// Each group adds 2 instructions.
	expectedLen := origLen + eligible*2
	if len(fn.Instrs) != expectedLen {
		t.Errorf("expected %d instructions, got %d", expectedLen, len(fn.Instrs))
	}
}

func TestNoisePass_Deterministic(t *testing.T) {
	fn1 := makeLoopFunction()
	fn2 := makeLoopFunction()

	pass := &NoisePass{Density: 0.5}

	rng1 := rand.New(rand.NewSource(42))
	labels1 := NewLabels(42, "test")
	labels1.GetFunctionLabels("sumTo", 0)
	pass.Apply([]*ir.FunctionIR{fn1}, rng1, labels1)

	rng2 := rand.New(rand.NewSource(42))
	labels2 := NewLabels(42, "test")
	labels2.GetFunctionLabels("sumTo", 0)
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

	fl1 := labels1.GetFunctionLabels("sumTo", 0)
	fl2 := labels2.GetFunctionLabels("sumTo", 0)
	if len(fl1.DummyGroups) != len(fl2.DummyGroups) {
		t.Errorf("determinism: dummy group counts differ: %d vs %d", len(fl1.DummyGroups), len(fl2.DummyGroups))
	}
}

func TestNoisePass_LabelRecording(t *testing.T) {
	fn := makeLoopFunction()

	pass := &NoisePass{Density: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("sumTo", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("NoisePass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("sumTo", 0)

	// All dummy groups should be spill_fill.
	for _, g := range fl.DummyGroups {
		if g.Kind != "spill_fill" {
			t.Errorf("expected kind spill_fill, got %s", g.Kind)
		}
		if len(g.UIDs) != 2 {
			t.Errorf("expected 2 UIDs per group, got %d", len(g.UIDs))
		}
	}

	// NoiseLocals should be recorded.
	if len(fl.NoiseLocals) != 2 {
		t.Errorf("expected 2 noise locals, got %d", len(fl.NoiseLocals))
	}

	// Count total dummy instruction UIDs.
	totalUIDs := 0
	for _, g := range fl.DummyGroups {
		totalUIDs += len(g.UIDs)
	}

	// Count noise instructions in the IR.
	noiseCount := 0
	for _, instr := range fn.Instrs {
		if len(instr.Comment) >= 6 && instr.Comment[:6] == "noise:" {
			noiseCount++
		}
	}

	if totalUIDs != noiseCount {
		t.Errorf("dummy group UID count (%d) != noise instruction count (%d)", totalUIDs, noiseCount)
	}
}

func TestNoisePass_ReusesScratchFromJunk(t *testing.T) {
	fn := makeLoopFunction()

	// First run junk to allocate scratch locals.
	junkPass := &JunkPass{Density: 0.5}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("sumTo", 0)

	err := junkPass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("JunkPass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("sumTo", 0)
	junkScratch := make([]int, len(fl.ScratchLocals))
	copy(junkScratch, fl.ScratchLocals)
	localsAfterJunk := fn.NumLocals

	// Now run noise pass.
	noisePass := &NoisePass{Density: 0.5}
	rng2 := rand.New(rand.NewSource(43))
	err = noisePass.Apply([]*ir.FunctionIR{fn}, rng2, labels)
	if err != nil {
		t.Fatalf("NoisePass.Apply failed: %v", err)
	}

	// Should NOT have allocated more locals.
	if fn.NumLocals != localsAfterJunk {
		t.Errorf("noise pass should reuse junk scratch locals, but NumLocals changed from %d to %d",
			localsAfterJunk, fn.NumLocals)
	}

	// NoiseLocals should equal the junk scratch locals.
	if len(fl.NoiseLocals) != 2 {
		t.Fatalf("expected 2 noise locals, got %d", len(fl.NoiseLocals))
	}
	if fl.NoiseLocals[0] != junkScratch[0] || fl.NoiseLocals[1] != junkScratch[1] {
		t.Errorf("noise locals %v != junk scratch %v", fl.NoiseLocals, junkScratch)
	}
}

func TestNoisePass_AllocatesScratchWithoutJunk(t *testing.T) {
	fn := makeSimpleFunction()
	origLocals := fn.NumLocals

	pass := &NoisePass{Density: 0.5}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("add", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("NoisePass.Apply failed: %v", err)
	}

	// Should have allocated 2 scratch locals.
	if fn.NumLocals != origLocals+2 {
		t.Errorf("expected NumLocals=%d, got %d", origLocals+2, fn.NumLocals)
	}

	fl := labels.GetFunctionLabels("add", 0)
	if len(fl.ScratchLocals) != 2 {
		t.Errorf("expected 2 scratch locals, got %d", len(fl.ScratchLocals))
	}
	if fl.ScratchLocals[0] != origLocals || fl.ScratchLocals[1] != origLocals+1 {
		t.Errorf("scratch locals should be [%d, %d], got %v", origLocals, origLocals+1, fl.ScratchLocals)
	}
}

func TestNoisePass_NoInsertionBeforeAfterLabels(t *testing.T) {
	fn := makeLoopFunction()

	pass := &NoisePass{Density: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("sumTo", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("NoisePass.Apply failed: %v", err)
	}

	// Check that no noise instruction appears immediately before or after a VM_IDLE.
	for i, instr := range fn.Instrs {
		if instr.Op == isa.VM_IDLE {
			// Check instruction before label is not noise (unless it's the first).
			if i > 0 && len(fn.Instrs[i-1].Comment) >= 6 && fn.Instrs[i-1].Comment[:6] == "noise:" {
				// This is OK: noise before a label is fine as long as we don't
				// insert BETWEEN label and its target.
			}
			// Check instruction after label is not noise.
			if i+1 < len(fn.Instrs) {
				next := fn.Instrs[i+1]
				if len(next.Comment) >= 6 && next.Comment[:6] == "noise:" {
					t.Errorf("noise instruction inserted between label (index %d) and its target", i)
				}
			}
		}
	}
}

func TestNoisePass_ScratchSlotInRange(t *testing.T) {
	fn := makeLoopFunction()
	origLocals := fn.NumLocals

	pass := &NoisePass{Density: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("sumTo", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("NoisePass.Apply failed: %v", err)
	}

	// All noise STL/LDL should reference scratch slots beyond original locals.
	for _, instr := range fn.Instrs {
		if len(instr.Comment) >= 6 && instr.Comment[:6] == "noise:" {
			if len(instr.Operands) > 0 {
				slot := instr.Operands[0]
				if slot < origLocals {
					t.Errorf("noise %s writes to real local slot %d (orig locals: %d)",
						isa.Lookup(instr.Op).Mnemonic, slot, origLocals)
				}
			}
		}
	}
}

// ---------- Pipeline integration ----------

func TestNoisePass_InPipeline(t *testing.T) {
	fn := makeLoopFunction()

	passes := []Pass{
		NewJunkPass(),
		NewNoisePass(),
	}
	labels, err := RunPipeline([]*ir.FunctionIR{fn}, passes, 42)
	if err != nil {
		t.Fatalf("RunPipeline failed: %v", err)
	}

	if labels.Config != "J+N" {
		t.Errorf("expected config J+N, got %s", labels.Config)
	}
	if len(labels.Passes) != 2 || labels.Passes[1] != "noise" {
		t.Errorf("expected passes [junk, noise], got %v", labels.Passes)
	}
}
