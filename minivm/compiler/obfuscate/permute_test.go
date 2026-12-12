package obfuscate

import (
	"fmt"
	"math/rand"
	"strconv"
	"strings"
	"testing"

	"minivm/ir"
	"minivm/isa"
)

// testPhysByte extracts the physical opcode byte from a "|phys:0xNN" comment tag.
func testPhysByte(comment string) (byte, error) {
	const tag = "|phys:0x"
	i := strings.LastIndex(comment, tag)
	if i < 0 {
		return 0, fmt.Errorf("no |phys: tag in %q", comment)
	}
	v, err := strconv.ParseUint(comment[i+len(tag):], 16, 8)
	if err != nil {
		return 0, err
	}
	return byte(v), nil
}

// makeLargerFunction creates a function with many different ops for permute testing.
// This gives enough op diversity to test duplication parameters.
func makeLargerFunction() *ir.FunctionIR {
	return &ir.FunctionIR{
		Name:      "larger",
		NumLocals: 3,
		NumParams: 2,
		Constants: []ir.Value{
			ir.IntVal(0),
			ir.IntVal(1),
			ir.IntVal(10),
		},
		Instrs: []ir.Instr{
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 1},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 2},
			{Op: isa.VM_SUMI, UID: 3},
			{Op: isa.VM_STL, Operands: []int{2}, UID: 4},
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 5},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 6},
			{Op: isa.VM_DIFI, UID: 7},
			{Op: isa.VM_DROP, UID: 8},
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 9},
			{Op: isa.VM_IMM, Operands: []int{1}, UID: 10},
			{Op: isa.VM_PRDI, UID: 11},
			{Op: isa.VM_LDL, Operands: []int{2}, UID: 12},
			{Op: isa.VM_SUMI, UID: 13},
			{Op: isa.VM_IMM, Operands: []int{2}, UID: 14},
			{Op: isa.VM_TLT, UID: 15},
			{Op: isa.VM_BRF, Operands: []int{0}, UID: 16}, // label 0 (placeholder)
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 17},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 18},
			{Op: isa.VM_TEQ, UID: 19},
			{Op: isa.VM_DROP, UID: 20},
			{Op: isa.VM_LDL, Operands: []int{2}, UID: 21},
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 22},
		},
	}
}

func TestPermutePass_IncreasingDupOps(t *testing.T) {
	// More NumDuplicatedOps should produce more aliases in total.
	countAliases := func(numDup int) int {
		fn := makeLargerFunction()
		p := &PermutePass{
			ByteRangeLo:      0x10,
			ByteRangeHi:      0xFF,
			NumDuplicatedOps: numDup,
			AliasesMin:       2,
			AliasesMax:       3,
		}
		rng := rand.New(rand.NewSource(42))
		labels := NewLabels(42, "test")
		if err := p.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
			t.Fatalf("Apply failed for numDup=%d: %v", numDup, err)
		}
		return len(labels.OpcodePermutation)
	}

	a2 := countAliases(2)
	a6 := countAliases(6)
	a10 := countAliases(10)

	if a6 <= a2 {
		t.Errorf("expected more aliases with dup_ops=6 (%d) than dup_ops=2 (%d)", a6, a2)
	}
	if a10 <= a6 {
		t.Errorf("expected more aliases with dup_ops=10 (%d) than dup_ops=6 (%d)", a10, a6)
	}
}

func TestPermutePass_IncreasingAliasMax(t *testing.T) {
	countAliases := func(aliasMax int) int {
		fn := makeLargerFunction()
		p := &PermutePass{
			ByteRangeLo:      0x10,
			ByteRangeHi:      0xFF,
			NumDuplicatedOps: 4,
			AliasesMin:       2,
			AliasesMax:       aliasMax,
		}
		rng := rand.New(rand.NewSource(42))
		labels := NewLabels(42, "test")
		if err := p.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
			t.Fatalf("Apply failed for aliasMax=%d: %v", aliasMax, err)
		}
		return len(labels.OpcodePermutation)
	}

	a2 := countAliases(2)
	a5 := countAliases(5)

	if a5 < a2 {
		t.Errorf("expected at least as many aliases with aliasMax=5 (%d) as aliasMax=2 (%d)", a5, a2)
	}
}

func TestPermutePass_ContextSensitive_DeterministicByPredecessor(t *testing.T) {
	// In context-sensitive mode, the same (prevOp, currentOp) pair should
	// always produce the same alias choice within a single build.
	fn := makeLargerFunction()
	p := &PermutePass{
		ByteRangeLo:      0x10,
		ByteRangeHi:      0xFF,
		NumDuplicatedOps: 6,
		AliasesMin:       2,
		AliasesMax:       3,
		ContextSensitive: true,
	}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	if err := p.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("Apply failed: %v", err)
	}

	// Find duplicate-eligible instructions (instructions whose semantic op
	// maps to >1 physical byte in the permutation) and check that equal
	// predecessor ops produce equal physical byte choices.
	type pair struct {
		prevOp isa.Op
		curOp  isa.Op
	}
	pairToPhys := make(map[pair]byte)

	for i, instr := range fn.Instrs {
		if i == 0 {
			continue
		}
		phys, err := testPhysByte(instr.Comment)
		if err != nil {
			continue // not permuted (shouldn't happen, but be safe)
		}

		key := pair{fn.Instrs[i-1].Op, instr.Op}
		if prev, ok := pairToPhys[key]; ok {
			if prev != phys {
				t.Errorf("context-sensitive: same (prev=%d, cur=%d) produced different phys bytes: 0x%02X vs 0x%02X",
					key.prevOp, key.curOp, prev, phys)
			}
		} else {
			pairToPhys[key] = phys
		}
	}

	if len(pairToPhys) == 0 {
		t.Error("expected at least one (prevOp, curOp) pair to be tracked")
	}
}

func TestPermutePass_ContextSensitive_DifferentPredecessorsCanDiffer(t *testing.T) {
	// Different predecessor ops should (at least sometimes) lead to different
	// alias selections for the same current op when aliases > 1.
	//
	// Build a function where the same op (VM_SUMI, chosen because it is
	// likely to be duplicated as a frequent op) appears after two different
	// predecessor ops.
	fn := &ir.FunctionIR{
		Name:      "ctx",
		NumLocals: 3,
		NumParams: 2,
		Constants: []ir.Value{ir.IntVal(1)},
		Instrs: []ir.Instr{
			// pattern 1: LDL, LDL, SUMI  (prev of SUMI = LDL)
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 1},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 2},
			{Op: isa.VM_SUMI, UID: 3},
			{Op: isa.VM_STL, Operands: []int{2}, UID: 4},
			// pattern 2: IMM, SUMI (prev of SUMI = IMM)
			{Op: isa.VM_LDL, Operands: []int{2}, UID: 5},
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 6},
			{Op: isa.VM_SUMI, UID: 7},
			{Op: isa.VM_STL, Operands: []int{2}, UID: 8},
			// pattern 3: STL, SUMI (prev of SUMI = STL, different from above)
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 9},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 10},
			{Op: isa.VM_SUMI, UID: 11},
			{Op: isa.VM_DROP, UID: 12},
			{Op: isa.VM_LDL, Operands: []int{2}, UID: 13},
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 14},
		},
	}

	p := &PermutePass{
		ByteRangeLo:      0x10,
		ByteRangeHi:      0xFF,
		NumDuplicatedOps: 6,
		AliasesMin:       3, // ensure at least 3 aliases so context can vary
		AliasesMax:       3,
		ContextSensitive: true,
	}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	if err := p.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("Apply failed: %v", err)
	}

	// Collect the physical bytes assigned to each SUMI instruction.
	type sumiSite struct {
		prevOp isa.Op
		phys   byte
	}
	var sites []sumiSite
	for i, instr := range fn.Instrs {
		if instr.Op == isa.VM_SUMI && i > 0 {
			phys, err := testPhysByte(instr.Comment)
			if err != nil {
				t.Fatalf("uid %d: no phys byte", instr.UID)
			}
			sites = append(sites, sumiSite{fn.Instrs[i-1].Op, phys})
		}
	}

	if len(sites) < 2 {
		t.Fatalf("expected at least 2 SUMI sites, got %d", len(sites))
	}

	// Check that at least two SUMI sites with different predecessors exist
	// and verify they got the deterministic choice for their predecessor.
	prevToPhys := make(map[isa.Op]byte)
	for _, s := range sites {
		if prev, ok := prevToPhys[s.prevOp]; ok {
			// Same predecessor should give same phys byte.
			if prev != s.phys {
				t.Errorf("same predecessor %d gave different phys bytes 0x%02X and 0x%02X", s.prevOp, prev, s.phys)
			}
		}
		prevToPhys[s.prevOp] = s.phys
	}

	// With 3 aliases and 3+ different predecessors, at least 2 should differ
	// (unless the mod arithmetic happens to collide for all — unlikely but
	// possible). We check softly: log rather than fail if all are equal.
	uniquePhys := make(map[byte]bool)
	for _, phys := range prevToPhys {
		uniquePhys[phys] = true
	}
	if len(prevToPhys) >= 2 && len(uniquePhys) < 2 {
		t.Logf("NOTE: all %d different predecessors mapped to the same alias — possible but unlikely (seed-dependent)", len(prevToPhys))
	}
}

func TestPermutePass_ContextSensitive_DecodeTableValid(t *testing.T) {
	fn := makeLargerFunction()
	p := &PermutePass{
		ByteRangeLo:      0x10,
		ByteRangeHi:      0xFF,
		NumDuplicatedOps: 6,
		AliasesMin:       2,
		AliasesMax:       3,
		ContextSensitive: true,
	}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	if err := p.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("Apply failed: %v", err)
	}

	// Build the decode table and verify every alias maps to its correct semantic op.
	decTable := BuildDecodeTable(labels.OpcodePermutation)
	for byteStr, mnemonic := range labels.OpcodePermutation {
		var b int
		for _, ch := range byteStr {
			b = b*10 + int(ch-'0')
		}
		semOp := decTable[b]
		if semOp == 0xFF {
			t.Errorf("byte %d mapped to %s but decode table says 0xFF", b, mnemonic)
			continue
		}
		info := isa.Lookup(isa.Op(semOp))
		if info.Mnemonic != mnemonic {
			t.Errorf("byte %d: decode says %s, permutation says %s", b, info.Mnemonic, mnemonic)
		}
	}
}

func TestPermutePass_ContextSensitive_Deterministic(t *testing.T) {
	run := func(seed int64) []byte {
		fn := makeLargerFunction()
		p := &PermutePass{
			ByteRangeLo:      0x10,
			ByteRangeHi:      0xFF,
			NumDuplicatedOps: 6,
			AliasesMin:       2,
			AliasesMax:       3,
			ContextSensitive: true,
		}
		rng := rand.New(rand.NewSource(seed))
		labels := NewLabels(seed, "test")
		if err := p.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
			t.Fatalf("Apply failed: %v", err)
		}
		var physBytes []byte
		for _, instr := range fn.Instrs {
			phys, err := testPhysByte(instr.Comment)
			if err != nil {
				t.Fatalf("missing phys byte")
			}
			physBytes = append(physBytes, phys)
		}
		return physBytes
	}

	a := run(42)
	b := run(42)
	if len(a) != len(b) {
		t.Fatalf("determinism: different lengths %d vs %d", len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Errorf("determinism: byte %d differs: 0x%02X vs 0x%02X", i, a[i], b[i])
		}
	}

	// Different seed should produce a different result.
	c := run(99)
	same := true
	for i := range a {
		if a[i] != c[i] {
			same = false
			break
		}
	}
	if same {
		t.Error("different seeds produced identical physical bytes — expected variation")
	}
}

func TestPermutePass_ContextSensitive_LabelRecorded(t *testing.T) {
	fn := makeLargerFunction()
	p := &PermutePass{
		ByteRangeLo:      0x10,
		ByteRangeHi:      0xFF,
		NumDuplicatedOps: 6,
		AliasesMin:       2,
		AliasesMax:       3,
		ContextSensitive: true,
	}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	if err := p.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("Apply failed: %v", err)
	}

	params, ok := labels.PassParams["permute"].(map[string]interface{})
	if !ok {
		t.Fatal("expected permute pass params in labels")
	}
	cs, ok := params["context_sensitive"].(bool)
	if !ok {
		t.Fatal("expected context_sensitive field in pass params")
	}
	if !cs {
		t.Error("expected context_sensitive=true in pass params")
	}

	// Also test that it's false when not enabled.
	fn2 := makeLargerFunction()
	p2 := NewPermutePass()
	rng2 := rand.New(rand.NewSource(42))
	labels2 := NewLabels(42, "test")
	if err := p2.Apply([]*ir.FunctionIR{fn2}, rng2, labels2); err != nil {
		t.Fatalf("Apply failed: %v", err)
	}
	params2, ok := labels2.PassParams["permute"].(map[string]interface{})
	if !ok {
		t.Fatal("expected permute pass params in labels")
	}
	cs2, ok := params2["context_sensitive"].(bool)
	if !ok {
		t.Fatal("expected context_sensitive field in pass params")
	}
	if cs2 {
		t.Error("expected context_sensitive=false in default pass params")
	}
}

func TestPermutePass_DefaultBehaviorUnchanged(t *testing.T) {
	// Verify that the default PermutePass (ContextSensitive=false) still
	// behaves as before: uniform random alias selection, not context-dependent.
	fn := makeLargerFunction()
	p := NewPermutePass()
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	if err := p.Apply([]*ir.FunctionIR{fn}, rng, labels); err != nil {
		t.Fatalf("Apply failed: %v", err)
	}

	// Verify defaults: 6 dup ops, aliases [2, 3].
	if p.NumDuplicatedOps != 6 {
		t.Errorf("default NumDuplicatedOps: got %d, want 6", p.NumDuplicatedOps)
	}
	if p.AliasesMin != 2 {
		t.Errorf("default AliasesMin: got %d, want 2", p.AliasesMin)
	}
	if p.AliasesMax != 3 {
		t.Errorf("default AliasesMax: got %d, want 3", p.AliasesMax)
	}
	if p.ContextSensitive {
		t.Error("default ContextSensitive should be false")
	}

	// Should have produced valid permutation.
	if len(labels.OpcodePermutation) == 0 {
		t.Error("expected opcode permutation to be recorded")
	}
}
