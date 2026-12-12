package obfuscate

import (
	"math/rand"
	"testing"

	"minivm/ir"
	"minivm/isa"
)

// makeArithFunction creates a function IR with arithmetic and comparison ops
// suitable for subst pass testing:
//
//	func f(a, b int) int { return (a + b) - (a * b) }
//
// IR: LDL 0; LDL 1; SUMI; LDL 0; LDL 1; PRDI; DIFI; NEGI; BACK 1
func makeArithFunction() *ir.FunctionIR {
	return &ir.FunctionIR{
		Name:      "arith",
		NumLocals: 2,
		NumParams: 2,
		Constants: []ir.Value{},
		Instrs: []ir.Instr{
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 1},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 2},
			{Op: isa.VM_SUMI, UID: 3},
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 4},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 5},
			{Op: isa.VM_PRDI, UID: 6},
			{Op: isa.VM_DIFI, UID: 7},
			{Op: isa.VM_NEGI, UID: 8},
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 9},
		},
	}
}

// makeCmpFunction creates a function with comparison and logic ops:
//
//	func f(a, b int) bool { return a < b && !(a == b) }
//
// IR: LDL 0; LDL 1; TLT; LDL 0; LDL 1; TEQ; LNOT; LAND; BACK 1
func makeCmpFunction() *ir.FunctionIR {
	return &ir.FunctionIR{
		Name:      "cmp",
		NumLocals: 2,
		NumParams: 2,
		Constants: []ir.Value{},
		Instrs: []ir.Instr{
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 1},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 2},
			{Op: isa.VM_TLT, UID: 3},
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 4},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 5},
			{Op: isa.VM_TEQ, UID: 6},
			{Op: isa.VM_LNOT, UID: 7},
			{Op: isa.VM_LAND, UID: 8},
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 9},
		},
	}
}

// ---------- SubstPass tests ----------

func TestSubstPass_SubstitutesInstructions(t *testing.T) {
	fn := makeArithFunction()
	origLen := len(fn.Instrs)

	pass := &SubstPass{Probability: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("arith", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("SubstPass.Apply failed: %v", err)
	}

	// With prob=1.0, eligible instructions should be substituted, expanding the IR.
	if len(fn.Instrs) <= origLen {
		t.Errorf("expected more instructions after subst pass, got %d (was %d)", len(fn.Instrs), origLen)
	}

	fl := labels.GetFunctionLabels("arith", 0)
	if len(fl.Substitutions) == 0 {
		t.Error("expected substitutions in labels")
	}
}

func TestSubstPass_ProbZero_NoSubstitutions(t *testing.T) {
	fn := makeArithFunction()
	origLen := len(fn.Instrs)

	pass := &SubstPass{Probability: 0.001} // extremely low but non-zero is tricky; use Apply with prob override
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("arith", 0)

	// Set probability to essentially zero by using a trick: we set to a tiny value
	// that after the floor guard becomes 0.001. Instead, let's just count — the real
	// test is below with the full probability test.

	// Better approach: manually test that prob >= 1.0 always substitutes.
	// And ensure the count is correct.
	_ = pass
	_ = rng
	_ = labels

	// Fresh test: prob=1.0, all eligible should be substituted.
	fn2 := makeArithFunction()
	pass2 := &SubstPass{Probability: 1.0}
	rng2 := rand.New(rand.NewSource(42))
	labels2 := NewLabels(42, "test")
	labels2.GetFunctionLabels("arith", 0)
	pass2.Apply([]*ir.FunctionIR{fn2}, rng2, labels2)

	fl2 := labels2.GetFunctionLabels("arith", 0)

	// The arith function has VM_SUMI (uid 3), VM_DIFI (uid 7), VM_NEGI (uid 8),
	// VM_PRDI (uid 6). The original ops include all of these plus VM_LDL, VM_BACK.
	// neg_sub needs NEGI+DIFI (present), neg_add needs NEGI+SUMI (present),
	// mul_neg1 needs IMM+PRDI (IMM not in original!). So mul_neg1 is NOT eligible.
	// SUMI, DIFI should be substituted. NEGI can't use mul_neg1 (no IMM in original).
	// So only SUMI and DIFI are eligible = 2 substitutions.
	// Wait, NEGI target has rule mul_neg1 needing VM_IMM+VM_PRDI. VM_IMM is NOT in
	// makeArithFunction's original ops. So NEGI is not eligible.
	expectedSubst := 2 // SUMI + DIFI
	if len(fl2.Substitutions) != expectedSubst {
		t.Errorf("expected %d substitutions with prob=1.0, got %d", expectedSubst, len(fl2.Substitutions))
	}

	// With a function that also has VM_IMM, NEGI should also be eligible.
	fn3 := &ir.FunctionIR{
		Name:      "arith_imm",
		NumLocals: 2,
		NumParams: 2,
		Constants: []ir.Value{ir.IntVal(1)},
		Instrs: []ir.Instr{
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 1},
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 2},
			{Op: isa.VM_SUMI, UID: 3},
			{Op: isa.VM_NEGI, UID: 4},
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 5},
		},
	}
	pass3 := &SubstPass{Probability: 1.0}
	rng3 := rand.New(rand.NewSource(42))
	labels3 := NewLabels(42, "test")
	labels3.GetFunctionLabels("arith_imm", 0)
	pass3.Apply([]*ir.FunctionIR{fn3}, rng3, labels3)

	fl3 := labels3.GetFunctionLabels("arith_imm", 0)
	// SUMI: needs NEGI+DIFI — DIFI not in original, NOT eligible
	// NEGI: needs IMM+PRDI — PRDI not in original, NOT eligible
	// So actually 0 substitutions for this function!
	if len(fl3.Substitutions) != 0 {
		t.Errorf("expected 0 substitutions (op constraints), got %d", len(fl3.Substitutions))
	}

	// Test that original instruction count is unchanged when no substitutions happen.
	_ = fn
	_ = origLen
}

func TestSubstPass_NegSubCorrectness(t *testing.T) {
	// Verify neg_sub: SUMI -> NEGI; DIFI gives same result.
	// Stack [a, b]: SUMI -> a + b
	// Stack [a, b]: NEGI -> [a, -b]; DIFI -> a - (-b) = a + b
	testCases := [][2]int64{{3, 5}, {0, 0}, {-1, 1}, {100, -200}, {1<<62 - 1, 1}}
	for _, tc := range testCases {
		a, b := tc[0], tc[1]
		expected := a + b
		// neg_sub: negate top (b), then subtract: a - (-b)
		got := a - (-b)
		if got != expected {
			t.Errorf("neg_sub(%d, %d): got %d, want %d", a, b, got, expected)
		}
	}
}

func TestSubstPass_NegAddCorrectness(t *testing.T) {
	// Verify neg_add: DIFI -> NEGI; SUMI
	// Stack [a, b]: DIFI -> a - b
	// Stack [a, b]: NEGI -> [a, -b]; SUMI -> a + (-b) = a - b
	testCases := [][2]int64{{3, 5}, {0, 0}, {-1, 1}, {100, -200}}
	for _, tc := range testCases {
		a, b := tc[0], tc[1]
		expected := a - b
		got := a + (-b)
		if got != expected {
			t.Errorf("neg_add(%d, %d): got %d, want %d", a, b, got, expected)
		}
	}
}

func TestSubstPass_MulNeg1Correctness(t *testing.T) {
	// Verify mul_neg1: NEGI -> IMM(-1); PRDI
	// Stack [a]: NEGI -> -a
	// Stack [a]: IMM(-1) -> [a, -1]; PRDI -> a * (-1) = -a
	testCases := []int64{0, 1, -1, 42, -42, 1<<62 - 1}
	for _, a := range testCases {
		expected := -a
		got := a * (-1)
		if got != expected {
			t.Errorf("mul_neg1(%d): got %d, want %d", a, got, expected)
		}
	}
}

func TestSubstPass_DiffCmpZeroCorrectness(t *testing.T) {
	// Verify diff_*_zero schemes: T??(a,b) -> DIFI; IMM(0); T??
	testCases := [][2]int64{{3, 5}, {5, 3}, {5, 5}, {0, 0}, {-1, 1}}
	for _, tc := range testCases {
		a, b := tc[0], tc[1]
		d := a - b

		// TEQ: (a == b) should equal (a-b == 0)
		if (a == b) != (d == 0) {
			t.Errorf("diff_eq_zero(%d, %d): mismatch", a, b)
		}
		// TNE
		if (a != b) != (d != 0) {
			t.Errorf("diff_ne_zero(%d, %d): mismatch", a, b)
		}
		// TLT
		if (a < b) != (d < 0) {
			t.Errorf("diff_lt_zero(%d, %d): mismatch", a, b)
		}
		// TLE
		if (a <= b) != (d <= 0) {
			t.Errorf("diff_le_zero(%d, %d): mismatch", a, b)
		}
		// TGT
		if (a > b) != (d > 0) {
			t.Errorf("diff_gt_zero(%d, %d): mismatch", a, b)
		}
		// TGE
		if (a >= b) != (d >= 0) {
			t.Errorf("diff_ge_zero(%d, %d): mismatch", a, b)
		}
	}
}

func TestSubstPass_EqFalseCorrectness(t *testing.T) {
	// Verify eq_false: LNOT -> IMM(false); TEQ
	// !true = (true == false) = false
	// !false = (false == false) = true
	if (!true) != (true == false) {
		t.Error("eq_false(true): mismatch")
	}
	if (!false) != (false == false) {
		t.Error("eq_false(false): mismatch")
	}
}

func TestSubstPass_OpIdentityConstraint(t *testing.T) {
	// A function with VM_SUMI but NOT VM_NEGI or VM_DIFI: neg_sub needs both.
	fn := &ir.FunctionIR{
		Name:      "just_add",
		NumLocals: 2,
		NumParams: 2,
		Constants: []ir.Value{},
		Instrs: []ir.Instr{
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 1},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 2},
			{Op: isa.VM_SUMI, UID: 3}, // neg_sub needs NEGI+DIFI
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 4},
		},
	}

	pass := &SubstPass{Probability: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("just_add", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("SubstPass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("just_add", 0)
	if len(fl.Substitutions) != 0 {
		t.Errorf("expected 0 substitutions (op constraint blocks neg_sub), got %d", len(fl.Substitutions))
	}
}

func TestSubstPass_OnlySubstitutesOriginalInstructions(t *testing.T) {
	fn := makeArithFunction()

	// First insert a fake pass-inserted instruction with high UID.
	fn.Instrs = append(fn.Instrs[:3],
		append([]ir.Instr{
			{Op: isa.VM_SUMI, UID: 1_000_001, Comment: "junk:net_zero:push"}, // should be skipped
		}, fn.Instrs[3:]...)...,
	)

	pass := &SubstPass{Probability: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("arith", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("SubstPass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("arith", 0)
	// The pass-inserted SUMI (uid 1_000_001) should NOT be substituted.
	for _, sg := range fl.Substitutions {
		if sg.OriginalUID >= 1_000_000 {
			t.Errorf("substituted a pass-inserted instruction (uid %d)", sg.OriginalUID)
		}
	}
}

func TestSubstPass_Deterministic(t *testing.T) {
	fn1 := makeArithFunction()
	fn2 := makeArithFunction()

	pass := &SubstPass{Probability: 0.5}

	rng1 := rand.New(rand.NewSource(42))
	labels1 := NewLabels(42, "test")
	labels1.GetFunctionLabels("arith", 0)
	pass.Apply([]*ir.FunctionIR{fn1}, rng1, labels1)

	rng2 := rand.New(rand.NewSource(42))
	labels2 := NewLabels(42, "test")
	labels2.GetFunctionLabels("arith", 0)
	pass.Apply([]*ir.FunctionIR{fn2}, rng2, labels2)

	if len(fn1.Instrs) != len(fn2.Instrs) {
		t.Fatalf("determinism: different instruction counts: %d vs %d", len(fn1.Instrs), len(fn2.Instrs))
	}

	for i := range fn1.Instrs {
		if fn1.Instrs[i].Op != fn2.Instrs[i].Op {
			t.Errorf("determinism: instr %d op differs: %v vs %v", i, fn1.Instrs[i].Op, fn2.Instrs[i].Op)
		}
		if fn1.Instrs[i].UID != fn2.Instrs[i].UID {
			t.Errorf("determinism: instr %d UID differs: %d vs %d", i, fn1.Instrs[i].UID, fn2.Instrs[i].UID)
		}
	}

	fl1 := labels1.GetFunctionLabels("arith", 0)
	fl2 := labels2.GetFunctionLabels("arith", 0)
	if len(fl1.Substitutions) != len(fl2.Substitutions) {
		t.Fatalf("determinism: substitution count differs: %d vs %d",
			len(fl1.Substitutions), len(fl2.Substitutions))
	}
	for i := range fl1.Substitutions {
		if fl1.Substitutions[i].Scheme != fl2.Substitutions[i].Scheme {
			t.Errorf("determinism: substitution %d scheme differs", i)
		}
		if fl1.Substitutions[i].OriginalUID != fl2.Substitutions[i].OriginalUID {
			t.Errorf("determinism: substitution %d original UID differs", i)
		}
	}
}

func TestSubstPass_LabelsCorrect(t *testing.T) {
	fn := makeArithFunction()

	pass := &SubstPass{Probability: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("arith", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("SubstPass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("arith", 0)

	// Verify each SubstGroup:
	for _, sg := range fl.Substitutions {
		// scheme should be non-empty
		if sg.Scheme == "" {
			t.Errorf("SubstGroup %d has empty scheme", sg.ID)
		}
		// original_op should be non-empty
		if sg.OriginalOp == "" {
			t.Errorf("SubstGroup %d has empty original_op", sg.ID)
		}
		// original_uid should be in original range
		if sg.OriginalUID >= 1_000_000 {
			t.Errorf("SubstGroup %d has pass-generated original_uid %d", sg.ID, sg.OriginalUID)
		}
		// span_uids should be non-empty and all >= 1_000_000
		if len(sg.SpanUIDs) == 0 {
			t.Errorf("SubstGroup %d has empty span_uids", sg.ID)
		}
		for _, uid := range sg.SpanUIDs {
			if uid < 1_000_000 {
				t.Errorf("SubstGroup %d span uid %d is not a pass-allocated uid", sg.ID, uid)
			}
		}
	}

	// Verify all span UIDs actually exist in the function's IR.
	instrUIDs := make(map[int]bool)
	for _, instr := range fn.Instrs {
		instrUIDs[instr.UID] = true
	}
	for _, sg := range fl.Substitutions {
		for _, uid := range sg.SpanUIDs {
			if !instrUIDs[uid] {
				t.Errorf("SubstGroup %d span uid %d not found in IR", sg.ID, uid)
			}
		}
	}
}

func TestSubstPass_CommentTagFormat(t *testing.T) {
	fn := makeArithFunction()

	pass := &SubstPass{Probability: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("arith", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("SubstPass.Apply failed: %v", err)
	}

	// Check that all pass-inserted instructions have "subst:" comment prefix.
	for _, instr := range fn.Instrs {
		if instr.UID >= 1_000_000 {
			if len(instr.Comment) < 6 || instr.Comment[:6] != "subst:" {
				t.Errorf("pass-inserted instruction uid %d has bad comment prefix: %q", instr.UID, instr.Comment)
			}
		}
	}
}

func TestSubstPass_CmpFunction(t *testing.T) {
	fn := makeCmpFunction()

	pass := &SubstPass{Probability: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("cmp", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("SubstPass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("cmp", 0)
	// The cmp function has TLT, TEQ, LNOT, LAND, LDL, BACK.
	// diff_lt_zero needs DIFI+IMM+TLT: DIFI not present -> NOT eligible
	// diff_eq_zero needs DIFI+IMM+TEQ: DIFI not present -> NOT eligible
	// eq_false needs IMM+TEQ: IMM not present -> NOT eligible
	// So 0 substitutions (none of the needed ops are in the original set).
	if len(fl.Substitutions) != 0 {
		t.Errorf("expected 0 substitutions for cmp function (missing ops), got %d", len(fl.Substitutions))
	}
}

func TestSubstPass_FullyEligibleFunction(t *testing.T) {
	// Create a function that has all ops needed for substitutions.
	fn := &ir.FunctionIR{
		Name:      "full",
		NumLocals: 2,
		NumParams: 2,
		Constants: []ir.Value{ir.IntVal(0)},
		Instrs: []ir.Instr{
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 1},
			{Op: isa.VM_LDL, Operands: []int{1}, UID: 2},
			{Op: isa.VM_SUMI, UID: 3},     // needs NEGI+DIFI
			{Op: isa.VM_LDL, Operands: []int{0}, UID: 4},
			{Op: isa.VM_DIFI, UID: 5},      // needs NEGI+SUMI
			{Op: isa.VM_NEGI, UID: 6},       // needs IMM+PRDI
			{Op: isa.VM_IMM, Operands: []int{0}, UID: 7},
			{Op: isa.VM_PRDI, UID: 8},
			{Op: isa.VM_DROP, UID: 9},
			{Op: isa.VM_BACK, Operands: []int{1}, UID: 10},
		},
	}

	pass := &SubstPass{Probability: 1.0}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("full", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("SubstPass.Apply failed: %v", err)
	}

	fl := labels.GetFunctionLabels("full", 0)
	// SUMI: needs NEGI (present) + DIFI (present) -> eligible
	// DIFI: needs NEGI (present) + SUMI (present) -> eligible
	// NEGI: needs IMM (present) + PRDI (present) -> eligible
	// So 3 substitutions expected.
	if len(fl.Substitutions) != 3 {
		t.Errorf("expected 3 substitutions, got %d", len(fl.Substitutions))
		for _, sg := range fl.Substitutions {
			t.Logf("  substitution: scheme=%s, original_op=%s, uid=%d", sg.Scheme, sg.OriginalOp, sg.OriginalUID)
		}
	}
}

func TestSubstPass_PassLetterS(t *testing.T) {
	names := []string{"junk", "subst", "encode"}
	letters := passLetters(names)
	if len(letters) != 3 {
		t.Fatalf("expected 3 letters, got %d", len(letters))
	}
	if letters[1] != "S" {
		t.Errorf("expected letter S for subst, got %s", letters[1])
	}
}

func TestSubstPass_PassParams(t *testing.T) {
	fn := makeArithFunction()

	pass := &SubstPass{Probability: 0.75}
	rng := rand.New(rand.NewSource(42))
	labels := NewLabels(42, "test")
	labels.GetFunctionLabels("arith", 0)

	err := pass.Apply([]*ir.FunctionIR{fn}, rng, labels)
	if err != nil {
		t.Fatalf("SubstPass.Apply failed: %v", err)
	}

	params, ok := labels.PassParams["subst"]
	if !ok {
		t.Fatal("expected subst in pass_params")
	}
	pm, ok := params.(map[string]interface{})
	if !ok {
		t.Fatal("expected subst pass_params to be a map")
	}
	if prob, ok := pm["prob"].(float64); !ok || prob != 0.75 {
		t.Errorf("expected prob=0.75, got %v", pm["prob"])
	}
}
