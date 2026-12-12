package lowering

import (
	"go/ast"
	"go/parser"
	"go/token"
	"testing"

	"minivm/ir"
	"minivm/isa"
)

// parseFunc parses a Go source string and returns the first function declaration.
func parseFunc(t *testing.T, src string) (*ast.FuncDecl, *token.FileSet) {
	t.Helper()
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "test.go", "package test\n"+src, 0)
	if err != nil {
		t.Fatalf("parse error: %v", err)
	}
	for _, d := range f.Decls {
		if fn, ok := d.(*ast.FuncDecl); ok {
			return fn, fset
		}
	}
	t.Fatal("no function declaration found")
	return nil, nil
}

// --- Test: simple add function ---

func TestLowerSimpleAdd(t *testing.T) {
	fn, fset := parseFunc(t, `
func add(a, b int) int {
	return a + b
}`)

	result, err := LowerFunctionWithResolver(fn, nil, fset)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if result.Name != "add" {
		t.Errorf("expected function name 'add', got %q", result.Name)
	}
	if result.NumParams != 2 {
		t.Errorf("expected 2 params, got %d", result.NumParams)
	}
	if result.NumLocals != 2 {
		t.Errorf("expected 2 locals (params only), got %d", result.NumLocals)
	}

	// Expected instructions: LDL 0, LDL 1, SUMI, BACK 1
	expected := []isa.Op{isa.VM_LDL, isa.VM_LDL, isa.VM_SUMI, isa.VM_BACK}
	if len(result.Instrs) != len(expected) {
		t.Fatalf("expected %d instructions, got %d", len(expected), len(result.Instrs))
	}
	for i, want := range expected {
		if result.Instrs[i].Op != want {
			t.Errorf("instr[%d]: expected %v, got %v", i, want, result.Instrs[i].Op)
		}
	}

	// Check operands: LDL 0, LDL 1, SUMI (none), BACK 1
	if result.Instrs[0].Operands[0] != 0 {
		t.Errorf("LDL 0: expected operand 0, got %d", result.Instrs[0].Operands[0])
	}
	if result.Instrs[1].Operands[0] != 1 {
		t.Errorf("LDL 1: expected operand 1, got %d", result.Instrs[1].Operands[0])
	}
	if result.Instrs[3].Operands[0] != 1 {
		t.Errorf("BACK: expected operand 1 (1 return value), got %d", result.Instrs[3].Operands[0])
	}
}

// --- Test: if/else ---

func TestLowerIfElse(t *testing.T) {
	fn, fset := parseFunc(t, `
func max(a, b int) int {
	if a > b {
		return a
	} else {
		return b
	}
}`)

	result, err := LowerFunctionWithResolver(fn, nil, fset)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if result.Name != "max" {
		t.Errorf("expected function name 'max', got %q", result.Name)
	}

	// Check that we have the expected control-flow structure:
	// LDL a, LDL b, TGT, BRF, LDL a, BACK 1, GOTO, IDLE(label), LDL b, BACK 1, IDLE(label), BACK 0
	hasOp := func(op isa.Op) bool {
		for _, instr := range result.Instrs {
			if instr.Op == op {
				return true
			}
		}
		return false
	}

	if !hasOp(isa.VM_BRF) {
		t.Error("expected BRF instruction for if/else")
	}
	if !hasOp(isa.VM_GOTO) {
		t.Error("expected GOTO instruction for if/else")
	}
	if !hasOp(isa.VM_TGT) {
		t.Error("expected TGT instruction for comparison")
	}
}

// --- Test: for loop ---

func TestLowerForLoop(t *testing.T) {
	fn, fset := parseFunc(t, `
func sum(n int) int {
	s := 0
	for i := 0; i < n; i++ {
		s += i
	}
	return s
}`)

	result, err := LowerFunctionWithResolver(fn, nil, fset)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if result.Name != "sum" {
		t.Errorf("expected function name 'sum', got %q", result.Name)
	}

	// Should have 3 locals: n (param), s, i
	if result.NumLocals != 3 {
		t.Errorf("expected 3 locals, got %d", result.NumLocals)
	}

	hasOp := func(op isa.Op) bool {
		for _, instr := range result.Instrs {
			if instr.Op == op {
				return true
			}
		}
		return false
	}

	// Check for loop structure: label (IDLE), TLT, BRF, GOTO
	if !hasOp(isa.VM_IDLE) {
		t.Error("expected IDLE (label) instructions for loop")
	}
	if !hasOp(isa.VM_TLT) {
		t.Error("expected TLT instruction for loop condition")
	}
	if !hasOp(isa.VM_BRF) {
		t.Error("expected BRF instruction for loop exit")
	}
	if !hasOp(isa.VM_GOTO) {
		t.Error("expected GOTO instruction for loop back-jump")
	}

	// Check that SUMI appears (for both s += i and i++).
	sumiCount := 0
	for _, instr := range result.Instrs {
		if instr.Op == isa.VM_SUMI {
			sumiCount++
		}
	}
	if sumiCount != 2 {
		t.Errorf("expected 2 SUMI instructions (s += i and i++), got %d", sumiCount)
	}
}

// --- Test: validateParamType rejects unsupported types ---

func TestValidateParamTypeRejectsUnsupported(t *testing.T) {
	fn, fset := parseFunc(t, `func bad(s string) int { return 0 }`)
	_, err := LowerFunctionWithResolver(fn, nil, fset)
	if err == nil {
		t.Fatal("expected error for string parameter, got nil")
	}
	t.Logf("correctly rejected: %v", err)

	fn2, fset2 := parseFunc(t, `func bad2(f float64) int { return 0 }`)
	_, err2 := LowerFunctionWithResolver(fn2, nil, fset2)
	if err2 == nil {
		t.Fatal("expected error for float64 parameter, got nil")
	}
	t.Logf("correctly rejected: %v", err2)

	fn3, fset3 := parseFunc(t, `func bad3(xs []int) int { return 0 }`)
	_, err3 := LowerFunctionWithResolver(fn3, nil, fset3)
	if err3 == nil {
		t.Fatal("expected error for slice parameter, got nil")
	}
	t.Logf("correctly rejected: %v", err3)
}

// --- Test: resolveExprType for user function calls via resolver ---

type mockResolver struct {
	targets map[string]CallTarget
}

func (m *mockResolver) ResolveCall(name string) (CallTarget, bool) {
	t, ok := m.targets[name]
	return t, ok
}

func TestResolveExprTypeCallExpr(t *testing.T) {
	// Parse a helper function to use as the call target.
	helperFn, _ := parseFunc(t, `func helper(x int) int { return x }`)

	resolver := &mockResolver{
		targets: map[string]CallTarget{
			"helper": {FuncID: 0, Decl: helperFn},
		},
	}

	// Parse the caller function.
	callerFn, fset := parseFunc(t, `
func caller(a int) int {
	x := helper(a)
	return x
}`)

	result, err := LowerFunctionWithResolver(callerFn, resolver, fset)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// x should be recognized as int (from helper's return type).
	// This verifies the critical resolveExprType path for CallExpr.
	if result.NumLocals != 2 { // a (param) + x
		t.Errorf("expected 2 locals (a, x), got %d", result.NumLocals)
	}

	// Verify INVK instruction exists.
	hasInvk := false
	for _, instr := range result.Instrs {
		if instr.Op == isa.VM_INVK {
			hasInvk = true
			if instr.Operands[0] != 0 {
				t.Errorf("INVK funcID: expected 0, got %d", instr.Operands[0])
			}
			if instr.Operands[1] != 1 {
				t.Errorf("INVK argc: expected 1, got %d", instr.Operands[1])
			}
		}
	}
	if !hasInvk {
		t.Error("expected INVK instruction for function call")
	}
}

// --- Test: bool parameters and operations ---

func TestLowerBoolFunction(t *testing.T) {
	fn, fset := parseFunc(t, `
func nand(a, b bool) bool {
	return !(a && b)
}`)

	result, err := LowerFunctionWithResolver(fn, nil, fset)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// LDL 0, LDL 1, LAND, LNOT, BACK 1
	expected := []isa.Op{isa.VM_LDL, isa.VM_LDL, isa.VM_LAND, isa.VM_LNOT, isa.VM_BACK}
	if len(result.Instrs) != len(expected) {
		t.Fatalf("expected %d instructions, got %d", len(expected), len(result.Instrs))
	}
	for i, want := range expected {
		if result.Instrs[i].Op != want {
			t.Errorf("instr[%d]: expected %v, got %v", i, want, result.Instrs[i].Op)
		}
	}
}

// --- Test: var declaration with zero initialization ---

func TestLowerVarDecl(t *testing.T) {
	fn, fset := parseFunc(t, `
func f() int {
	var x int
	var b bool
	x = 42
	return x
}`)

	result, err := LowerFunctionWithResolver(fn, nil, fset)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if result.NumLocals != 2 { // x, b
		t.Errorf("expected 2 locals, got %d", result.NumLocals)
	}

	// First instructions should be zero-init: IMM(0), STL(0), IMM(false), STL(1)
	if result.Instrs[0].Op != isa.VM_IMM {
		t.Errorf("expected first instr to be IMM (zero init for int), got %v", result.Instrs[0].Op)
	}
	if result.Instrs[1].Op != isa.VM_STL {
		t.Errorf("expected second instr to be STL, got %v", result.Instrs[1].Op)
	}
}

// --- Test: constant deduplication ---

func TestConstantDedup(t *testing.T) {
	fn, fset := parseFunc(t, `
func f(x int) int {
	a := x + 1
	b := x + 1
	return a + b
}`)

	result, err := LowerFunctionWithResolver(fn, nil, fset)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// The constant 1 should appear only once in the pool.
	intOnes := 0
	for _, c := range result.Constants {
		if c.Kind == ir.Int && c.I64 == 1 {
			intOnes++
		}
	}
	if intOnes != 1 {
		t.Errorf("expected constant 1 to be interned once, got %d", intOnes)
	}
}

// --- Test: compound assignment ---

func TestLowerCompoundAssign(t *testing.T) {
	fn, fset := parseFunc(t, `
func f(x int) int {
	x += 10
	x -= 3
	x *= 2
	return x
}`)

	result, err := LowerFunctionWithResolver(fn, nil, fset)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	ops := make([]isa.Op, 0)
	for _, instr := range result.Instrs {
		ops = append(ops, instr.Op)
	}

	// Should see: LDL, IMM, SUMI, STL, LDL, IMM, DIFI, STL, LDL, IMM, PRDI, STL, LDL, BACK
	hasOp := func(op isa.Op) bool {
		for _, o := range ops {
			if o == op {
				return true
			}
		}
		return false
	}
	if !hasOp(isa.VM_SUMI) {
		t.Error("expected SUMI for +=")
	}
	if !hasOp(isa.VM_DIFI) {
		t.Error("expected DIFI for -=")
	}
	if !hasOp(isa.VM_PRDI) {
		t.Error("expected PRDI for *=")
	}
}

// --- Test: inc/dec ---

func TestLowerIncDec(t *testing.T) {
	fn, fset := parseFunc(t, `
func f() int {
	x := 0
	x++
	x++
	x--
	return x
}`)

	result, err := LowerFunctionWithResolver(fn, nil, fset)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	sumiCount := 0
	difiCount := 0
	for _, instr := range result.Instrs {
		if instr.Op == isa.VM_SUMI {
			sumiCount++
		}
		if instr.Op == isa.VM_DIFI {
			difiCount++
		}
	}
	if sumiCount != 2 {
		t.Errorf("expected 2 SUMI for x++ x++, got %d", sumiCount)
	}
	if difiCount != 1 {
		t.Errorf("expected 1 DIFI for x--, got %d", difiCount)
	}
}

// --- Test: break and continue ---

func TestLowerBreakContinue(t *testing.T) {
	fn, fset := parseFunc(t, `
func f(n int) int {
	s := 0
	for i := 0; i < n; i++ {
		if i == 3 {
			continue
		}
		if i == 7 {
			break
		}
		s += i
	}
	return s
}`)

	result, err := LowerFunctionWithResolver(fn, nil, fset)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Should have GOTO instructions for both break and continue.
	gotoCount := 0
	for _, instr := range result.Instrs {
		if instr.Op == isa.VM_GOTO {
			gotoCount++
		}
	}
	// At least 3: continue GOTO, break GOTO, loop back GOTO
	if gotoCount < 3 {
		t.Errorf("expected at least 3 GOTO instructions, got %d", gotoCount)
	}
}

// --- Test: unary negation ---

func TestLowerUnaryNeg(t *testing.T) {
	fn, fset := parseFunc(t, `
func neg(x int) int {
	return -x
}`)

	result, err := LowerFunctionWithResolver(fn, nil, fset)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// LDL 0, NEGI, BACK 1
	expected := []isa.Op{isa.VM_LDL, isa.VM_NEGI, isa.VM_BACK}
	if len(result.Instrs) != len(expected) {
		t.Fatalf("expected %d instructions, got %d", len(expected), len(result.Instrs))
	}
	for i, want := range expected {
		if result.Instrs[i].Op != want {
			t.Errorf("instr[%d]: expected %v, got %v", i, want, result.Instrs[i].Op)
		}
	}
}

// --- Test: else-if chains ---

func TestLowerElseIf(t *testing.T) {
	fn, fset := parseFunc(t, `
func classify(x int) int {
	if x > 0 {
		return 1
	} else if x < 0 {
		return -1
	} else {
		return 0
	}
}`)

	result, err := LowerFunctionWithResolver(fn, nil, fset)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Should have multiple BRF for the chained conditions.
	brfCount := 0
	for _, instr := range result.Instrs {
		if instr.Op == isa.VM_BRF {
			brfCount++
		}
	}
	if brfCount < 2 {
		t.Errorf("expected at least 2 BRF for else-if chain, got %d", brfCount)
	}
}

// --- Test: UID monotonicity ---

func TestUIDMonotonicity(t *testing.T) {
	fn, fset := parseFunc(t, `
func f(a, b int) int {
	if a > b {
		return a
	}
	return b
}`)

	result, err := LowerFunctionWithResolver(fn, nil, fset)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	for i := 1; i < len(result.Instrs); i++ {
		if result.Instrs[i].UID <= result.Instrs[i-1].UID {
			t.Errorf("UID not strictly increasing: instr[%d].UID=%d <= instr[%d].UID=%d",
				i, result.Instrs[i].UID, i-1, result.Instrs[i-1].UID)
		}
	}
}

// --- Test: countFields ---

func TestCountFields(t *testing.T) {
	// (a, b int, c bool) -> 3
	fn, _ := parseFunc(t, `func f(a, b int, c bool) {}`)
	n := countFields(fn.Type.Params)
	if n != 3 {
		t.Errorf("expected 3 params, got %d", n)
	}

	// No params -> 0
	fn2, _ := parseFunc(t, `func f() {}`)
	n2 := countFields(fn2.Type.Params)
	if n2 != 0 {
		t.Errorf("expected 0 params, got %d", n2)
	}

	// Single unnamed return -> 1
	fn3, _ := parseFunc(t, `func f() int { return 0 }`)
	n3 := countFields(fn3.Type.Results)
	if n3 != 1 {
		t.Errorf("expected 1 result, got %d", n3)
	}
}

// --- Test: blank identifier ---

func TestBlankIdentifier(t *testing.T) {
	helperFn, _ := parseFunc(t, `func helper(x int) int { return x }`)
	resolver := &mockResolver{
		targets: map[string]CallTarget{
			"helper": {FuncID: 0, Decl: helperFn},
		},
	}

	fn, fset := parseFunc(t, `
func f(x int) int {
	_ = helper(x)
	return x
}`)

	result, err := LowerFunctionWithResolver(fn, resolver, fset)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Should have a DROP for the discarded result.
	hasDrop := false
	for _, instr := range result.Instrs {
		if instr.Op == isa.VM_DROP {
			hasDrop = true
		}
	}
	if !hasDrop {
		t.Error("expected DROP instruction for blank identifier assignment")
	}
}

// --- Test: recursive call via resolver ---

func TestRecursiveCall(t *testing.T) {
	fn, fset := parseFunc(t, `
func fib(n int) int {
	if n <= 1 {
		return n
	}
	return fib(n-1) + fib(n-2)
}`)

	resolver := &mockResolver{
		targets: map[string]CallTarget{
			"fib": {FuncID: 0, Decl: fn},
		},
	}

	result, err := LowerFunctionWithResolver(fn, resolver, fset)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Should have 2 INVK instructions for the two recursive calls.
	invkCount := 0
	for _, instr := range result.Instrs {
		if instr.Op == isa.VM_INVK {
			invkCount++
		}
	}
	if invkCount != 2 {
		t.Errorf("expected 2 INVK for recursive fib, got %d", invkCount)
	}

	// The resolver should resolve the return type of fib as int.
	// This means fib(n-1) + fib(n-2) should generate SUMI.
	hasSumi := false
	for _, instr := range result.Instrs {
		if instr.Op == isa.VM_SUMI {
			hasSumi = true
		}
	}
	if !hasSumi {
		t.Error("expected SUMI for fib(n-1) + fib(n-2)")
	}
}
