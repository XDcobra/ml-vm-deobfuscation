package pipeline

import (
	"testing"

	"minivm/runtime"
)

// helper: compile source, register module, call function, return result.
func compileAndRun(t *testing.T, src, funcName string, args ...interface{}) interface{} {
	t.Helper()
	result, err := CompileSource(src, "test", Options{})
	if err != nil {
		t.Fatalf("CompileSource: %v", err)
	}
	mod, err := runtime.RegisterModule(result.Module.Blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	val, err := runtime.Call(mod, funcName, args...)
	if err != nil {
		t.Fatalf("Call %s: %v", funcName, err)
	}
	return val
}

// --- Test: simple add ---

func TestPipelineAdd(t *testing.T) {
	src := `package test

//mini:protect
func add(a, b int) int {
	return a + b
}
`
	got := compileAndRun(t, src, "add", 3, 5)
	if got != int64(8) {
		t.Errorf("add(3, 5) = %v, want 8", got)
	}
}

// --- Test: GCD (Euclidean algorithm with recursion) ---

func TestPipelineGCD(t *testing.T) {
	src := `package test

//mini:protect
func gcd(a, b int) int {
	for b != 0 {
		t := b
		b = a % b
		a = t
	}
	return a
}
`
	cases := []struct {
		a, b int
		want int64
	}{
		{12, 8, 4},
		{100, 75, 25},
		{17, 13, 1},
		{0, 5, 5},
		{48, 36, 12},
	}
	result, err := CompileSource(src, "test", Options{})
	if err != nil {
		t.Fatalf("CompileSource: %v", err)
	}
	mod, err := runtime.RegisterModule(result.Module.Blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	for _, tc := range cases {
		val, err := runtime.Call(mod, "gcd", tc.a, tc.b)
		if err != nil {
			t.Errorf("gcd(%d, %d) error: %v", tc.a, tc.b, err)
			continue
		}
		if val != tc.want {
			t.Errorf("gcd(%d, %d) = %v, want %d", tc.a, tc.b, val, tc.want)
		}
	}
}

// --- Test: Factorial (iterative) ---

func TestPipelineFactorial(t *testing.T) {
	src := `package test

//mini:protect
func factorial(n int) int {
	result := 1
	for i := 2; i <= n; i++ {
		result = result * i
	}
	return result
}
`
	cases := []struct {
		n    int
		want int64
	}{
		{0, 1},
		{1, 1},
		{5, 120},
		{10, 3628800},
	}
	result, err := CompileSource(src, "test", Options{})
	if err != nil {
		t.Fatalf("CompileSource: %v", err)
	}
	mod, err := runtime.RegisterModule(result.Module.Blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	for _, tc := range cases {
		val, err := runtime.Call(mod, "factorial", tc.n)
		if err != nil {
			t.Errorf("factorial(%d) error: %v", tc.n, err)
			continue
		}
		if val != tc.want {
			t.Errorf("factorial(%d) = %v, want %d", tc.n, val, tc.want)
		}
	}
}

// --- Test: Fibonacci (recursive, needs call resolver) ---

func TestPipelineFibonacciRecursive(t *testing.T) {
	src := `package test

//mini:protect
func fib(n int) int {
	if n <= 1 {
		return n
	}
	return fib(n-1) + fib(n-2)
}
`
	cases := []struct {
		n    int
		want int64
	}{
		{0, 0},
		{1, 1},
		{2, 1},
		{5, 5},
		{10, 55},
	}
	result, err := CompileSource(src, "test", Options{})
	if err != nil {
		t.Fatalf("CompileSource: %v", err)
	}
	mod, err := runtime.RegisterModule(result.Module.Blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	for _, tc := range cases {
		val, err := runtime.Call(mod, "fib", tc.n)
		if err != nil {
			t.Errorf("fib(%d) error: %v", tc.n, err)
			continue
		}
		if val != tc.want {
			t.Errorf("fib(%d) = %v, want %d", tc.n, val, tc.want)
		}
	}
}

// --- Test: multiple functions in one module ---

func TestPipelineMultipleFunctions(t *testing.T) {
	src := `package test

//mini:protect
func double(x int) int {
	return x + x
}

//mini:protect
func square(x int) int {
	return x * x
}
`
	result, err := CompileSource(src, "test", Options{})
	if err != nil {
		t.Fatalf("CompileSource: %v", err)
	}
	if len(result.Functions) != 2 {
		t.Fatalf("expected 2 compiled functions, got %d", len(result.Functions))
	}

	mod, err := runtime.RegisterModule(result.Module.Blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}

	val, err := runtime.Call(mod, "double", 7)
	if err != nil {
		t.Fatalf("double(7) error: %v", err)
	}
	if val != int64(14) {
		t.Errorf("double(7) = %v, want 14", val)
	}

	val, err = runtime.Call(mod, "square", 5)
	if err != nil {
		t.Fatalf("square(5) error: %v", err)
	}
	if val != int64(25) {
		t.Errorf("square(5) = %v, want 25", val)
	}
}

// --- Test: no protected functions gives an error ---

func TestPipelineNoProtected(t *testing.T) {
	src := `package test

func notProtected(x int) int { return x }
`
	_, err := CompileSource(src, "test", Options{})
	if err == nil {
		t.Fatal("expected error for source with no //mini:protect functions")
	}
}

// --- Test: bool function ---

func TestPipelineBoolFunction(t *testing.T) {
	src := `package test

//mini:protect
func isPositive(x int) bool {
	return x > 0
}
`
	result, err := CompileSource(src, "test", Options{})
	if err != nil {
		t.Fatalf("CompileSource: %v", err)
	}
	mod, err := runtime.RegisterModule(result.Module.Blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}

	val, err := runtime.Call(mod, "isPositive", 5)
	if err != nil {
		t.Fatalf("isPositive(5) error: %v", err)
	}
	if val != true {
		t.Errorf("isPositive(5) = %v, want true", val)
	}

	val, err = runtime.Call(mod, "isPositive", -3)
	if err != nil {
		t.Fatalf("isPositive(-3) error: %v", err)
	}
	if val != false {
		t.Errorf("isPositive(-3) = %v, want false", val)
	}
}

// --- Test: mutual recursion ---

func TestPipelineMutualCalls(t *testing.T) {
	src := `package test

//mini:protect
func isEven(n int) bool {
	if n == 0 {
		return true
	}
	return isOdd(n - 1)
}

//mini:protect
func isOdd(n int) bool {
	if n == 0 {
		return false
	}
	return isEven(n - 1)
}
`
	result, err := CompileSource(src, "test", Options{})
	if err != nil {
		t.Fatalf("CompileSource: %v", err)
	}
	mod, err := runtime.RegisterModule(result.Module.Blob)
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}

	cases := []struct {
		n    int
		even bool
		odd  bool
	}{
		{0, true, false},
		{1, false, true},
		{4, true, false},
		{7, false, true},
	}
	for _, tc := range cases {
		val, err := runtime.Call(mod, "isEven", tc.n)
		if err != nil {
			t.Errorf("isEven(%d) error: %v", tc.n, err)
			continue
		}
		if val != tc.even {
			t.Errorf("isEven(%d) = %v, want %v", tc.n, val, tc.even)
		}

		val, err = runtime.Call(mod, "isOdd", tc.n)
		if err != nil {
			t.Errorf("isOdd(%d) error: %v", tc.n, err)
			continue
		}
		if val != tc.odd {
			t.Errorf("isOdd(%d) = %v, want %v", tc.n, val, tc.odd)
		}
	}
}

// --- Test: abs diff ---

func TestPipelineAbsDiff(t *testing.T) {
	src := `package test

//mini:protect
func absDiff(a, b int) int {
	if a > b {
		return a - b
	}
	return b - a
}
`
	got := compileAndRun(t, src, "absDiff", 10, 3)
	if got != int64(7) {
		t.Errorf("absDiff(10, 3) = %v, want 7", got)
	}

	got = compileAndRun(t, src, "absDiff", 3, 10)
	if got != int64(7) {
		t.Errorf("absDiff(3, 10) = %v, want 7", got)
	}
}
