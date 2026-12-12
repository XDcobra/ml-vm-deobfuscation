package discovery

import (
	"go/ast"
	"go/parser"
	"go/token"
	"testing"
)

func TestDiscoverSingleFunction(t *testing.T) {
	src := `package test

//mini:protect
func Add(a, b int) int {
	return a + b
}

func NotProtected(x int) int {
	return x
}
`
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "test.go", src, parser.ParseComments)
	if err != nil {
		t.Fatalf("parse error: %v", err)
	}

	found := DiscoverInFiles(fset, []*ast.File{f}, "mypkg", "test")
	if len(found) != 1 {
		t.Fatalf("expected 1 protected function, got %d", len(found))
	}
	if found[0].FuncName != "Add" {
		t.Errorf("expected FuncName='Add', got %q", found[0].FuncName)
	}
	if found[0].PackageName != "test" {
		t.Errorf("expected PackageName='test', got %q", found[0].PackageName)
	}
	if found[0].PackagePath != "mypkg" {
		t.Errorf("expected PackagePath='mypkg', got %q", found[0].PackagePath)
	}
	if found[0].Decl == nil {
		t.Error("expected non-nil Decl")
	}
}

func TestDiscoverMultipleFunctions(t *testing.T) {
	src := `package test

//mini:protect
func Foo(x int) int { return x }

//mini:protect
func Bar(a, b int) bool { return a > b }

func Baz() {}
`
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "multi.go", src, parser.ParseComments)
	if err != nil {
		t.Fatalf("parse error: %v", err)
	}

	found := DiscoverInFiles(fset, []*ast.File{f}, "pkg", "test")
	if len(found) != 2 {
		t.Fatalf("expected 2 protected functions, got %d", len(found))
	}
	if found[0].FuncName != "Foo" {
		t.Errorf("expected first function 'Foo', got %q", found[0].FuncName)
	}
	if found[1].FuncName != "Bar" {
		t.Errorf("expected second function 'Bar', got %q", found[1].FuncName)
	}
}

func TestDiscoverNoProtected(t *testing.T) {
	src := `package test

func Regular(x int) int { return x }
`
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "none.go", src, parser.ParseComments)
	if err != nil {
		t.Fatalf("parse error: %v", err)
	}

	found := DiscoverInFiles(fset, []*ast.File{f}, "pkg", "test")
	if len(found) != 0 {
		t.Errorf("expected 0 protected functions, got %d", len(found))
	}
}

func TestDiscoverAcrossMultipleFiles(t *testing.T) {
	src1 := `package test

//mini:protect
func A(x int) int { return x }
`
	src2 := `package test

//mini:protect
func B(y int) int { return y }
`
	fset := token.NewFileSet()
	f1, err := parser.ParseFile(fset, "a.go", src1, parser.ParseComments)
	if err != nil {
		t.Fatalf("parse error: %v", err)
	}
	f2, err := parser.ParseFile(fset, "b.go", src2, parser.ParseComments)
	if err != nil {
		t.Fatalf("parse error: %v", err)
	}

	found := DiscoverInFiles(fset, []*ast.File{f1, f2}, "pkg", "test")
	if len(found) != 2 {
		t.Fatalf("expected 2 protected functions, got %d", len(found))
	}
	names := map[string]bool{}
	for _, pf := range found {
		names[pf.FuncName] = true
	}
	if !names["A"] || !names["B"] {
		t.Errorf("expected functions A and B, got %v", names)
	}
}

func TestDiscoverDirectiveVariations(t *testing.T) {
	// Directive in multi-line doc comment.
	src := `package test

// This function is annotated for mini:protect processing.
func Annotated(x int) int { return x }
`
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "var.go", src, parser.ParseComments)
	if err != nil {
		t.Fatalf("parse error: %v", err)
	}

	found := DiscoverInFiles(fset, []*ast.File{f}, "pkg", "test")
	if len(found) != 1 {
		t.Fatalf("expected 1 protected function (directive in doc comment), got %d", len(found))
	}
}

func TestSignatureFormatting(t *testing.T) {
	src := `package test

//mini:protect
func Compute(a, b int) int { return a + b }
`
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "sig.go", src, parser.ParseComments)
	if err != nil {
		t.Fatalf("parse error: %v", err)
	}

	found := DiscoverInFiles(fset, []*ast.File{f}, "pkg", "test")
	if len(found) != 1 {
		t.Fatalf("expected 1 function, got %d", len(found))
	}
	sig := found[0].Signature
	if sig == "" {
		t.Error("expected non-empty signature")
	}
	// Signature should contain the function name and parameter info.
	if !containsAll(sig, "func", "Compute", "int") {
		t.Errorf("signature %q missing expected parts", sig)
	}
}

func TestDiscoverLineInfo(t *testing.T) {
	src := `package test

//mini:protect
func OnLine4(x int) int { return x }
`
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "lines.go", src, parser.ParseComments)
	if err != nil {
		t.Fatalf("parse error: %v", err)
	}

	found := DiscoverInFiles(fset, []*ast.File{f}, "pkg", "test")
	if len(found) != 1 {
		t.Fatalf("expected 1 function, got %d", len(found))
	}
	if found[0].Line != 4 {
		t.Errorf("expected line 4, got %d", found[0].Line)
	}
	if found[0].File != "lines.go" {
		t.Errorf("expected file 'lines.go', got %q", found[0].File)
	}
}

func containsAll(s string, subs ...string) bool {
	for _, sub := range subs {
		if !contains(s, sub) {
			return false
		}
	}
	return true
}

func contains(s, sub string) bool {
	return len(s) >= len(sub) && searchString(s, sub)
}

func searchString(s, sub string) bool {
	for i := 0; i <= len(s)-len(sub); i++ {
		if s[i:i+len(sub)] == sub {
			return true
		}
	}
	return false
}
