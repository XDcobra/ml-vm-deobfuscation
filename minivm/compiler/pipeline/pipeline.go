// Package pipeline orchestrates the minivm compilation pipeline: discovery of
// //mini:protect functions, lowering to IR, optional obfuscation passes, and
// assembly into a bytecode module.
package pipeline

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"

	"minivm/compiler/assembler"
	"minivm/compiler/discovery"
	"minivm/compiler/lowering"
	"minivm/ir"
)

// Options controls pipeline behavior.
type Options struct {
	Seed    int64
	Passes  []string // obfuscation pass names (for future use)
	DumpIR  bool
	DumpAsm bool
}

// Result is the output of a successful compilation.
type Result struct {
	Module    *assembler.Module
	Functions []CompiledFunc
	StubCode  []byte // the generated stub source (if requested)
}

// CompiledFunc pairs a function name with its IR and assembly metadata.
type CompiledFunc struct {
	Name string
	IR   *ir.FunctionIR
	Meta ir.FunctionMeta
}

// CompileSource compiles Go source code containing //mini:protect functions.
// src is the Go source code string, pkgName is used as both package path and name.
func CompileSource(src string, pkgName string, opts Options) (*Result, error) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "input.go", src, parser.ParseComments)
	if err != nil {
		return nil, fmt.Errorf("parse: %w", err)
	}

	protected := discovery.DiscoverInFiles(fset, []*ast.File{file}, pkgName, pkgName)
	if len(protected) == 0 {
		return nil, fmt.Errorf("no functions marked with //%s found", discovery.Directive)
	}

	return compileProtected(fset, protected, opts)
}

// CompileFiles compiles Go source files from the filesystem.
func CompileFiles(filePaths []string, pkgName string, opts Options) (*Result, error) {
	fset := token.NewFileSet()
	var files []*ast.File
	for _, path := range filePaths {
		f, err := parser.ParseFile(fset, path, nil, parser.ParseComments)
		if err != nil {
			return nil, fmt.Errorf("parse %s: %w", path, err)
		}
		files = append(files, f)
	}

	protected := discovery.DiscoverInFiles(fset, files, pkgName, pkgName)
	if len(protected) == 0 {
		return nil, fmt.Errorf("no functions marked with //%s found", discovery.Directive)
	}

	return compileProtected(fset, protected, opts)
}

// compileProtected performs the core compilation steps on discovered protected functions.
func compileProtected(fset *token.FileSet, protected []discovery.ProtectedFunction, opts Options) (*Result, error) {
	// Build call resolver that maps function names to IDs and declarations.
	resolver := &funcResolver{targets: make(map[string]lowering.CallTarget)}
	for i, pf := range protected {
		resolver.targets[pf.FuncName] = lowering.CallTarget{
			FuncID: i,
			Decl:   pf.Decl,
		}
	}

	// Lower each function to IR.
	funcs := make([]*ir.FunctionIR, len(protected))
	for i, pf := range protected {
		irFn, err := lowering.LowerFunctionWithResolver(pf.Decl, resolver, fset)
		if err != nil {
			return nil, fmt.Errorf("lowering %s: %w", pf.FuncName, err)
		}
		// Set return count from the AST declaration.
		irFn.NumReturns = countResults(pf.Decl)
		funcs[i] = irFn
	}

	// (Future: run obfuscation passes here, controlled by opts.Passes and opts.Seed)

	// Assemble all functions into a single module.
	mod, err := assembler.Assemble(funcs)
	if err != nil {
		return nil, fmt.Errorf("assembler: %w", err)
	}

	// Build result with per-function metadata.
	result := &Result{Module: mod}
	for i, pf := range protected {
		cf := CompiledFunc{
			Name: pf.FuncName,
			IR:   funcs[i],
		}
		if i < len(mod.Functions) {
			cf.Meta = ir.FunctionMeta{
				FuncID: mod.Functions[i].FuncID,
				Offset: mod.Functions[i].Offset,
				Length: mod.Functions[i].Length,
			}
		}
		result.Functions = append(result.Functions, cf)
	}

	return result, nil
}

// funcResolver implements lowering.CallResolver for the pipeline.
type funcResolver struct {
	targets map[string]lowering.CallTarget
}

func (r *funcResolver) ResolveCall(name string) (lowering.CallTarget, bool) {
	t, ok := r.targets[name]
	return t, ok
}

// countResults returns the number of return values declared by a function.
func countResults(decl *ast.FuncDecl) int {
	if decl.Type.Results == nil {
		return 0
	}
	n := 0
	for _, f := range decl.Type.Results.List {
		if len(f.Names) == 0 {
			n++
		} else {
			n += len(f.Names)
		}
	}
	return n
}
