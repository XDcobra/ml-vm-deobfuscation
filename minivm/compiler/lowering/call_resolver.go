// Package lowering converts Go AST function declarations into minivm IR.
package lowering

import "go/ast"

// CallResolver resolves function calls to their targets during lowering.
// The compiler pipeline provides an implementation that maps function names
// to their IDs and AST declarations.
type CallResolver interface {
	ResolveCall(name string) (CallTarget, bool)
}

// CallTarget identifies a resolved function call.
type CallTarget struct {
	FuncID int
	Decl   *ast.FuncDecl
}
