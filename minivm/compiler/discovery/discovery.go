// Package discovery scans Go AST files for functions annotated with the
// //mini:protect directive. These functions are candidates for compilation to
// minivm bytecode.
package discovery

import (
	"bytes"
	"fmt"
	"go/ast"
	"go/printer"
	"go/token"
	"strings"
)

// Directive is the comment marker that flags a function for VM protection.
const Directive = "mini:protect"

// ProtectedFunction describes a single function marked with //mini:protect.
type ProtectedFunction struct {
	PackagePath string
	PackageName string
	FuncName    string
	File        string
	Line        int
	Signature   string
	Decl        *ast.FuncDecl
}

// DiscoverInFiles scans AST files for functions with the //mini:protect directive.
// It works on already-parsed AST files directly.
func DiscoverInFiles(fset *token.FileSet, files []*ast.File, pkgPath, pkgName string) []ProtectedFunction {
	var protected []ProtectedFunction
	for _, file := range files {
		ast.Inspect(file, func(node ast.Node) bool {
			fn, ok := node.(*ast.FuncDecl)
			if !ok {
				return true
			}
			if !hasProtectDirective(fn.Doc) {
				return true
			}
			pos := fset.Position(fn.Pos())
			protected = append(protected, ProtectedFunction{
				PackagePath: pkgPath,
				PackageName: pkgName,
				FuncName:    fn.Name.Name,
				File:        pos.Filename,
				Line:        pos.Line,
				Signature:   formatSignature(fset, fn),
				Decl:        fn,
			})
			return true
		})
	}
	return protected
}

// hasProtectDirective checks whether a comment group contains the //mini:protect marker.
func hasProtectDirective(doc *ast.CommentGroup) bool {
	if doc == nil {
		return false
	}
	for _, comment := range doc.List {
		if strings.Contains(comment.Text, Directive) {
			return true
		}
	}
	return false
}

// formatSignature returns a human-readable signature string for a function.
func formatSignature(fset *token.FileSet, fn *ast.FuncDecl) string {
	var buf bytes.Buffer
	buf.WriteString("func ")
	buf.WriteString(fn.Name.Name)
	if err := printer.Fprint(&buf, fset, fn.Type); err != nil {
		return fmt.Sprintf("func %s", fn.Name.Name)
	}
	return buf.String()
}
