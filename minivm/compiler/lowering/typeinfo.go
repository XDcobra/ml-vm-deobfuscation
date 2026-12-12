package lowering

import (
	"go/ast"
	"go/token"
)

// resolveExprType determines the AST type expression for an expression.
// This is critical for determining whether variables hold int or bool values.
// For user function calls, it looks up the resolver to find the declared return type.
func (b *builder) resolveExprType(expr ast.Expr) ast.Expr {
	switch e := expr.(type) {
	case *ast.Ident:
		if e.Name == "true" || e.Name == "false" {
			return ast.NewIdent("bool")
		}
		if typ, ok := b.varTypes[e.Name]; ok {
			return typ
		}
		return nil

	case *ast.BasicLit:
		if e.Kind == token.INT {
			return ast.NewIdent("int")
		}
		return nil

	case *ast.CallExpr:
		fn, ok := e.Fun.(*ast.Ident)
		if !ok {
			return nil
		}
		// Look up through the resolver to get the declared return type.
		// This is the #1 porting risk: without this, x := gcd(a,b) loses
		// its type and later comparisons mis-lower.
		if b.resolver != nil {
			if target, found := b.resolver.ResolveCall(fn.Name); found && target.Decl != nil {
				if target.Decl.Type.Results != nil && len(target.Decl.Type.Results.List) > 0 {
					return target.Decl.Type.Results.List[0].Type
				}
			}
		}
		return nil

	case *ast.UnaryExpr:
		return b.resolveExprType(e.X)

	case *ast.ParenExpr:
		return b.resolveExprType(e.X)

	case *ast.BinaryExpr:
		switch e.Op {
		case token.EQL, token.NEQ, token.LSS, token.LEQ, token.GTR, token.GEQ,
			token.LAND, token.LOR:
			return ast.NewIdent("bool")
		default:
			// Arithmetic: return operand type.
			return b.resolveExprType(e.X)
		}

	default:
		return nil
	}
}

// validateParamType ensures a type expression is one of the supported types (int, bool).
// This is the scope gate: slices, maps, structs, floats, strings, etc. are rejected.
func (b *builder) validateParamType(typ ast.Expr) error {
	ident, ok := typ.(*ast.Ident)
	if !ok {
		return errorAt(b.fset, typ, "unsupported type: only int and bool are allowed")
	}
	switch ident.Name {
	case "int", "bool":
		return nil
	default:
		return errorAt(b.fset, typ, "unsupported type %q: only int and bool are allowed", ident.Name)
	}
}

// countFields counts the total number of fields in a FieldList,
// accounting for grouped declarations like (a, b int).
func countFields(fl *ast.FieldList) int {
	if fl == nil {
		return 0
	}
	n := 0
	for _, f := range fl.List {
		if len(f.Names) == 0 {
			n++ // unnamed (e.g., return type)
		} else {
			n += len(f.Names)
		}
	}
	return n
}
