package lowering

import (
	"go/ast"
	"go/token"
	"strconv"

	"minivm/isa"
)

// lowerExpr dispatches expression lowering based on the AST node type.
// After lowering, the expression's value is on the top of the stack.
func (b *builder) lowerExpr(expr ast.Expr) error {
	switch e := expr.(type) {
	case *ast.Ident:
		return b.lowerIdent(e)
	case *ast.BasicLit:
		return b.lowerBasicLit(e)
	case *ast.BinaryExpr:
		return b.lowerBinaryExpr(e)
	case *ast.UnaryExpr:
		return b.lowerUnaryExpr(e)
	case *ast.CallExpr:
		return b.lowerCallExpr(e)
	case *ast.ParenExpr:
		return b.lowerExpr(e.X)
	default:
		return errorAt(b.fset, expr, "unsupported expression type %T", expr)
	}
}

// lowerIdent lowers an identifier: true/false as bool constants, variables as loads.
func (b *builder) lowerIdent(ident *ast.Ident) error {
	switch ident.Name {
	case "true":
		b.emitBoolConst(true)
		return nil
	case "false":
		b.emitBoolConst(false)
		return nil
	default:
		slot, ok := b.locals[ident.Name]
		if !ok {
			return errorAt(b.fset, ident, "undefined variable %q", ident.Name)
		}
		b.emit(isa.VM_LDL, slot)
		return nil
	}
}

// lowerBasicLit lowers a literal value (only INT is supported).
func (b *builder) lowerBasicLit(lit *ast.BasicLit) error {
	switch lit.Kind {
	case token.INT:
		v, err := strconv.ParseInt(lit.Value, 0, 64)
		if err != nil {
			return errorAt(b.fset, lit, "invalid integer literal %q: %v", lit.Value, err)
		}
		b.emitIntConst(v)
		return nil
	default:
		return errorAt(b.fset, lit, "unsupported literal kind %s (only int is allowed)", lit.Kind)
	}
}

// lowerBinaryExpr lowers a binary expression: lower both sides, emit the operator.
func (b *builder) lowerBinaryExpr(expr *ast.BinaryExpr) error {
	if err := b.lowerExpr(expr.X); err != nil {
		return err
	}
	if err := b.lowerExpr(expr.Y); err != nil {
		return err
	}

	op, ok := binaryOpMap[expr.Op]
	if !ok {
		return errorAt(b.fset, expr, "unsupported binary operator %s", expr.Op)
	}
	b.emit(op)
	return nil
}

// binaryOpMap maps Go token operators to VM opcodes.
var binaryOpMap = map[token.Token]isa.Op{
	token.ADD:  isa.VM_SUMI,
	token.SUB:  isa.VM_DIFI,
	token.MUL:  isa.VM_PRDI,
	token.QUO:  isa.VM_QUOI,
	token.REM:  isa.VM_REMI,
	token.GTR:  isa.VM_TGT,
	token.GEQ:  isa.VM_TGE,
	token.LSS:  isa.VM_TLT,
	token.LEQ:  isa.VM_TLE,
	token.EQL:  isa.VM_TEQ,
	token.NEQ:  isa.VM_TNE,
	token.LAND: isa.VM_LAND,
	token.LOR:  isa.VM_LOR,
}

// lowerUnaryExpr lowers a unary expression.
func (b *builder) lowerUnaryExpr(expr *ast.UnaryExpr) error {
	if err := b.lowerExpr(expr.X); err != nil {
		return err
	}

	switch expr.Op {
	case token.SUB:
		b.emit(isa.VM_NEGI)
	case token.NOT:
		b.emit(isa.VM_LNOT)
	case token.ADD:
		// unary + is a no-op
	default:
		return errorAt(b.fset, expr, "unsupported unary operator %s", expr.Op)
	}
	return nil
}

// lowerCallExpr lowers a function call expression.
// Arguments are pushed left to right, then VM_INVK is emitted.
func (b *builder) lowerCallExpr(expr *ast.CallExpr) error {
	fnIdent, ok := expr.Fun.(*ast.Ident)
	if !ok {
		return errorAt(b.fset, expr.Fun, "unsupported call expression: only named functions are allowed")
	}

	if b.resolver == nil {
		return errorAt(b.fset, expr, "function call to %q but no resolver available", fnIdent.Name)
	}

	target, found := b.resolver.ResolveCall(fnIdent.Name)
	if !found {
		return errorAt(b.fset, expr, "unresolved function %q", fnIdent.Name)
	}

	// Lower arguments left to right.
	for _, arg := range expr.Args {
		if err := b.lowerExpr(arg); err != nil {
			return err
		}
	}

	// Emit VM_INVK with (funcID, argc).
	b.emit(isa.VM_INVK, target.FuncID, len(expr.Args))
	return nil
}
