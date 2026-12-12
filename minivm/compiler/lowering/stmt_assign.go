package lowering

import (
	"go/ast"
	"go/token"

	"minivm/isa"
)

// lowerAssign lowers an assignment statement (:=, =, +=, -=, *=, /=, %=).
func (b *builder) lowerAssign(stmt *ast.AssignStmt) error {
	switch stmt.Tok {
	case token.DEFINE: // :=
		return b.lowerDefine(stmt)
	case token.ASSIGN: // =
		return b.lowerPlainAssign(stmt)
	case token.ADD_ASSIGN: // +=
		return b.lowerCompoundAssign(stmt, isa.VM_SUMI)
	case token.SUB_ASSIGN: // -=
		return b.lowerCompoundAssign(stmt, isa.VM_DIFI)
	case token.MUL_ASSIGN: // *=
		return b.lowerCompoundAssign(stmt, isa.VM_PRDI)
	case token.QUO_ASSIGN: // /=
		return b.lowerCompoundAssign(stmt, isa.VM_QUOI)
	case token.REM_ASSIGN: // %=
		return b.lowerCompoundAssign(stmt, isa.VM_REMI)
	default:
		return errorAt(b.fset, stmt, "unsupported assignment operator %s", stmt.Tok)
	}
}

// lowerDefine handles short variable declarations (:=).
func (b *builder) lowerDefine(stmt *ast.AssignStmt) error {
	// For single assignment: x := expr
	if len(stmt.Lhs) == 1 && len(stmt.Rhs) == 1 {
		lhs := stmt.Lhs[0]
		ident, ok := lhs.(*ast.Ident)
		if !ok {
			return errorAt(b.fset, lhs, "expected identifier on left side of :=")
		}

		// Lower the RHS.
		if err := b.lowerExpr(stmt.Rhs[0]); err != nil {
			return err
		}

		if ident.Name == "_" {
			b.emit(isa.VM_DROP)
			return nil
		}

		// Allocate a new local and infer the type from the RHS.
		slot := b.addLocal(ident.Name)
		typ := b.resolveExprType(stmt.Rhs[0])
		if typ != nil {
			b.setVarType(ident.Name, typ)
		}
		b.emit(isa.VM_STL, slot)
		return nil
	}

	// Multi-assignment: x, y := f() or x, y := a, b
	if len(stmt.Rhs) == 1 {
		// Single RHS (function call returning multiple values).
		if err := b.lowerExpr(stmt.Rhs[0]); err != nil {
			return err
		}
		// The function pushes its return values onto the stack.
		// They are pushed in order, so the first return is deepest.
		// Store them in reverse order (last return value is on top).
		for i := len(stmt.Lhs) - 1; i >= 0; i-- {
			ident, ok := stmt.Lhs[i].(*ast.Ident)
			if !ok {
				return errorAt(b.fset, stmt.Lhs[i], "expected identifier on left side of :=")
			}
			if ident.Name == "_" {
				b.emit(isa.VM_DROP)
				continue
			}
			slot := b.addLocal(ident.Name)
			b.emit(isa.VM_STL, slot)
		}
		return nil
	}

	// Multiple RHS expressions: x, y := a, b
	for i, rhs := range stmt.Rhs {
		if err := b.lowerExpr(rhs); err != nil {
			return err
		}
		ident, ok := stmt.Lhs[i].(*ast.Ident)
		if !ok {
			return errorAt(b.fset, stmt.Lhs[i], "expected identifier on left side of :=")
		}
		if ident.Name == "_" {
			b.emit(isa.VM_DROP)
			continue
		}
		slot := b.addLocal(ident.Name)
		typ := b.resolveExprType(rhs)
		if typ != nil {
			b.setVarType(ident.Name, typ)
		}
		b.emit(isa.VM_STL, slot)
	}
	return nil
}

// lowerPlainAssign handles plain assignment (=).
func (b *builder) lowerPlainAssign(stmt *ast.AssignStmt) error {
	if len(stmt.Lhs) == 1 && len(stmt.Rhs) == 1 {
		lhs := stmt.Lhs[0]
		ident, ok := lhs.(*ast.Ident)
		if !ok {
			return errorAt(b.fset, lhs, "expected identifier on left side of =")
		}

		if err := b.lowerExpr(stmt.Rhs[0]); err != nil {
			return err
		}

		if ident.Name == "_" {
			b.emit(isa.VM_DROP)
			return nil
		}

		slot, ok := b.locals[ident.Name]
		if !ok {
			return errorAt(b.fset, ident, "undefined variable %q", ident.Name)
		}
		b.emit(isa.VM_STL, slot)
		return nil
	}

	// Multi-assignment with single RHS (function call).
	if len(stmt.Rhs) == 1 {
		if err := b.lowerExpr(stmt.Rhs[0]); err != nil {
			return err
		}
		for i := len(stmt.Lhs) - 1; i >= 0; i-- {
			ident, ok := stmt.Lhs[i].(*ast.Ident)
			if !ok {
				return errorAt(b.fset, stmt.Lhs[i], "expected identifier on left side of =")
			}
			if ident.Name == "_" {
				b.emit(isa.VM_DROP)
				continue
			}
			slot, ok := b.locals[ident.Name]
			if !ok {
				return errorAt(b.fset, ident, "undefined variable %q", ident.Name)
			}
			b.emit(isa.VM_STL, slot)
		}
		return nil
	}

	// Multiple RHS expressions.
	for i, rhs := range stmt.Rhs {
		if err := b.lowerExpr(rhs); err != nil {
			return err
		}
		ident, ok := stmt.Lhs[i].(*ast.Ident)
		if !ok {
			return errorAt(b.fset, stmt.Lhs[i], "expected identifier on left side of =")
		}
		if ident.Name == "_" {
			b.emit(isa.VM_DROP)
			continue
		}
		slot, ok := b.locals[ident.Name]
		if !ok {
			return errorAt(b.fset, ident, "undefined variable %q", ident.Name)
		}
		b.emit(isa.VM_STL, slot)
	}
	return nil
}

// lowerCompoundAssign handles +=, -=, *=, /=, %=.
func (b *builder) lowerCompoundAssign(stmt *ast.AssignStmt, op isa.Op) error {
	if len(stmt.Lhs) != 1 || len(stmt.Rhs) != 1 {
		return errorAt(b.fset, stmt, "compound assignment requires exactly one LHS and one RHS")
	}

	ident, ok := stmt.Lhs[0].(*ast.Ident)
	if !ok {
		return errorAt(b.fset, stmt.Lhs[0], "expected identifier on left side of compound assignment")
	}

	slot, ok := b.locals[ident.Name]
	if !ok {
		return errorAt(b.fset, ident, "undefined variable %q", ident.Name)
	}

	// Load current value.
	b.emit(isa.VM_LDL, slot)

	// Lower RHS.
	if err := b.lowerExpr(stmt.Rhs[0]); err != nil {
		return err
	}

	// Apply operation.
	b.emit(op)

	// Store result.
	b.emit(isa.VM_STL, slot)
	return nil
}
