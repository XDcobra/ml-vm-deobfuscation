package lowering

import (
	"go/ast"
	"go/token"

	"minivm/isa"
)

// lowerIncDec lowers i++ and i-- statements.
// i++ → load i, push 1, VM_SUMI, store i
// i-- → load i, push 1, VM_DIFI, store i
func (b *builder) lowerIncDec(stmt *ast.IncDecStmt) error {
	ident, ok := stmt.X.(*ast.Ident)
	if !ok {
		return errorAt(b.fset, stmt.X, "expected identifier in inc/dec statement")
	}

	slot, ok := b.locals[ident.Name]
	if !ok {
		return errorAt(b.fset, ident, "undefined variable %q", ident.Name)
	}

	// Load current value.
	b.emit(isa.VM_LDL, slot)

	// Push 1.
	b.emitIntConst(1)

	// Apply increment or decrement.
	switch stmt.Tok {
	case token.INC:
		b.emit(isa.VM_SUMI)
	case token.DEC:
		b.emit(isa.VM_DIFI)
	default:
		return errorAt(b.fset, stmt, "unexpected inc/dec token %s", stmt.Tok)
	}

	// Store result.
	b.emit(isa.VM_STL, slot)
	return nil
}
