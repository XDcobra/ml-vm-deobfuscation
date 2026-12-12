package lowering

import (
	"go/ast"

	"minivm/isa"
)

// lowerBranch lowers break and continue statements.
func (b *builder) lowerBranch(stmt *ast.BranchStmt) error {
	var lc *loopContext

	if stmt.Label != nil {
		// Named label.
		var ok bool
		lc, ok = b.labelMap[stmt.Label.Name]
		if !ok {
			return errorAt(b.fset, stmt, "unknown label %q", stmt.Label.Name)
		}
	} else {
		lc = b.currentLoop()
		if lc == nil {
			return errorAt(b.fset, stmt, "break/continue outside loop")
		}
	}

	switch stmt.Tok.String() {
	case "break":
		b.emit(isa.VM_GOTO, lc.endLabel)
	case "continue":
		b.emit(isa.VM_GOTO, lc.continueLabel)
	default:
		return errorAt(b.fset, stmt, "unsupported branch statement %s", stmt.Tok)
	}
	return nil
}
