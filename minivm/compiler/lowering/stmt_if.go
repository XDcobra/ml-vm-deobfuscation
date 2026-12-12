package lowering

import (
	"go/ast"

	"minivm/isa"
)

// lowerIf lowers an if/else statement.
//
//	if init; cond { body } else { elseBody }
//	→
//	  [lower init]
//	  [lower cond]
//	  VM_BRF falseLabel
//	  [lower body]
//	  VM_GOTO endLabel
//	  label(falseLabel)
//	  [lower elseBody]
//	  label(endLabel)
func (b *builder) lowerIf(stmt *ast.IfStmt) error {
	// Lower init statement if present.
	if stmt.Init != nil {
		if err := b.lowerStmt(stmt.Init); err != nil {
			return err
		}
	}

	// Lower condition.
	if err := b.lowerExpr(stmt.Cond); err != nil {
		return err
	}

	falseLabel := b.newLabel()
	endLabel := b.newLabel()

	// Branch to false label if condition is false.
	b.emit(isa.VM_BRF, falseLabel)

	// Lower the true body.
	if err := b.lowerBlockStmt(stmt.Body); err != nil {
		return err
	}

	if stmt.Else != nil {
		// Jump over the else body.
		b.emit(isa.VM_GOTO, endLabel)
		b.emitLabel(falseLabel)

		// Lower the else clause (can be a block or another IfStmt for else-if).
		if err := b.lowerStmt(stmt.Else); err != nil {
			return err
		}

		b.emitLabel(endLabel)
	} else {
		// No else: false label is the end.
		b.emitLabel(falseLabel)
		// endLabel is not needed, but emit it anyway so label IDs stay consistent.
		// Actually, skip the unused endLabel to keep IR clean.
	}

	return nil
}
