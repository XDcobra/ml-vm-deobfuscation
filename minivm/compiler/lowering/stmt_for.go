package lowering

import (
	"go/ast"

	"minivm/isa"
)

// lowerFor lowers a for loop.
//
//	for init; cond; post { body }
//	→
//	  [lower init]
//	  label(loopStart)
//	  [lower cond]     (if present)
//	  VM_BRF loopEnd   (if cond present)
//	  [lower body]
//	  label(continueLabel)
//	  [lower post]     (if present)
//	  VM_GOTO loopStart
//	  label(loopEnd)
func (b *builder) lowerFor(stmt *ast.ForStmt) error {
	// Lower init statement if present.
	if stmt.Init != nil {
		if err := b.lowerStmt(stmt.Init); err != nil {
			return err
		}
	}

	loopStart := b.newLabel()
	loopEnd := b.newLabel()
	continueLabel := b.newLabel()

	b.emitLabel(loopStart)

	// Lower condition and branch to end if false.
	if stmt.Cond != nil {
		if err := b.lowerExpr(stmt.Cond); err != nil {
			return err
		}
		b.emit(isa.VM_BRF, loopEnd)
	}

	// Push loop context for break/continue.
	b.pushLoop(loopContext{
		startLabel:    loopStart,
		endLabel:      loopEnd,
		continueLabel: continueLabel,
	})

	// Lower body.
	if err := b.lowerBlockStmt(stmt.Body); err != nil {
		b.popLoop()
		return err
	}

	b.popLoop()

	// Continue label: post statement runs here.
	b.emitLabel(continueLabel)

	// Lower post statement if present.
	if stmt.Post != nil {
		if err := b.lowerStmt(stmt.Post); err != nil {
			return err
		}
	}

	// Jump back to start.
	b.emit(isa.VM_GOTO, loopStart)

	// End label.
	b.emitLabel(loopEnd)

	return nil
}
