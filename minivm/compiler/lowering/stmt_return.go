package lowering

import (
	"go/ast"

	"minivm/isa"
)

// lowerReturn lowers a return statement.
// Each return expression is lowered (pushed), then VM_BACK(nret) is emitted.
func (b *builder) lowerReturn(stmt *ast.ReturnStmt) error {
	for _, expr := range stmt.Results {
		if err := b.lowerExpr(expr); err != nil {
			return err
		}
	}
	b.emit(isa.VM_BACK, len(stmt.Results))
	return nil
}
