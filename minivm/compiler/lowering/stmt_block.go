package lowering

import "go/ast"

// lowerBlockStmt lowers a block statement by iterating through its statements.
func (b *builder) lowerBlockStmt(block *ast.BlockStmt) error {
	if block == nil {
		return nil
	}
	for _, stmt := range block.List {
		if err := b.lowerStmt(stmt); err != nil {
			return err
		}
	}
	return nil
}
