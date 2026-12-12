package lowering

import (
	"go/ast"
	"go/token"

	"minivm/ir"
	"minivm/isa"
)

// LowerFunction lowers a Go function declaration to IR without a call resolver.
// Only useful for leaf functions that make no calls.
func LowerFunction(fn *ast.FuncDecl) (*ir.FunctionIR, error) {
	return LowerFunctionWithResolver(fn, nil, token.NewFileSet())
}

// LowerFunctionWithResolver lowers a Go function declaration to IR, using
// the provided CallResolver to resolve function calls.
func LowerFunctionWithResolver(fn *ast.FuncDecl, resolver CallResolver, fset *token.FileSet) (*ir.FunctionIR, error) {
	if fset == nil {
		fset = token.NewFileSet()
	}
	b := newBuilder(fn, resolver, fset)

	// Validate and register parameters.
	if err := b.initParams(); err != nil {
		return nil, err
	}

	// Validate return types if present.
	if fn.Type.Results != nil {
		for _, field := range fn.Type.Results.List {
			if err := b.validateParamType(field.Type); err != nil {
				return nil, err
			}
		}
	}

	// Lower the function body.
	if err := b.lower(); err != nil {
		return nil, err
	}

	// If the function doesn't end with a return, emit an implicit VM_BACK(0).
	if len(b.instrs) == 0 || b.instrs[len(b.instrs)-1].Op != isa.VM_BACK {
		b.emit(isa.VM_BACK, 0)
	}

	return &ir.FunctionIR{
		Name:      fn.Name.Name,
		Instrs:    b.instrs,
		Constants: b.consts,
		NumLocals: b.nextLocal,
		NumParams: b.params,
	}, nil
}

// lowerStmt dispatches statement lowering based on the AST node type.
func (b *builder) lowerStmt(stmt ast.Stmt) error {
	switch s := stmt.(type) {
	case *ast.AssignStmt:
		return b.lowerAssign(s)
	case *ast.ReturnStmt:
		return b.lowerReturn(s)
	case *ast.IfStmt:
		return b.lowerIf(s)
	case *ast.ForStmt:
		return b.lowerFor(s)
	case *ast.BlockStmt:
		return b.lowerBlockStmt(s)
	case *ast.IncDecStmt:
		return b.lowerIncDec(s)
	case *ast.BranchStmt:
		return b.lowerBranch(s)
	case *ast.DeclStmt:
		return b.lowerDeclStmt(s)
	case *ast.ExprStmt:
		return b.lowerExprStmt(s)
	case *ast.LabeledStmt:
		return b.lowerLabeledStmt(s)
	case *ast.EmptyStmt:
		return nil
	default:
		return errorAt(b.fset, stmt, "unsupported statement type %T", stmt)
	}
}

// lowerDeclStmt handles variable declarations (var x int, var x bool, etc.).
// Variables are zero-initialized: int = 0, bool = false.
func (b *builder) lowerDeclStmt(d *ast.DeclStmt) error {
	genDecl, ok := d.Decl.(*ast.GenDecl)
	if !ok {
		return errorAt(b.fset, d, "unsupported declaration type %T", d.Decl)
	}
	if genDecl.Tok != token.VAR {
		return errorAt(b.fset, d, "only var declarations are supported (got %s)", genDecl.Tok)
	}
	for _, spec := range genDecl.Specs {
		vs, ok := spec.(*ast.ValueSpec)
		if !ok {
			continue
		}
		// Validate the type.
		if vs.Type != nil {
			if err := b.validateParamType(vs.Type); err != nil {
				return err
			}
		}
		for i, name := range vs.Names {
			if name.Name == "_" {
				continue
			}
			slot := b.addLocal(name.Name)
			if vs.Type != nil {
				b.setVarType(name.Name, vs.Type)
			}

			// If there's an explicit initializer, use it.
			if i < len(vs.Values) {
				if err := b.lowerExpr(vs.Values[i]); err != nil {
					return err
				}
				if vs.Type == nil {
					// Infer type from value.
					typ := b.resolveExprType(vs.Values[i])
					if typ != nil {
						b.setVarType(name.Name, typ)
					}
				}
			} else {
				// Zero-initialize based on type.
				b.zeroInit(vs.Type)
			}
			b.emit(isa.VM_STL, slot)
		}
	}
	return nil
}

// zeroInit pushes the zero value for the given type onto the stack.
func (b *builder) zeroInit(typ ast.Expr) {
	if typ == nil {
		b.emitIntConst(0)
		return
	}
	ident, ok := typ.(*ast.Ident)
	if !ok {
		b.emitIntConst(0)
		return
	}
	switch ident.Name {
	case "bool":
		b.emitBoolConst(false)
	default:
		b.emitIntConst(0)
	}
}

// lowerExprStmt lowers an expression statement (typically a function call
// whose return value is discarded).
func (b *builder) lowerExprStmt(s *ast.ExprStmt) error {
	if err := b.lowerExpr(s.X); err != nil {
		return err
	}
	// If the expression is a call that returns values, we need to discard them.
	if call, ok := s.X.(*ast.CallExpr); ok {
		if fnIdent, ok := call.Fun.(*ast.Ident); ok && b.resolver != nil {
			if target, found := b.resolver.ResolveCall(fnIdent.Name); found && target.Decl != nil {
				nret := countFields(target.Decl.Type.Results)
				for i := 0; i < nret; i++ {
					b.emit(isa.VM_DROP)
				}
			}
		}
	}
	return nil
}

// lowerLabeledStmt handles labeled statements (used for labeled loops).
func (b *builder) lowerLabeledStmt(s *ast.LabeledStmt) error {
	// The label is consumed by the for loop if the inner statement is a ForStmt.
	// For now, just lower the inner statement.
	// If it's a for loop, the label will be registered in the loop context
	// so break/continue can target it.
	if forStmt, ok := s.Stmt.(*ast.ForStmt); ok {
		return b.lowerLabeledFor(s.Label.Name, forStmt)
	}
	// For other labeled statements, just lower the statement.
	return b.lowerStmt(s.Stmt)
}

// lowerLabeledFor lowers a labeled for loop, registering the label.
func (b *builder) lowerLabeledFor(label string, stmt *ast.ForStmt) error {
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

	if stmt.Cond != nil {
		if err := b.lowerExpr(stmt.Cond); err != nil {
			return err
		}
		b.emit(isa.VM_BRF, loopEnd)
	}

	b.pushLoop(loopContext{
		startLabel:    loopStart,
		endLabel:      loopEnd,
		continueLabel: continueLabel,
		label:         label,
	})

	if err := b.lowerBlockStmt(stmt.Body); err != nil {
		b.popLoop()
		return err
	}

	b.popLoop()

	b.emitLabel(continueLabel)

	if stmt.Post != nil {
		if err := b.lowerStmt(stmt.Post); err != nil {
			return err
		}
	}

	b.emit(isa.VM_GOTO, loopStart)
	b.emitLabel(loopEnd)

	return nil
}
