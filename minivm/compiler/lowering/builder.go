package lowering

import (
	"fmt"
	"go/ast"
	"go/token"

	"minivm/ir"
	"minivm/isa"
)

// loopContext holds label IDs for break/continue inside a for loop.
type loopContext struct {
	startLabel    int
	endLabel      int
	continueLabel int
	label         string // optional named label
}

// builder holds state for lowering a single function to IR.
type builder struct {
	fn       *ast.FuncDecl
	fset     *token.FileSet
	resolver CallResolver

	params    int
	locals    map[string]int      // name -> local slot index
	nextLocal int
	varTypes  map[string]ast.Expr // name -> AST type expression

	loops    []loopContext
	labelMap map[string]*loopContext

	consts     []ir.Value
	constIndex map[string]int // dedup key -> index

	instrs       []ir.Instr
	uidCounter   int
	labelCounter int
}

// newBuilder creates a builder for lowering a function declaration.
func newBuilder(fn *ast.FuncDecl, resolver CallResolver, fset *token.FileSet) *builder {
	return &builder{
		fn:         fn,
		fset:       fset,
		resolver:   resolver,
		locals:     make(map[string]int),
		varTypes:   make(map[string]ast.Expr),
		labelMap:   make(map[string]*loopContext),
		constIndex: make(map[string]int),
	}
}

// initParams validates and allocates local slots for the function parameters.
func (b *builder) initParams() error {
	if b.fn.Type.Params == nil {
		return nil
	}
	for _, field := range b.fn.Type.Params.List {
		if err := b.validateParamType(field.Type); err != nil {
			return err
		}
		for _, name := range field.Names {
			b.locals[name.Name] = b.nextLocal
			b.varTypes[name.Name] = field.Type
			b.nextLocal++
			b.params++
		}
	}
	return nil
}

// addLocal allocates a new local variable slot and returns its index.
func (b *builder) addLocal(name string) int {
	idx := b.nextLocal
	b.locals[name] = idx
	b.nextLocal++
	return idx
}

// newTempLocal allocates an unnamed temporary local slot and returns its index.
func (b *builder) newTempLocal() int {
	name := fmt.Sprintf("__tmp_%d", b.nextLocal)
	return b.addLocal(name)
}

// setVarType records the AST type expression for a variable.
func (b *builder) setVarType(name string, typ ast.Expr) {
	b.varTypes[name] = typ
}

// varType returns the recorded type for a variable, or nil if unknown.
func (b *builder) varType(name string) ast.Expr {
	return b.varTypes[name]
}

// emit appends an instruction with an auto-incrementing UID.
func (b *builder) emit(op isa.Op, operands ...int) {
	b.uidCounter++
	b.instrs = append(b.instrs, ir.Instr{
		Op:       op,
		Operands: operands,
		UID:      b.uidCounter,
	})
}

// emitComment appends an instruction with a comment.
func (b *builder) emitComment(op isa.Op, comment string, operands ...int) {
	b.uidCounter++
	b.instrs = append(b.instrs, ir.Instr{
		Op:       op,
		Operands: operands,
		UID:      b.uidCounter,
		Comment:  comment,
	})
}

// emitLabel emits a NOP that serves as a label target for the assembler.
func (b *builder) emitLabel(id int) {
	b.uidCounter++
	b.instrs = append(b.instrs, ir.Instr{
		Op:       isa.VM_IDLE,
		Operands: []int{id},
		UID:      b.uidCounter,
		Comment:  fmt.Sprintf("label:%d", id),
	})
}

// newLabel increments the label counter and returns a fresh label ID.
func (b *builder) newLabel() int {
	b.labelCounter++
	return b.labelCounter
}

// emitIntConst interns an integer constant and emits VM_IMM to push it.
func (b *builder) emitIntConst(v int64) {
	idx := b.internConst(b.valKey(ir.IntVal(v)), ir.IntVal(v))
	b.emit(isa.VM_IMM, idx)
}

// emitBoolConst interns a boolean constant and emits VM_IMM to push it.
func (b *builder) emitBoolConst(v bool) {
	idx := b.internConst(b.valKey(ir.BoolVal(v)), ir.BoolVal(v))
	b.emit(isa.VM_IMM, idx)
}

// internConst deduplicates constants by key. Returns the pool index.
func (b *builder) internConst(key string, val ir.Value) int {
	if idx, ok := b.constIndex[key]; ok {
		return idx
	}
	idx := len(b.consts)
	b.consts = append(b.consts, val)
	b.constIndex[key] = idx
	return idx
}

// valKey generates a deduplication key string for a constant value.
func (b *builder) valKey(v ir.Value) string {
	switch v.Kind {
	case ir.Int:
		return fmt.Sprintf("i:%d", v.I64)
	case ir.Bool:
		return fmt.Sprintf("b:%v", v.B)
	default:
		return fmt.Sprintf("nil")
	}
}

// pushLoop pushes a loop context onto the stack.
func (b *builder) pushLoop(ctx loopContext) {
	b.loops = append(b.loops, ctx)
	if ctx.label != "" {
		b.labelMap[ctx.label] = &b.loops[len(b.loops)-1]
	}
}

// popLoop pops the current loop context.
func (b *builder) popLoop() {
	if len(b.loops) == 0 {
		return
	}
	top := b.loops[len(b.loops)-1]
	if top.label != "" {
		delete(b.labelMap, top.label)
	}
	b.loops = b.loops[:len(b.loops)-1]
}

// currentLoop returns the innermost loop context, or nil if not in a loop.
func (b *builder) currentLoop() *loopContext {
	if len(b.loops) == 0 {
		return nil
	}
	return &b.loops[len(b.loops)-1]
}

// lower processes all statements in the function body.
func (b *builder) lower() error {
	if b.fn.Body == nil {
		return nil
	}
	for _, stmt := range b.fn.Body.List {
		if err := b.lowerStmt(stmt); err != nil {
			return err
		}
	}
	return nil
}
