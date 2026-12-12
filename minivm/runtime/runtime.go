package runtime

import (
	"encoding/binary"
	"fmt"

	"minivm/isa"
)

// frame is the internal execution frame for a single function invocation.
type frame struct {
	module    *Module
	fn        FuncMeta
	ip        int // absolute position in module.Bytecode
	stack     []Value
	locals    []Value
	rets      []Value
	callDepth int
	tracer    Tracer
}

// ── Stack helpers ───────────────────────────────────────────────────

func (f *frame) push(v Value) {
	f.stack = append(f.stack, v)
}

func (f *frame) pop() (Value, error) {
	n := len(f.stack)
	if n == 0 {
		return Value{}, fmt.Errorf("stack underflow in %s at ip %d", f.fn.Name, f.ip-f.fn.Offset)
	}
	v := f.stack[n-1]
	f.stack = f.stack[:n-1]
	return v, nil
}

func (f *frame) top() (Value, error) {
	n := len(f.stack)
	if n == 0 {
		return Value{}, fmt.Errorf("stack underflow (top) in %s at ip %d", f.fn.Name, f.ip-f.fn.Offset)
	}
	return f.stack[n-1], nil
}

// ── Bytecode reading helpers (big-endian) ───────────────────────────

func (f *frame) readU8() (int, error) {
	code := f.module.Bytecode
	if f.ip >= len(code) {
		return 0, fmt.Errorf("read U8 past end of code at ip %d", f.ip)
	}
	v := int(code[f.ip])
	f.ip++
	return v, nil
}

func (f *frame) readU16() (int, error) {
	code := f.module.Bytecode
	if f.ip+2 > len(code) {
		return 0, fmt.Errorf("read U16 past end of code at ip %d", f.ip)
	}
	v := int(binary.BigEndian.Uint16(code[f.ip : f.ip+2]))
	f.ip += 2
	return v, nil
}

func (f *frame) readU24() (int, error) {
	code := f.module.Bytecode
	if f.ip+3 > len(code) {
		return 0, fmt.Errorf("read U24 past end of code at ip %d", f.ip)
	}
	v := int(code[f.ip])<<16 | int(code[f.ip+1])<<8 | int(code[f.ip+2])
	f.ip += 3
	return v, nil
}

func (f *frame) readRel16() (int, error) {
	code := f.module.Bytecode
	if f.ip+2 > len(code) {
		return 0, fmt.Errorf("read REL16 past end of code at ip %d", f.ip)
	}
	v := int(int16(binary.BigEndian.Uint16(code[f.ip : f.ip+2])))
	f.ip += 2
	return v, nil
}

// ── Operand decoding (for tracer) ───────────────────────────────────

// decodeOperands reads the operand values for the given opcode info starting at
// the given absolute position, WITHOUT advancing the frame's ip. Returns the
// decoded int values.
func decodeOperands(code []byte, pos int, info isa.Info) []int {
	args := make([]int, len(info.Args))
	p := pos
	for i, ak := range info.Args {
		switch ak {
		case isa.ArgU8:
			if p < len(code) {
				args[i] = int(code[p])
			}
			p++
		case isa.ArgU16:
			if p+2 <= len(code) {
				args[i] = int(binary.BigEndian.Uint16(code[p : p+2]))
			}
			p += 2
		case isa.ArgU24:
			if p+3 <= len(code) {
				args[i] = int(code[p])<<16 | int(code[p+1])<<8 | int(code[p+2])
			}
			p += 3
		case isa.ArgRel16:
			if p+2 <= len(code) {
				args[i] = int(int16(binary.BigEndian.Uint16(code[p : p+2])))
			}
			p += 2
		}
	}
	return args
}

// ── Public entry point ──────────────────────────────────────────────

// CallOption configures a Call invocation.
type CallOption func(*callOpts)

type callOpts struct {
	tracer Tracer
}

// WithTracer sets a per-call tracer instead of the global default.
func WithTracer(t Tracer) CallOption {
	return func(o *callOpts) { o.tracer = t }
}

// Call invokes a function by name from the given module. Arguments and the
// return value are plain Go types (int, int64, bool). Returns an error on
// any runtime fault (stack underflow, div by zero, unknown function, etc.).
func Call(mod *Module, funcName string, args ...interface{}) (interface{}, error) {
	fn, ok := mod.Funcs[funcName]
	if !ok {
		return nil, fmt.Errorf("function %q not found in module", funcName)
	}
	if len(args) != fn.Params {
		return nil, fmt.Errorf("function %q expects %d params, got %d", funcName, fn.Params, len(args))
	}

	opts := callOpts{tracer: GetTracer()}
	// No option args are passed here, but the infrastructure is ready.

	return callFunc(mod, fn, args, 0, opts.tracer)
}

// CallWith invokes a function with explicit options (e.g. a custom tracer).
func CallWith(mod *Module, funcName string, options []CallOption, args ...interface{}) (interface{}, error) {
	fn, ok := mod.Funcs[funcName]
	if !ok {
		return nil, fmt.Errorf("function %q not found in module", funcName)
	}
	if len(args) != fn.Params {
		return nil, fmt.Errorf("function %q expects %d params, got %d", funcName, fn.Params, len(args))
	}

	opts := callOpts{tracer: GetTracer()}
	for _, o := range options {
		o(&opts)
	}

	return callFunc(mod, fn, args, 0, opts.tracer)
}

// callFunc sets up a frame and runs a function. Shared by Call and VM_INVK.
func callFunc(mod *Module, fn FuncMeta, args []interface{}, depth int, tracer Tracer) (interface{}, error) {
	// Set up locals: params first, then zero-initialized remaining slots.
	locals := make([]Value, fn.Locals)
	for i, a := range args {
		locals[i] = toValue(a)
	}

	fr := &frame{
		module:    mod,
		fn:        fn,
		ip:        fn.Offset,
		stack:     make([]Value, 0, 16),
		locals:    locals,
		rets:      nil,
		callDepth: depth,
		tracer:    tracer,
	}

	// Fire OnCall.
	callArgs := make([]Value, len(args))
	for i, a := range args {
		callArgs[i] = toValue(a)
	}
	tracer.OnCall(fn.Name, fn.FuncID, callArgs, depth)

	if err := run(fr); err != nil {
		tracer.OnError(err)
		return nil, err
	}

	// Return value: the last element of rets, or nil.
	result := NilVal()
	if len(fr.rets) > 0 {
		result = fr.rets[len(fr.rets)-1]
	}

	tracer.OnReturn(fn.Name, fn.FuncID, result, depth)

	return fromValue(result), nil
}

// ── Fetch-decode-execute loop ───────────────────────────────────────

func run(fr *frame) error {
	code := fr.module.Bytecode
	endIP := fr.fn.Offset + fr.fn.Length

	for fr.ip < endIP {
		if fr.ip < 0 || fr.ip >= len(code) {
			return fmt.Errorf("ip %d out of bounds [0, %d) in %s", fr.ip, len(code), fr.fn.Name)
		}

		// Decode the semantic opcode via the module's decode table.
		wireByte := code[fr.ip]
		semByte := fr.module.Decode[wireByte]
		if semByte == 0xFF {
			return fmt.Errorf("invalid opcode wire byte 0x%02x at ip %d in %s", wireByte, fr.ip, fr.fn.Name)
		}
		op := isa.Op(semByte)
		info := isa.Lookup(op)

		// Decode operands for the tracer (without advancing ip).
		traceArgs := decodeOperands(code, fr.ip+1, info)

		// Capture raw operand bytes (everything between the opcode byte and the
		// next instruction) for the tracer's "raw" field.
		instrLen := 1
		for _, ak := range info.Args {
			switch ak {
			case isa.ArgU8:
				instrLen++
			case isa.ArgU16, isa.ArgRel16:
				instrLen += 2
			case isa.ArgU24:
				instrLen += 3
			}
		}
		var rawOps []byte
		if instrLen > 1 && fr.ip+instrLen <= len(code) {
			rawOps = make([]byte, instrLen-1)
			copy(rawOps, code[fr.ip+1:fr.ip+instrLen])
		}

		// Fire OnStep BEFORE execution with the pre-state.
		fr.tracer.OnStep(&Frame{
			FunctionName: fr.fn.Name,
			FuncID:       fr.fn.FuncID,
			IP:           fr.ip - fr.fn.Offset,
			WireByte:     wireByte,
			RawOperands:  rawOps,
			Stack:        copyStack(fr.stack),
			Locals:       copyStack(fr.locals),
			CallDepth:    fr.callDepth,
		}, op, traceArgs)

		// Advance ip past the opcode byte. Operand reads advance it further.
		fr.ip++

		// Execute.
		switch op {
		case isa.VM_IMM:
			idx, err := fr.readU24()
			if err != nil {
				return err
			}
			ci := fr.fn.ConstOff + idx
			if ci < 0 || ci >= len(fr.module.Consts) {
				return fmt.Errorf("const index %d out of range in %s", ci, fr.fn.Name)
			}
			fr.push(fr.module.Consts[ci])

		case isa.VM_LDL:
			idx, err := fr.readU24()
			if err != nil {
				return err
			}
			if idx < 0 || idx >= len(fr.locals) {
				return fmt.Errorf("local index %d out of range (have %d) in %s", idx, len(fr.locals), fr.fn.Name)
			}
			fr.push(fr.locals[idx])

		case isa.VM_STL:
			idx, err := fr.readU24()
			if err != nil {
				return err
			}
			if idx < 0 || idx >= len(fr.locals) {
				return fmt.Errorf("local index %d out of range (have %d) in %s", idx, len(fr.locals), fr.fn.Name)
			}
			v, err := fr.pop()
			if err != nil {
				return err
			}
			fr.locals[idx] = v

		case isa.VM_DROP:
			if _, err := fr.pop(); err != nil {
				return err
			}

		case isa.VM_COPY:
			v, err := fr.top()
			if err != nil {
				return err
			}
			fr.push(v)

		// ── Arithmetic ──────────────────────────────────────────

		case isa.VM_SUMI:
			b, err := fr.pop()
			if err != nil {
				return err
			}
			a, err := fr.pop()
			if err != nil {
				return err
			}
			fr.push(IntVal(a.I64 + b.I64))

		case isa.VM_DIFI:
			b, err := fr.pop()
			if err != nil {
				return err
			}
			a, err := fr.pop()
			if err != nil {
				return err
			}
			fr.push(IntVal(a.I64 - b.I64))

		case isa.VM_PRDI:
			b, err := fr.pop()
			if err != nil {
				return err
			}
			a, err := fr.pop()
			if err != nil {
				return err
			}
			fr.push(IntVal(a.I64 * b.I64))

		case isa.VM_QUOI:
			b, err := fr.pop()
			if err != nil {
				return err
			}
			a, err := fr.pop()
			if err != nil {
				return err
			}
			if b.I64 == 0 {
				return fmt.Errorf("division by zero in %s at ip %d", fr.fn.Name, fr.ip-fr.fn.Offset)
			}
			fr.push(IntVal(a.I64 / b.I64))

		case isa.VM_REMI:
			b, err := fr.pop()
			if err != nil {
				return err
			}
			a, err := fr.pop()
			if err != nil {
				return err
			}
			if b.I64 == 0 {
				return fmt.Errorf("modulo by zero in %s at ip %d", fr.fn.Name, fr.ip-fr.fn.Offset)
			}
			fr.push(IntVal(a.I64 % b.I64))

		case isa.VM_NEGI:
			a, err := fr.pop()
			if err != nil {
				return err
			}
			fr.push(IntVal(-a.I64))

		// ── Comparison ──────────────────────────────────────────

		case isa.VM_TEQ:
			b, err := fr.pop()
			if err != nil {
				return err
			}
			a, err := fr.pop()
			if err != nil {
				return err
			}
			fr.push(BoolVal(valEqual(a, b)))

		case isa.VM_TNE:
			b, err := fr.pop()
			if err != nil {
				return err
			}
			a, err := fr.pop()
			if err != nil {
				return err
			}
			fr.push(BoolVal(!valEqual(a, b)))

		case isa.VM_TLT:
			b, err := fr.pop()
			if err != nil {
				return err
			}
			a, err := fr.pop()
			if err != nil {
				return err
			}
			fr.push(BoolVal(a.I64 < b.I64))

		case isa.VM_TLE:
			b, err := fr.pop()
			if err != nil {
				return err
			}
			a, err := fr.pop()
			if err != nil {
				return err
			}
			fr.push(BoolVal(a.I64 <= b.I64))

		case isa.VM_TGT:
			b, err := fr.pop()
			if err != nil {
				return err
			}
			a, err := fr.pop()
			if err != nil {
				return err
			}
			fr.push(BoolVal(a.I64 > b.I64))

		case isa.VM_TGE:
			b, err := fr.pop()
			if err != nil {
				return err
			}
			a, err := fr.pop()
			if err != nil {
				return err
			}
			fr.push(BoolVal(a.I64 >= b.I64))

		// ── Boolean logic ───────────────────────────────────────

		case isa.VM_LNOT:
			a, err := fr.pop()
			if err != nil {
				return err
			}
			fr.push(BoolVal(!a.B))

		case isa.VM_LAND:
			b, err := fr.pop()
			if err != nil {
				return err
			}
			a, err := fr.pop()
			if err != nil {
				return err
			}
			fr.push(BoolVal(a.B && b.B))

		case isa.VM_LOR:
			b, err := fr.pop()
			if err != nil {
				return err
			}
			a, err := fr.pop()
			if err != nil {
				return err
			}
			fr.push(BoolVal(a.B || b.B))

		// ── Control flow ────────────────────────────────────────

		case isa.VM_GOTO:
			rel16, err := fr.readRel16()
			if err != nil {
				return err
			}
			// ip is already past the full 3-byte instruction.
			fr.ip += rel16

		case isa.VM_BRT:
			rel16, err := fr.readRel16()
			if err != nil {
				return err
			}
			cond, err := fr.pop()
			if err != nil {
				return err
			}
			if cond.B {
				fr.ip += rel16
			}

		case isa.VM_BRF:
			rel16, err := fr.readRel16()
			if err != nil {
				return err
			}
			cond, err := fr.pop()
			if err != nil {
				return err
			}
			if !cond.B {
				fr.ip += rel16
			}

		// ── Misc ────────────────────────────────────────────────

		case isa.VM_IDLE:
			// nop — ip already advanced past the 1-byte instruction.

		case isa.VM_STOP:
			return nil

		// ── Calls ───────────────────────────────────────────────

		case isa.VM_INVK:
			funcID, err := fr.readU16()
			if err != nil {
				return err
			}
			argc, err := fr.readU8()
			if err != nil {
				return err
			}

			callee, ok := fr.module.FuncByID(funcID)
			if !ok {
				return fmt.Errorf("unknown function id %d in %s", funcID, fr.fn.Name)
			}

			// Pop argc arguments (they were pushed left-to-right, so pop in reverse).
			callArgs := make([]interface{}, argc)
			for i := argc - 1; i >= 0; i-- {
				v, err := fr.pop()
				if err != nil {
					return err
				}
				callArgs[i] = fromValue(v)
			}

			result, err := callFunc(fr.module, callee, callArgs, fr.callDepth+1, fr.tracer)
			if err != nil {
				return err
			}

			// Push the return value if the callee returns one.
			if callee.Returns > 0 && result != nil {
				fr.push(toValue(result))
			}

		case isa.VM_BACK:
			nret, err := fr.readU8()
			if err != nil {
				return err
			}
			fr.rets = make([]Value, nret)
			for i := nret - 1; i >= 0; i-- {
				v, err := fr.pop()
				if err != nil {
					return err
				}
				fr.rets[i] = v
			}
			return nil

		default:
			return fmt.Errorf("unimplemented opcode %d in %s at ip %d", op, fr.fn.Name, fr.ip-fr.fn.Offset)
		}
	}

	return nil
}

// valEqual compares two values for equality (supports both int and bool).
func valEqual(a, b Value) bool {
	if a.Kind != b.Kind {
		return false
	}
	switch a.Kind {
	case KindInt:
		return a.I64 == b.I64
	case KindBool:
		return a.B == b.B
	default:
		return true // nil == nil
	}
}

// copyStack returns a shallow copy of a Value slice.
func copyStack(vs []Value) []Value {
	if len(vs) == 0 {
		return nil
	}
	out := make([]Value, len(vs))
	copy(out, vs)
	return out
}
