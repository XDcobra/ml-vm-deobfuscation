// Package runtime implements the minivm bytecode interpreter, module loader,
// and tracing infrastructure. The VM executes a stack-based ISA defined in
// minivm/isa over int64 and bool values.
package runtime

// ValueKind tags the payload of a runtime Value.
type ValueKind int

const (
	KindInt  ValueKind = 0
	KindBool ValueKind = 1
	KindNil  ValueKind = 2
)

// Value is a typed runtime value on the VM stack or in a local slot.
type Value struct {
	Kind ValueKind
	I64  int64
	B    bool
}

// IntVal creates an integer Value.
func IntVal(v int64) Value { return Value{Kind: KindInt, I64: v} }

// BoolVal creates a boolean Value.
func BoolVal(v bool) Value { return Value{Kind: KindBool, B: v} }

// NilVal returns a nil-kinded Value.
func NilVal() Value { return Value{Kind: KindNil} }

// Int returns the int64 payload.
func (v Value) Int() int64 { return v.I64 }

// Bool returns the bool payload.
func (v Value) Bool() bool { return v.B }

// toValue converts a Go interface{} to a runtime Value.
func toValue(x interface{}) Value {
	switch v := x.(type) {
	case int:
		return IntVal(int64(v))
	case int64:
		return IntVal(v)
	case int32:
		return IntVal(int64(v))
	case bool:
		return BoolVal(v)
	case Value:
		return v
	default:
		return NilVal()
	}
}

// fromValue converts a runtime Value back to a Go interface{}.
func fromValue(v Value) interface{} {
	switch v.Kind {
	case KindInt:
		return v.I64
	case KindBool:
		return v.B
	default:
		return nil
	}
}
