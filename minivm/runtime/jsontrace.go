package runtime

import (
	"bufio"
	"encoding/hex"
	"io"
	"strconv"

	"minivm/ir"
	"minivm/isa"
)

// JSONLTracer writes one JSON object per trace event to an io.Writer.
//
// Event shapes:
//
//	{"type":"step","fn":"gcd","ip":4,"op":16,"args":[0],"stack":[48,36],"locals":[48,36],"depth":0}
//	{"type":"call","fn":"gcd","args":[48,36],"depth":0}
//	{"type":"return","fn":"gcd","result":12,"depth":0}
//	{"type":"error","msg":"..."}
//
// Ints are JSON numbers (full int64), bools are true/false, nil is null.
// Stack and locals are serialized inside OnStep, so every line is an
// independent snapshot and later mutation of the frame cannot alter it.
// Output is hand-encoded with a fixed key order, so it is byte-deterministic.
type JSONLTracer struct {
	w     *bufio.Writer
	buf   []byte
	lite  int // 0 = full snapshots; N > 0 = keep only the top N stack entries / first N locals
	steps int
	err   error
}

// NewJSONLTracer returns a tracer that records full stack and locals snapshots.
func NewJSONLTracer(w io.Writer) *JSONLTracer {
	return &JSONLTracer{w: bufio.NewWriter(w)}
}

// NewJSONLTracerLite returns a tracer that caps the stack snapshot to its top
// n entries and the locals snapshot to its first n slots. Lite step events
// carry an extra "sp" field with the untruncated stack depth.
func NewJSONLTracerLite(w io.Writer, n int) *JSONLTracer {
	if n < 0 {
		n = 0
	}
	return &JSONLTracer{w: bufio.NewWriter(w), lite: n}
}

// Steps returns the number of step events written so far.
func (t *JSONLTracer) Steps() int { return t.steps }

// Flush writes buffered output and returns the first write error, if any.
// Call it once after the run; a trace is complete only if Flush returns nil.
func (t *JSONLTracer) Flush() error {
	if err := t.w.Flush(); err != nil && t.err == nil {
		t.err = err
	}
	return t.err
}

// OnStep records the state an instruction is about to consume.
func (t *JSONLTracer) OnStep(frame *Frame, op isa.Op, args []int) {
	t.steps++
	b := t.buf[:0]
	b = append(b, `{"type":"step","fn":`...)
	b = strconv.AppendQuote(b, frame.FunctionName)
	b = append(b, `,"fid":`...)
	b = strconv.AppendInt(b, int64(frame.FuncID), 10)
	b = append(b, `,"ip":`...)
	b = strconv.AppendInt(b, int64(frame.IP), 10)
	b = append(b, `,"op":`...)
	b = strconv.AppendUint(b, uint64(frame.WireByte), 10)
	b = append(b, `,"raw":"`...)
	b = append(b, hex.EncodeToString(frame.RawOperands)...)
	b = append(b, '"')
	b = append(b, `,"args":[`...)
	for i, a := range args {
		if i > 0 {
			b = append(b, ',')
		}
		b = strconv.AppendInt(b, int64(a), 10)
	}
	b = append(b, ']')

	stack, locals := frame.Stack, frame.Locals
	if t.lite > 0 {
		b = append(b, `,"sp":`...)
		b = strconv.AppendInt(b, int64(len(stack)), 10)
		if len(stack) > t.lite {
			stack = stack[len(stack)-t.lite:]
		}
		if len(locals) > t.lite {
			locals = locals[:t.lite]
		}
	}
	b = append(b, `,"stack":`...)
	b = appendValues(b, stack)
	b = append(b, `,"locals":`...)
	b = appendValues(b, locals)
	b = append(b, `,"depth":`...)
	b = strconv.AppendInt(b, int64(frame.CallDepth), 10)
	b = append(b, '}', '\n')
	t.write(b)
}

// OnCall records a function entry.
func (t *JSONLTracer) OnCall(fnName string, funcID int, args []Value, depth int) {
	b := t.buf[:0]
	b = append(b, `{"type":"call","fn":`...)
	b = strconv.AppendQuote(b, fnName)
	b = append(b, `,"fid":`...)
	b = strconv.AppendInt(b, int64(funcID), 10)
	b = append(b, `,"args":`...)
	b = appendValues(b, args)
	b = append(b, `,"depth":`...)
	b = strconv.AppendInt(b, int64(depth), 10)
	b = append(b, '}', '\n')
	t.write(b)
}

// OnReturn records a function exit.
func (t *JSONLTracer) OnReturn(fnName string, funcID int, result Value, depth int) {
	b := t.buf[:0]
	b = append(b, `{"type":"return","fn":`...)
	b = strconv.AppendQuote(b, fnName)
	b = append(b, `,"fid":`...)
	b = strconv.AppendInt(b, int64(funcID), 10)
	b = append(b, `,"result":`...)
	b = appendValue(b, result)
	b = append(b, `,"depth":`...)
	b = strconv.AppendInt(b, int64(depth), 10)
	b = append(b, '}', '\n')
	t.write(b)
}

// OnError records a VM error.
func (t *JSONLTracer) OnError(err error) {
	msg := ""
	if err != nil {
		msg = err.Error()
	}
	b := t.buf[:0]
	b = append(b, `{"type":"error","msg":`...)
	b = strconv.AppendQuote(b, msg)
	b = append(b, '}', '\n')
	t.write(b)
}

func (t *JSONLTracer) write(b []byte) {
	t.buf = b
	if t.err != nil {
		return
	}
	if _, err := t.w.Write(b); err != nil {
		t.err = err
	}
}

func appendValues(b []byte, vs []Value) []byte {
	b = append(b, '[')
	for i, v := range vs {
		if i > 0 {
			b = append(b, ',')
		}
		b = appendValue(b, v)
	}
	return append(b, ']')
}

// appendValue encodes one value. The kind is compared through ir.ValueKind so
// this compiles whether runtime.Value aliases ir.Value or mirrors it.
func appendValue(b []byte, v Value) []byte {
	switch ir.ValueKind(v.Kind) {
	case ir.Int:
		return strconv.AppendInt(b, v.I64, 10)
	case ir.Bool:
		return strconv.AppendBool(b, v.B)
	default:
		return append(b, "null"...)
	}
}
