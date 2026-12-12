package runtime

import (
	"fmt"
	"io"
	"strings"
	"sync"

	"minivm/isa"
)

// Frame is a read-only snapshot of interpreter state passed to the tracer.
// The tracer must not mutate its contents. Stack and Locals are live slices
// at the moment of the call; the tracer should copy them if retention is needed.
type Frame struct {
	FunctionName string
	FuncID       int    // numeric function index in the module
	IP           int    // function-relative instruction pointer
	WireByte     byte   // physical opcode byte from the bytecode stream
	RawOperands  []byte // raw operand bytes (after the opcode byte, before next instruction)
	Stack        []Value
	Locals       []Value
	CallDepth    int
}

// Tracer is the interface for observing VM execution. OnStep fires BEFORE
// the instruction executes (unlike the reference product which fires after).
type Tracer interface {
	OnStep(frame *Frame, op isa.Op, args []int)
	OnCall(fnName string, funcID int, args []Value, depth int)
	OnReturn(fnName string, funcID int, result Value, depth int)
	OnError(err error)
}

// ── NoOpTracer ──────────────────────────────────────────────────────

// NoOpTracer is a Tracer that does nothing.
type NoOpTracer struct{}

func (NoOpTracer) OnStep(*Frame, isa.Op, []int)  {}
func (NoOpTracer) OnCall(string, int, []Value, int)   {}
func (NoOpTracer) OnReturn(string, int, Value, int)   {}
func (NoOpTracer) OnError(error)                 {}

// ── LogTracer ───────────────────────────────────────────────────────

// LogTracer writes human-readable trace output to an io.Writer.
type LogTracer struct {
	w io.Writer
}

// NewLogTracer returns a LogTracer writing to w.
func NewLogTracer(w io.Writer) *LogTracer {
	return &LogTracer{w: w}
}

func (t *LogTracer) OnStep(frame *Frame, op isa.Op, args []int) {
	info := isa.Lookup(op)
	argStrs := make([]string, len(args))
	for i, a := range args {
		argStrs[i] = fmt.Sprintf("%d", a)
	}
	fmt.Fprintf(t.w, "[%s#%d ip=%d depth=%d] %s(%s) stack=%v locals=%v\n",
		frame.FunctionName, frame.FuncID, frame.IP, frame.CallDepth,
		info.Mnemonic, strings.Join(argStrs, ","),
		formatValues(frame.Stack), formatValues(frame.Locals))
}

func (t *LogTracer) OnCall(fnName string, funcID int, args []Value, depth int) {
	fmt.Fprintf(t.w, "CALL %s#%d(%v) depth=%d\n", fnName, funcID, formatValues(args), depth)
}

func (t *LogTracer) OnReturn(fnName string, funcID int, result Value, depth int) {
	fmt.Fprintf(t.w, "RETURN %s#%d -> %v depth=%d\n", fnName, funcID, formatValue(result), depth)
}

func (t *LogTracer) OnError(err error) {
	fmt.Fprintf(t.w, "ERROR: %v\n", err)
}

func formatValues(vs []Value) string {
	parts := make([]string, len(vs))
	for i, v := range vs {
		parts[i] = formatValue(v)
	}
	return "[" + strings.Join(parts, " ") + "]"
}

func formatValue(v Value) string {
	switch v.Kind {
	case KindInt:
		return fmt.Sprintf("%d", v.I64)
	case KindBool:
		return fmt.Sprintf("%t", v.B)
	default:
		return "nil"
	}
}

// ── Global default tracer ───────────────────────────────────────────

var (
	defaultTracerMu sync.RWMutex
	defaultTracer   Tracer = NoOpTracer{}
)

// SetTracer sets the global default tracer.
func SetTracer(t Tracer) {
	defaultTracerMu.Lock()
	defaultTracer = t
	defaultTracerMu.Unlock()
}

// GetTracer returns the global default tracer.
func GetTracer() Tracer {
	defaultTracerMu.RLock()
	defer defaultTracerMu.RUnlock()
	return defaultTracer
}
