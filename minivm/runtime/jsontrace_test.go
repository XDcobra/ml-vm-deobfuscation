package runtime

import (
	"bytes"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"minivm/ir"
	"minivm/isa"
)

var _ Tracer = (*JSONLTracer)(nil)

func intV(v int64) Value { return Value{Kind: ValueKind(ir.Int), I64: v} }
func boolV(v bool) Value { return Value{Kind: ValueKind(ir.Bool), B: v} }

func TestJSONLTracerEvents(t *testing.T) {
	var buf bytes.Buffer
	tr := NewJSONLTracer(&buf)
	frame := &Frame{FunctionName: "gcd", FuncID: 0, IP: 4, WireByte: 16, RawOperands: []byte{0x00, 0x01, 0x02}, Stack: []Value{intV(48), intV(36)}, Locals: []Value{intV(48), boolV(true)}}
	tr.OnCall("gcd", 0, []Value{intV(48), intV(36)}, 0)
	tr.OnStep(frame, isa.Op(16), []int{0})
	// The snapshot must not change when the VM mutates the frame afterwards.
	frame.Stack[0] = intV(-1)
	tr.OnStep(&Frame{FunctionName: "gcd", FuncID: 0, IP: 5, WireByte: 3, CallDepth: 1}, isa.Op(3), nil)
	tr.OnReturn("gcd", 0, intV(-9223372036854775808), 0)
	tr.OnError(errors.New(`bad "thing"`))
	if err := tr.Flush(); err != nil {
		t.Fatal(err)
	}
	want := []string{
		`{"type":"call","fn":"gcd","fid":0,"args":[48,36],"depth":0}`,
		`{"type":"step","fn":"gcd","fid":0,"ip":4,"op":16,"raw":"000102","args":[0],"stack":[48,36],"locals":[48,true],"depth":0}`,
		`{"type":"step","fn":"gcd","fid":0,"ip":5,"op":3,"raw":"","args":[],"stack":[],"locals":[],"depth":1}`,
		`{"type":"return","fn":"gcd","fid":0,"result":-9223372036854775808,"depth":0}`,
		`{"type":"error","msg":"bad \"thing\""}`,
	}
	got := strings.Split(strings.TrimSuffix(buf.String(), "\n"), "\n")
	if len(got) != len(want) {
		t.Fatalf("got %d lines, want %d:\n%s", len(got), len(want), buf.String())
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("line %d:\n got %s\nwant %s", i, got[i], want[i])
		}
		var v map[string]any
		if err := json.Unmarshal([]byte(got[i]), &v); err != nil {
			t.Errorf("line %d is not valid JSON: %v", i, err)
		}
	}
	if tr.Steps() != 2 {
		t.Errorf("Steps() = %d, want 2", tr.Steps())
	}
}

func TestJSONLTracerLite(t *testing.T) {
	var buf bytes.Buffer
	tr := NewJSONLTracerLite(&buf, 2)
	tr.OnStep(&Frame{FunctionName: "f", WireByte: 1, RawOperands: []byte{0xab}, Stack: []Value{intV(1), intV(2), intV(3)}, Locals: []Value{intV(7), intV(8), intV(9)}}, isa.Op(1), []int{2})
	if err := tr.Flush(); err != nil {
		t.Fatal(err)
	}
	want := `{"type":"step","fn":"f","fid":0,"ip":0,"op":1,"raw":"ab","args":[2],"sp":3,"stack":[2,3],"locals":[7,8],"depth":0}` + "\n"
	if buf.String() != want {
		t.Errorf("got %swant %s", buf.String(), want)
	}
}
