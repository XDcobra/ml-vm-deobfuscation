// Command nativerun loads one exported build (datagen export) and runs its entry function on one
// or all input vectors with the production no-op tracer. It is the target binary of the
// native-trace pilot (ADR-033): built for linux/arm64 with and without symbols and executed under
// a QEMU TCG plugin. With -vmtrace it also writes the VM-level JSONL trace (ground truth only; that
// run is never the one traced natively).
//
//	nativerun -build ../native_pilot/builds/gcd/full/seed=0 -input 4
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"minivm/runtime"
)

type buildMeta struct {
	Entry  string    `json:"entry"`
	Inputs [][]int64 `json:"inputs"`
}

func main() {
	dir := flag.String("build", "", "exported build directory")
	input := flag.Int("input", -1, "input index (-1: all inputs in order)")
	vmtrace := flag.String("vmtrace", "", "write the VM-level JSONL trace to this file")
	flag.Parse()
	if err := run(*dir, *input, *vmtrace); err != nil {
		fmt.Fprintln(os.Stderr, "nativerun:", err)
		os.Exit(1)
	}
}

func run(dir string, input int, vmtrace string) error {
	blob, err := os.ReadFile(filepath.Join(dir, "module.bin"))
	if err != nil {
		return err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "build.json"))
	if err != nil {
		return err
	}
	var meta buildMeta
	if err := json.Unmarshal(raw, &meta); err != nil {
		return err
	}
	mod, err := runtime.RegisterModule(blob)
	if err != nil {
		return err
	}
	var opts []runtime.CallOption
	var jt *runtime.JSONLTracer
	if vmtrace != "" {
		f, err := os.Create(vmtrace)
		if err != nil {
			return err
		}
		defer f.Close()
		jt = runtime.NewJSONLTracer(f)
		opts = append(opts, runtime.WithTracer(jt))
	}
	idx := []int{input}
	if input < 0 {
		idx = idx[:0]
		for i := range meta.Inputs {
			idx = append(idx, i)
		}
	}
	for _, i := range idx {
		args := make([]interface{}, len(meta.Inputs[i]))
		for k, a := range meta.Inputs[i] {
			args[k] = a
		}
		out, err := runtime.CallWith(mod, meta.Entry, opts, args...)
		if err != nil {
			return fmt.Errorf("input %d: %w", i, err)
		}
		fmt.Printf("input=%d result=%v\n", i, out)
	}
	if jt != nil {
		return jt.Flush()
	}
	return nil
}
