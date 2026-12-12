package main

import (
	"errors"
	"io"

	"minivm/corpus"
)

// Config is one obfuscation configuration of the dataset grid.
type Config struct {
	Name   string             // directory name, e.g. "plain", "junk+permute", "full"
	Passes []string           // pass names in pipeline order; empty for plain
	Params map[string]float64 // pass parameters, recorded in the manifest
}

// allConfigs is the 32-config grid, in generation order.
// Pass order follows the pipeline: shuffle → junk → bogus → noise → opaque → subst → transpose → flatten → encode → permute.
var allConfigs = []Config{
	// Plain — T1 reference.
	{Name: "plain"},

	// === Original singles — each pass in isolation ===
	{Name: "junk", Passes: []string{"junk"}, Params: map[string]float64{"junk_density": 0.3}},
	{Name: "opaque", Passes: []string{"opaque"}, Params: map[string]float64{"opaque_prob": 0.5}},
	{Name: "flatten", Passes: []string{"flatten"}},
	{Name: "encode", Passes: []string{"encode"}, Params: map[string]float64{"encode_prob": 0.5}},
	{Name: "permute", Passes: []string{"permute"}},

	// === New pass singles ===
	{Name: "shuffle", Passes: []string{"shuffle"}},
	{Name: "subst", Passes: []string{"subst"}, Params: map[string]float64{"subst_prob": 0.5}},
	{Name: "noise", Passes: []string{"noise"}, Params: map[string]float64{"noise_density": 0.2}},
	{Name: "transpose", Passes: []string{"transpose"}},
	{Name: "bogus", Passes: []string{"bogus"}, Params: map[string]float64{"bogus_density": 0.08}},

	// === Cumulative chain (original) ===
	{Name: "junk+opaque", Passes: []string{"junk", "opaque"},
		Params: map[string]float64{"junk_density": 0.3, "opaque_prob": 0.5}},
	{Name: "junk+opaque+flatten", Passes: []string{"junk", "opaque", "flatten"},
		Params: map[string]float64{"junk_density": 0.3, "opaque_prob": 0.5}},
	{Name: "junk+opaque+flatten+encode", Passes: []string{"junk", "opaque", "flatten", "encode"},
		Params: map[string]float64{"junk_density": 0.3, "opaque_prob": 0.5, "encode_prob": 0.5}},
	{Name: "full", Passes: []string{"junk", "opaque", "flatten", "encode", "permute"},
		Params: map[string]float64{"junk_density": 0.3, "opaque_prob": 0.5, "encode_prob": 0.5}},

	// === P-anchored pairs — T2 ablation (original) ===
	{Name: "junk+permute", Passes: []string{"junk", "permute"},
		Params: map[string]float64{"junk_density": 0.3}},
	{Name: "opaque+permute", Passes: []string{"opaque", "permute"},
		Params: map[string]float64{"opaque_prob": 0.5}},
	{Name: "flatten+permute", Passes: []string{"flatten", "permute"}},
	{Name: "encode+permute", Passes: []string{"encode", "permute"},
		Params: map[string]float64{"encode_prob": 0.5}},

	// === New P-anchored pairs — T2 ablation with new passes ===
	{Name: "shuffle+permute", Passes: []string{"shuffle", "permute"}},
	{Name: "subst+permute", Passes: []string{"subst", "permute"},
		Params: map[string]float64{"subst_prob": 0.5}},
	{Name: "transpose+permute", Passes: []string{"transpose", "permute"}},

	// === J-anchored pairs — T3 ablation (original) ===
	{Name: "junk+flatten", Passes: []string{"junk", "flatten"},
		Params: map[string]float64{"junk_density": 0.3}},
	{Name: "junk+encode", Passes: []string{"junk", "encode"},
		Params: map[string]float64{"junk_density": 0.3, "encode_prob": 0.5}},

	// === Interaction probes — separate encode×opaque from encode×flatten ===
	{Name: "junk+opaque+encode", Passes: []string{"junk", "opaque", "encode"},
		Params: map[string]float64{"junk_density": 0.3, "opaque_prob": 0.5, "encode_prob": 0.5}},
	{Name: "junk+flatten+encode", Passes: []string{"junk", "flatten", "encode"},
		Params: map[string]float64{"junk_density": 0.3, "encode_prob": 0.5}},

	// === New T3 ablation — dummy detection difficulty ===
	{Name: "junk+bogus", Passes: []string{"junk", "bogus"},
		Params: map[string]float64{"junk_density": 0.3, "bogus_density": 0.08}},
	{Name: "junk+noise", Passes: []string{"junk", "noise"},
		Params: map[string]float64{"junk_density": 0.3, "noise_density": 0.2}},
	{Name: "junk+bogus+noise", Passes: []string{"junk", "bogus", "noise"},
		Params: map[string]float64{"junk_density": 0.3, "bogus_density": 0.08, "noise_density": 0.2}},

	// === Dispatcher trade-off: the linear if-chain dispatcher (O(blocks) per
	// transition) instead of the default binary search; much slower, kept to
	// measure what the extra runtime buys in protection.
	{Name: "flatten@chain", Passes: []string{"flatten"},
		Params: map[string]float64{"dispatch_chain": 1}},
	{Name: "full@chain", Passes: []string{"junk", "opaque", "flatten", "encode", "permute"},
		Params: map[string]float64{"junk_density": 0.3, "opaque_prob": 0.5, "encode_prob": 0.5, "dispatch_chain": 1}},

	// === Extended full — all 10 passes ===
	{Name: "full_extended", Passes: []string{"shuffle", "junk", "bogus", "noise", "opaque", "subst", "transpose", "flatten", "encode", "permute"},
		Params: map[string]float64{"junk_density": 0.3, "bogus_density": 0.02, "noise_density": 0.1, "opaque_prob": 0.5, "subst_prob": 0.5, "encode_prob": 0.5}},
}

// Seeded reports whether builds of this config depend on the build seed.
// plain is deterministic and is built once (seed index 0 only).
func (c Config) Seeded() bool { return len(c.Passes) > 0 }

// Build is one compiled module: a corpus function under one config and seed.
type Build interface {
	// Labels returns the content of labels.json for this build.
	Labels() ([]byte, error)
	// Run executes the entry function on args with the JSONL tracer writing
	// to trace. It returns the result (bool as 0/1) and the number of
	// executed instructions. Exceeding maxSteps must be an error, never a
	// truncated trace.
	Run(args []int64, trace io.Writer, maxSteps int) (result int64, steps int, err error)
}

// Backend compiles corpus functions. The real implementation links the
// compiler pipeline and the runtime in-process; tests use a fake.
type Backend interface {
	// ISAHash identifies the instruction set the backend compiles for.
	ISAHash() string
	// Compile builds entry with the passes of cfg. buildSeed is the only
	// source of randomness; the same (entry, cfg, buildSeed) must yield a
	// byte-identical build.
	Compile(entry corpus.CorpusEntry, cfg Config, buildSeed int64) (Build, error)
}

// newBackend constructs the backend used by the CLI. It is replaced by
// backend_minivm.go (func init) once the compiler pipeline and runtime exist:
//
//	pipeline.Compile(source, entry.Name, cfg.Passes, cfg.Params, buildSeed) -> blob + labels
//	runtime.RegisterModule(blob); runtime.Call(entry.Name, args) with
//	runtime.NewJSONLTracer(trace) installed
var newBackend = func() (Backend, error) {
	return nil, errors.New("datagen: no VM backend linked (add backend_minivm.go that sets newBackend)")
}
