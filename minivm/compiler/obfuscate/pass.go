package obfuscate

import (
	"crypto/sha256"
	"encoding/binary"
	"math/rand"
	"strings"

	"minivm/ir"
	"minivm/isa"
)

// Pass is the interface every obfuscation pass implements.
type Pass interface {
	// Name returns the pass identifier (e.g. "junk", "opaque", "flatten").
	Name() string
	// Apply transforms the function IRs in place. It receives its own
	// deterministic RNG and the shared labels accumulator.
	Apply(fns []*ir.FunctionIR, rng *rand.Rand, labels *Labels) error
}

// derivePassSeed produces a deterministic, independent seed for each pass
// from the build seed and pass name: SHA-256(seed || pass_name)[:8] as int64.
func derivePassSeed(buildSeed int64, passName string) int64 {
	h := sha256.New()
	var buf [8]byte
	binary.BigEndian.PutUint64(buf[:], uint64(buildSeed))
	h.Write(buf[:])
	h.Write([]byte(passName))
	sum := h.Sum(nil)
	return int64(binary.BigEndian.Uint64(sum[:8]))
}

// RunPipeline applies passes in order to the function IRs, giving each its own
// independent RNG derived from the build seed and pass name. Returns the
// accumulated labels.
func RunPipeline(fns []*ir.FunctionIR, passes []Pass, seed int64) (*Labels, error) {
	labels := NewLabels(seed, "")

	// Record pass names and set tier/config.
	names := make([]string, len(passes))
	for i, p := range passes {
		names[i] = p.Name()
	}
	labels.Passes = names
	if len(passes) > 0 {
		labels.Tier = "T2"
		labels.Config = strings.Join(passLetters(names), "+")
	}

	// Initialize function labels with original IR metadata and snapshot ir_true
	// before any obfuscation passes modify the IR.
	for i, fn := range fns {
		fl := labels.GetFunctionLabels(fn.Name, i)
		fl.Params = fn.NumParams
		fl.Locals = fn.NumLocals
		fl.Returns = 1 // default; can be overridden

		// Snapshot the unobfuscated instruction list for T1 ground truth.
		fl.IRTrue = make([]IRTrueEntry, len(fn.Instrs))
		for j, instr := range fn.Instrs {
			info := isa.Lookup(instr.Op)
			entry := IRTrueEntry{
				UID:      instr.UID,
				Op:       info.Mnemonic,
				Operands: make([]int, len(instr.Operands)),
			}
			copy(entry.Operands, instr.Operands)
			// For VM_IMM, resolve the constant value.
			if instr.Op == isa.VM_IMM && len(instr.Operands) > 0 {
				ci := instr.Operands[0]
				if ci >= 0 && ci < len(fn.Constants) {
					v := fn.Constants[ci].I64
					if fn.Constants[ci].Kind == ir.Bool && fn.Constants[ci].B {
						v = 1
					}
					entry.Imm = int64Ptr(v)
				}
			}
			fl.IRTrue[j] = entry
		}
	}

	// Run each pass with its own RNG.
	for _, p := range passes {
		passSeed := derivePassSeed(seed, p.Name())
		rng := rand.New(rand.NewSource(passSeed))
		if err := p.Apply(fns, rng, labels); err != nil {
			return nil, err
		}
	}

	return labels, nil
}

// passLetters maps pass names to their single-letter config IDs.
func passLetters(names []string) []string {
	m := map[string]string{
		"shuffle":  "L",
		"junk":     "J",
		"bogus":    "B",
		"noise":    "N",
		"opaque":   "O",
		"subst":    "S",
		"flatten":  "F",
		"encode":   "E",
		"permute":  "P",
		"transpose": "T",
		"encrypt":   "X",
	}
	out := make([]string, 0, len(names))
	for _, n := range names {
		if letter, ok := m[n]; ok {
			out = append(out, letter)
		} else {
			out = append(out, n)
		}
	}
	return out
}
