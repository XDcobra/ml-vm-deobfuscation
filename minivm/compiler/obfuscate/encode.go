package obfuscate

import (
	"fmt"
	"math/rand"

	"minivm/ir"
	"minivm/isa"
)

// EncodePass replaces immediate values (VM_IMM loading integer constants) with
// encoded equivalents that are decoded at runtime using inline instructions.
// Schemes: split_add (C = A + B), affine (C = a*b + c).
type EncodePass struct {
	// Probability is the chance of encoding each VM_IMM instruction.
	// Default: 0.5.
	Probability float64
	// SplitWeight is the relative weight for the split_add scheme.
	// Default: 0.6 (affine gets 1 - SplitWeight).
	SplitWeight float64
	// Schemes restricts the encoding schemes (bit 0 = split_add, bit 1 = affine); 0 = both (ADR-035).
	Schemes uint
}

// NewEncodePass returns an EncodePass with default parameters.
func NewEncodePass() *EncodePass {
	return &EncodePass{
		Probability: 0.5,
		SplitWeight: 0.6,
	}
}

func (p *EncodePass) Name() string { return "encode" }

func (p *EncodePass) Apply(fns []*ir.FunctionIR, rng *rand.Rand, labels *Labels) error {
	prob := p.Probability
	if prob <= 0 {
		prob = 0.5
	}
	splitWeight := p.SplitWeight
	if splitWeight <= 0 || splitWeight >= 1 {
		splitWeight = 0.6
	}

	labels.PassParams["encode"] = map[string]interface{}{
		"prob": prob,
		"schemes": map[string]float64{
			"split_add": splitWeight,
			"affine":    1.0 - splitWeight,
		},
	}
	if p.Schemes != 0 {
		labels.PassParams["encode"].(map[string]interface{})["schemes_mask"] = int(p.Schemes)
	}

	for _, fn := range fns {
		var newInstrs []ir.Instr

		for _, instr := range fn.Instrs {
			// Only encode VM_IMM instructions that load integer constants.
			if instr.Op != isa.VM_IMM || len(instr.Operands) == 0 {
				newInstrs = append(newInstrs, instr)
				continue
			}

			constIdx := instr.Operands[0]
			if constIdx < 0 || constIdx >= len(fn.Constants) {
				newInstrs = append(newInstrs, instr)
				continue
			}

			c := fn.Constants[constIdx]
			if c.Kind != ir.Int {
				// Only encode integer constants; leave booleans alone.
				newInstrs = append(newInstrs, instr)
				continue
			}

			// With probability, encode this constant.
			if rng.Float64() >= prob {
				newInstrs = append(newInstrs, instr)
				continue
			}

			original := c.I64
			var encoded []ir.Instr
			var scheme string

			useSplit := rng.Float64() < splitWeight
			if p.Schemes != 0 {
				useSplit = maskAllows(p.Schemes, 0) && (!maskAllows(p.Schemes, 1) || useSplit)
			}
			if useSplit {
				encoded, scheme = encodeSplitAdd(rng, labels, fn, original)
			} else {
				encoded, scheme = encodeAffine(rng, labels, fn, original)
			}

			// Record encoded immediate metadata on the first instruction.
			spanUIDs := make([]int, len(encoded))
			for i := range encoded {
				spanUIDs[i] = encoded[i].UID
			}
			// Tag every instruction of the span with the scheme, the uid of
			// the VM_IMM it replaces and the original constant. The label
			// writer reads this tag to fill origin_uid and encoded_immediate.
			for i := range encoded {
				encoded[i].Comment = fmt.Sprintf("encode:%s:src=%d:val=%d:%s",
					scheme, instr.UID, original, encoded[i].Comment)
			}

			newInstrs = append(newInstrs, encoded...)
		}
		fn.Instrs = newInstrs
	}
	return nil
}

// encodeSplitAdd replaces a constant C with IMM(A) + IMM(B) where A + B = C.
// Returns 3 instructions: IMM A, IMM B, SUMI.
func encodeSplitAdd(
	rng *rand.Rand,
	labels *Labels,
	fn *ir.FunctionIR,
	original int64,
) ([]ir.Instr, string) {
	// Choose A uniformly in approximately [-2^31, 2^31).
	a := int64(rng.Int63n(1<<32)) - (1 << 31)
	b := original - a // wrapping subtraction

	idxA := len(fn.Constants)
	fn.Constants = append(fn.Constants, ir.IntVal(a))
	idxB := len(fn.Constants)
	fn.Constants = append(fn.Constants, ir.IntVal(b))

	uids := labels.AllocUIDs(3)
	return []ir.Instr{
		{Op: isa.VM_IMM, Operands: []int{idxA}, UID: uids[0], Comment: "push_a"},
		{Op: isa.VM_IMM, Operands: []int{idxB}, UID: uids[1], Comment: "push_b"},
		{Op: isa.VM_SUMI, UID: uids[2], Comment: "add"},
	}, "split_add"
}

// encodeAffine replaces a constant C with IMM(a) * IMM(b) + IMM(c) where a*b + c = C.
// Returns 5 instructions: IMM a, IMM b, PRDI, IMM c, SUMI.
func encodeAffine(
	rng *rand.Rand,
	labels *Labels,
	fn *ir.FunctionIR,
	original int64,
) ([]ir.Instr, string) {
	// Choose small odd multipliers a, b and compute c = original - a*b.
	// a, b are small odd numbers in [-127, 127].
	a := int64(rng.Intn(64))*2 + 1 // odd, 1..127
	if rng.Intn(2) == 0 {
		a = -a
	}
	b := int64(rng.Intn(64))*2 + 1
	if rng.Intn(2) == 0 {
		b = -b
	}
	c := original - a*b // wrapping

	idxA := len(fn.Constants)
	fn.Constants = append(fn.Constants, ir.IntVal(a))
	idxB := len(fn.Constants)
	fn.Constants = append(fn.Constants, ir.IntVal(b))
	idxC := len(fn.Constants)
	fn.Constants = append(fn.Constants, ir.IntVal(c))

	uids := labels.AllocUIDs(5)
	return []ir.Instr{
		{Op: isa.VM_IMM, Operands: []int{idxA}, UID: uids[0], Comment: "push_a"},
		{Op: isa.VM_IMM, Operands: []int{idxB}, UID: uids[1], Comment: "push_b"},
		{Op: isa.VM_PRDI, UID: uids[2], Comment: "mul"},
		{Op: isa.VM_IMM, Operands: []int{idxC}, UID: uids[3], Comment: "push_c"},
		{Op: isa.VM_SUMI, UID: uids[4], Comment: "add"},
	}, "affine"
}
