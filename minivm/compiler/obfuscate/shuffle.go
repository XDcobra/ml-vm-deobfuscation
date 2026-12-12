package obfuscate

import (
	"math/rand"

	"minivm/ir"
	"minivm/isa"
)

// ShufflePass permutes non-parameter local variable slot indices for each
// function, optionally adding unused padding slots to enlarge the index space.
// This is the data-encoding analog of opcode permutation: permute randomizes
// instruction encoding, slot shuffle randomizes data encoding.
type ShufflePass struct {
	// PaddingMax is the maximum number of unused padding slots to add per
	// function. The actual count is drawn uniformly from [0, PaddingMax].
	// Default: 2.
	PaddingMax int
}

// NewShufflePass returns a ShufflePass with default settings.
func NewShufflePass() *ShufflePass {
	return &ShufflePass{PaddingMax: 2}
}

func (p *ShufflePass) Name() string { return "shuffle" }

func (p *ShufflePass) Apply(fns []*ir.FunctionIR, rng *rand.Rand, labels *Labels) error {
	paddingMax := p.PaddingMax
	if paddingMax < 0 {
		paddingMax = 0
	}

	labels.PassParams["shuffle"] = map[string]interface{}{
		"padding_max": paddingMax,
	}

	for fnIdx, fn := range fns {
		fl := labels.GetFunctionLabels(fn.Name, fnIdx)

		nParams := fn.NumParams
		nLocals := fn.NumLocals

		// Skip functions with no non-parameter locals to shuffle.
		if nLocals <= nParams {
			fl.Shuffled = false
			continue
		}

		nonParamCount := nLocals - nParams

		// Generate a random permutation of the non-parameter slot indices.
		perm := rng.Perm(nonParamCount)

		// Build the full slot mapping: params stay fixed, non-params get permuted.
		slotMap := make([]int, nLocals)
		for i := 0; i < nParams; i++ {
			slotMap[i] = i // identity for parameters
		}
		for i := 0; i < nonParamCount; i++ {
			slotMap[nParams+i] = perm[i] + nParams
		}

		// Optionally add padding slots (never accessed, just increase the index space).
		padding := 0
		if paddingMax > 0 {
			padding = rng.Intn(paddingMax + 1)
		}
		paddingSlots := make([]int, padding)
		for i := 0; i < padding; i++ {
			paddingSlots[i] = fn.NumLocals + i
		}
		fn.NumLocals += padding

		// Walk all instructions: remap VM_LDL and VM_STL operands.
		for i := range fn.Instrs {
			instr := &fn.Instrs[i]
			if (instr.Op == isa.VM_LDL || instr.Op == isa.VM_STL) && len(instr.Operands) > 0 {
				slot := instr.Operands[0]
				if slot >= 0 && slot < len(slotMap) {
					instr.Operands[0] = slotMap[slot]
				}
			}
		}

		// Record labels.
		fl.Shuffled = true
		fl.SlotPermutation = slotMap
		fl.PaddingSlots = paddingSlots
	}

	return nil
}
