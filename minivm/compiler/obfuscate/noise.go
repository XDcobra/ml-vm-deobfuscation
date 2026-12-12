package obfuscate

import (
	"fmt"
	"math/rand"

	"minivm/ir"
	"minivm/isa"
)

// NoisePass inserts unnecessary stack↔local transfers (spill-and-reload pairs)
// that create genuine short-range liveness in scratch locals. Each inserted
// pair is a STL scratch; LDL scratch sequence that is stack-neutral: the value
// on top of the stack is stored to a scratch local and immediately reloaded.
//
// The pass specifically targets D3 dataflow features in T3 by making dummy
// stores look like real stores (the spilled value IS read back).
type NoisePass struct {
	// Density is the probability of inserting one spill-fill pair before each
	// eligible instruction. Default: 0.20.
	Density float64
}

// NewNoisePass returns a NoisePass with the default density.
func NewNoisePass() *NoisePass {
	return &NoisePass{Density: 0.20}
}

func (p *NoisePass) Name() string { return "noise" }

func (p *NoisePass) Apply(fns []*ir.FunctionIR, rng *rand.Rand, labels *Labels) error {
	density := p.Density
	if density <= 0 {
		density = 0.20
	}

	labels.PassParams["noise"] = map[string]interface{}{
		"density": density,
	}

	for fnIdx, fn := range fns {
		fl := labels.GetFunctionLabels(fn.Name, fnIdx)

		// Reuse scratch locals from the junk pass if available; otherwise
		// allocate our own pair.
		var scratch0, scratch1 int
		if len(fl.ScratchLocals) >= 2 {
			scratch0 = fl.ScratchLocals[0]
			scratch1 = fl.ScratchLocals[1]
		} else {
			scratch0 = fn.NumLocals
			scratch1 = fn.NumLocals + 1
			fn.NumLocals += 2
			fl.ScratchLocals = []int{scratch0, scratch1}
			fl.Locals = fn.NumLocals
		}
		fl.NoiseLocals = []int{scratch0, scratch1}

		// Simulate stack depth at each instruction position.
		depths := simulateStackDepths(fn.Instrs)

		// Build a set of indices that must not have noise inserted before them:
		// positions right after a VM_IDLE (label) so we don't split a label
		// from the instruction it labels.
		protected := make(map[int]bool)
		for i, instr := range fn.Instrs {
			if instr.Op == isa.VM_IDLE {
				// Don't insert before the label itself.
				protected[i] = true
				// Don't insert between the label and the next instruction.
				if i+1 < len(fn.Instrs) {
					protected[i+1] = true
				}
			}
		}

		var newInstrs []ir.Instr
		groupID := len(fl.DummyGroups)

		for i, instr := range fn.Instrs {
			// Skip insertion for protected positions, calls, returns, stops,
			// labels, and instructions where stack is empty.
			if !protected[i] &&
				depths[i] >= 1 &&
				instr.Op != isa.VM_INVK &&
				instr.Op != isa.VM_BACK &&
				instr.Op != isa.VM_STOP &&
				instr.Op != isa.VM_IDLE {

				if rng.Float64() < density {
					// Choose scratch slot randomly.
					slot := scratch0
					if rng.Intn(2) == 1 {
						slot = scratch1
					}

					uid1 := labels.AllocUID()
					uid2 := labels.AllocUID()
					targetUID := instr.UID

					pair := []ir.Instr{
						{
							Op:       isa.VM_STL,
							Operands: []int{slot},
							UID:      uid1,
							Comment:  fmt.Sprintf("noise:spill_fill:target=%d", targetUID),
						},
						{
							Op:       isa.VM_LDL,
							Operands: []int{slot},
							UID:      uid2,
							Comment:  fmt.Sprintf("noise:spill_fill:target=%d", targetUID),
						},
					}

					fl.DummyGroups = append(fl.DummyGroups, DummyGroup{
						ID:   groupID,
						Kind: "spill_fill",
						UIDs: []int{uid1, uid2},
					})
					groupID++
					newInstrs = append(newInstrs, pair...)
				}
			}
			newInstrs = append(newInstrs, instr)
		}

		fn.Instrs = newInstrs
	}
	return nil
}

// simulateStackDepths computes the operand stack depth before each instruction
// by walking forward and applying each instruction's static stack effect.
// Instructions with dynamic effects (VM_COPY, VM_INVK, VM_BACK) are
// approximated conservatively.
func simulateStackDepths(instrs []ir.Instr) []int {
	depths := make([]int, len(instrs))
	depth := 0
	for i, instr := range instrs {
		depths[i] = depth

		// VM_IDLE is a pseudo-op (label marker) with no stack effect.
		if instr.Op == isa.VM_IDLE {
			continue
		}

		info := isa.Lookup(instr.Op)

		// Handle dynamic-effect ops conservatively.
		switch instr.Op {
		case isa.VM_COPY:
			// DUP: pops 1, pushes 2 → net +1
			depth++
		case isa.VM_INVK:
			// Call: pops argc args, pushes 1 return value.
			// argc is in Operands[1] if present.
			if len(instr.Operands) >= 2 {
				depth -= instr.Operands[1]
				depth++ // return value
			}
		case isa.VM_BACK:
			// Return: consumes return values from stack. Reset to 0.
			depth = 0
		default:
			depth -= int(info.Pop)
			depth += int(info.Push)
		}

		if depth < 0 {
			depth = 0
		}
	}
	return depths
}
