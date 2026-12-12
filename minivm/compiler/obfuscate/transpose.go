package obfuscate

import (
	"math/rand"

	"minivm/ir"
	"minivm/isa"
)

// TransposePass reorders basic blocks in a random order and connects them with
// explicit unconditional jumps (VM_GOTO) where fall-through is broken. The
// control-flow graph is preserved exactly; only the physical layout changes.
// Unlike flatten, the real CFG edges are kept visible — there is no dispatcher.
type TransposePass struct{}

// NewTransposePass returns a new TransposePass.
func NewTransposePass() *TransposePass {
	return &TransposePass{}
}

func (p *TransposePass) Name() string { return "transpose" }

func (p *TransposePass) Apply(fns []*ir.FunctionIR, rng *rand.Rand, labels *Labels) error {
	labels.PassParams["transpose"] = map[string]interface{}{}

	for fnIdx, fn := range fns {
		fl := labels.GetFunctionLabels(fn.Name, fnIdx)

		blocks := splitBasicBlocks(fn)
		if len(blocks) <= 1 {
			continue
		}

		n := len(blocks)

		// Copy each block's instruction slice so we can safely append/prepend
		// without aliasing fn.Instrs' backing array.
		for i := range blocks {
			cpy := make([]ir.Instr, len(blocks[i].instrs))
			copy(cpy, blocks[i].instrs)
			blocks[i].instrs = cpy
		}

		// Record existing entry labels for each block (from VM_IDLE markers).
		blockLabelIDs := make([]int, n)
		for i, bb := range blocks {
			if len(bb.instrs) > 0 && bb.instrs[0].Op == isa.VM_IDLE && len(bb.instrs[0].Operands) > 0 {
				blockLabelIDs[i] = bb.instrs[0].Operands[0]
			} else {
				blockLabelIDs[i] = -1 // no label yet
			}
		}

		// Generate permutation: perm[newPos] = originalBlockIndex.
		// Block 0 stays at position 0; shuffle blocks 1..n-1.
		perm := make([]int, n)
		perm[0] = 0
		rest := make([]int, n-1)
		for i := range rest {
			rest[i] = i + 1
		}
		rng.Shuffle(len(rest), func(i, j int) {
			rest[i], rest[j] = rest[j], rest[i]
		})
		copy(perm[1:], rest)

		// Inverse permutation: invPerm[originalBlock] = newPosition.
		invPerm := make([]int, n)
		for newPos, origBlock := range perm {
			invPerm[origBlock] = newPos
		}

		// Fix up fall-through edges that are broken by the new layout.
		for i := 0; i < n; i++ {
			bb := &blocks[i]
			last := bb.instrs[len(bb.instrs)-1]

			// Determine whether this block falls through to the next.
			switch last.Op {
			case isa.VM_GOTO, isa.VM_BACK, isa.VM_STOP:
				// Unconditional jump, return, or halt — no fall-through.
				continue
			}

			// This block falls through to block i+1.
			if i+1 >= n {
				continue // last block in original order, nothing to fix
			}
			successor := i + 1

			// If the successor is still adjacent after transposition, no fixup needed.
			if invPerm[i]+1 == invPerm[successor] {
				continue
			}

			// Ensure the successor block has an entry label (VM_IDLE marker)
			// so that our inserted VM_GOTO can reference it.
			if blockLabelIDs[successor] < 0 {
				labelID := labels.AllocUID()
				blockLabelIDs[successor] = labelID
				idleInstr := ir.Instr{
					Op:       isa.VM_IDLE,
					Operands: []int{labelID},
					UID:      labels.AllocUID(),
					Comment:  "transpose:block_label",
				}
				blocks[successor].instrs = append([]ir.Instr{idleInstr}, blocks[successor].instrs...)
			}

			// Append an explicit unconditional jump to the successor.
			jmpInstr := ir.Instr{
				Op:       isa.VM_GOTO,
				Operands: []int{blockLabelIDs[successor]},
				UID:      labels.AllocUID(),
				Comment:  "transpose:fallthrough_jump",
			}
			bb.instrs = append(bb.instrs, jmpInstr)
		}

		// Reassemble fn.Instrs in the new block order.
		var newInstrs []ir.Instr
		for _, origBlock := range perm {
			newInstrs = append(newInstrs, blocks[origBlock].instrs...)
		}
		fn.Instrs = newInstrs

		// Record labels.
		fl.Transposed = true
		fl.BlockPermutation = invPerm // maps original block index -> new position
	}

	return nil
}
