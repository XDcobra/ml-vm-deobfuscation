package obfuscate

import (
	"fmt"
	"math/rand"
	"sort"

	"minivm/ir"
	"minivm/isa"
)

// Dispatcher shapes. The if-chain compares the state against every block in
// turn, so a transition costs O(blocks) steps and the trace grows roughly
// quadratically with the block count (opaque predicates multiply blocks). The
// binary search costs O(log blocks), like the compare trees compilers emit for
// sparse switches; the ISA has no indirect jump for a jump table.
const (
	DispatchBinarySearch = "binary_search"
	DispatchIfChain      = "if_chain"
)

// FlattenPass replaces structured control flow with a dispatcher pattern.
// Each basic block is assigned a numeric state ID; a loop with a state
// variable branches to the appropriate block based on state.
type FlattenPass struct {
	// MinBlocks is the minimum number of basic blocks a function must have
	// to be flattened. Default: 3.
	MinBlocks int
	// Dispatch selects the dispatcher shape. Default: DispatchBinarySearch.
	Dispatch string
}

// NewFlattenPass returns a FlattenPass with default parameters.
func NewFlattenPass() *FlattenPass {
	return &FlattenPass{MinBlocks: 3, Dispatch: DispatchBinarySearch}
}

func (p *FlattenPass) Name() string { return "flatten" }

// basicBlock represents a basic block in the IR.
type basicBlock struct {
	id     int
	instrs []ir.Instr
	// successors are block indices (not state IDs).
	succs []int
	// isConditional indicates the last instruction is a conditional branch.
	isConditional bool
	// isReturn indicates the block ends with a return.
	isReturn bool
}

func (p *FlattenPass) Apply(fns []*ir.FunctionIR, rng *rand.Rand, labels *Labels) error {
	minBlocks := p.MinBlocks
	if minBlocks <= 0 {
		minBlocks = 3
	}

	dispatch := p.Dispatch
	if dispatch == "" {
		dispatch = DispatchBinarySearch
	}
	if dispatch != DispatchBinarySearch && dispatch != DispatchIfChain {
		return fmt.Errorf("flatten: unknown dispatcher %q", dispatch)
	}

	labels.PassParams["flatten"] = map[string]interface{}{
		"min_blocks": minBlocks,
		"dispatcher": dispatch,
	}

	for fnIdx, fn := range fns {
		fl := labels.GetFunctionLabels(fn.Name, fnIdx)

		// Split into basic blocks.
		blocks := splitBasicBlocks(fn)

		// Record the true CFG before flattening.
		fl.CFGTrue = make([]CFGBlock, len(blocks))
		for i, bb := range blocks {
			uids := make([]int, len(bb.instrs))
			for j, instr := range bb.instrs {
				uids[j] = instr.UID
			}
			fl.CFGTrue[i] = CFGBlock{
				BlockID:   bb.id,
				InstrUIDs: uids,
				Succ:      bb.succs,
			}
		}

		if len(blocks) < minBlocks {
			// Not enough blocks to flatten. CFG observed = CFG true.
			fl.Flattened = false
			fl.CFGObserved = make([]CFGBlock, len(fl.CFGTrue))
			for i, cb := range fl.CFGTrue {
				fl.CFGObserved[i] = CFGBlock{
					BlockID:   cb.BlockID,
					Role:      "body",
					SrcBlock:  intPtr(cb.BlockID),
					InstrUIDs: cb.InstrUIDs,
					Succ:      cb.Succ,
				}
			}
			continue
		}

		fl.Flattened = true

		// Allocate a state local variable.
		stateLocal := fn.NumLocals
		fn.NumLocals++
		fl.StateLocal = intPtr(stateLocal)
		fl.Locals = fn.NumLocals

		// Assign random state IDs to each block.
		stateIDs := assignStateIDs(rng, len(blocks))

		// Build the flattened IR.
		flattenFunction(fn, blocks, stateIDs, stateLocal, dispatch, rng, labels, fl)
	}
	return nil
}

// splitBasicBlocks divides a function's instruction list into basic blocks.
// A block boundary occurs at: labels (VM_IDLE), after jumps/branches/returns,
// and at branch targets. Jump operands are label IDs referencing VM_IDLE
// label markers, not instruction-count offsets.
func splitBasicBlocks(fn *ir.FunctionIR) []basicBlock {
	if len(fn.Instrs) == 0 {
		return nil
	}

	// Build label map: labelID -> instruction index. Labels are VM_IDLE
	// instructions whose first operand is the label ID.
	labelToIdx := make(map[int]int)
	for i, instr := range fn.Instrs {
		if instr.Op == isa.VM_IDLE && len(instr.Operands) > 0 {
			labelToIdx[instr.Operands[0]] = i
		}
	}

	// Identify block start indices.
	isBlockStart := make(map[int]bool)
	isBlockStart[0] = true

	for i, instr := range fn.Instrs {
		switch instr.Op {
		case isa.VM_GOTO:
			// After a goto, next instruction starts a new block.
			if i+1 < len(fn.Instrs) {
				isBlockStart[i+1] = true
			}
			// The operand is a label ID; resolve to instruction index.
			if len(instr.Operands) > 0 {
				if target, ok := labelToIdx[instr.Operands[0]]; ok {
					isBlockStart[target] = true
				}
			}
		case isa.VM_BRT, isa.VM_BRF:
			if i+1 < len(fn.Instrs) {
				isBlockStart[i+1] = true
			}
			if len(instr.Operands) > 0 {
				if target, ok := labelToIdx[instr.Operands[0]]; ok {
					isBlockStart[target] = true
				}
			}
		case isa.VM_BACK:
			if i+1 < len(fn.Instrs) {
				isBlockStart[i+1] = true
			}
		case isa.VM_IDLE:
			// Labels always start a new block.
			isBlockStart[i] = true
		}
	}

	// Collect sorted block start indices.
	var starts []int
	for i := 0; i < len(fn.Instrs); i++ {
		if isBlockStart[i] {
			starts = append(starts, i)
		}
	}

	// Build the blocks.
	instrIndexToBlock := make(map[int]int) // instruction index -> block index
	for bi, start := range starts {
		end := len(fn.Instrs)
		if bi+1 < len(starts) {
			end = starts[bi+1]
		}
		for j := start; j < end; j++ {
			instrIndexToBlock[j] = bi
		}
	}

	blocks := make([]basicBlock, len(starts))
	for bi, start := range starts {
		end := len(fn.Instrs)
		if bi+1 < len(starts) {
			end = starts[bi+1]
		}
		bb := basicBlock{
			id:     bi,
			instrs: fn.Instrs[start:end],
		}

		// Determine successors from the last instruction.
		if len(bb.instrs) > 0 {
			last := bb.instrs[len(bb.instrs)-1]
			switch last.Op {
			case isa.VM_GOTO:
				if len(last.Operands) > 0 {
					if target, ok := labelToIdx[last.Operands[0]]; ok {
						if tb, found := instrIndexToBlock[target]; found {
							bb.succs = []int{tb}
						}
					}
				}
			case isa.VM_BRT, isa.VM_BRF:
				bb.isConditional = true
				// Fall-through successor.
				if bi+1 < len(starts) {
					bb.succs = append(bb.succs, bi+1)
				}
				// Branch target successor (label ID lookup).
				if len(last.Operands) > 0 {
					if target, ok := labelToIdx[last.Operands[0]]; ok {
						if tb, found := instrIndexToBlock[target]; found {
							bb.succs = append(bb.succs, tb)
						}
					}
				}
			case isa.VM_BACK:
				bb.isReturn = true
				// No successors.
			default:
				// Fall through to the next block.
				if bi+1 < len(starts) {
					bb.succs = []int{bi + 1}
				}
			}
		}
		blocks[bi] = bb
	}
	return blocks
}

// assignStateIDs assigns random distinct state IDs in [1, 2^20) to each block.
func assignStateIDs(rng *rand.Rand, n int) []int {
	maxID := 1 << 20
	used := make(map[int]bool)
	ids := make([]int, n)
	for i := range ids {
		for {
			id := 1 + rng.Intn(maxID-1)
			if !used[id] {
				used[id] = true
				ids[i] = id
				break
			}
		}
	}
	return ids
}

// flattenFunction rewrites a function's IR to use a dispatcher pattern.
// All jumps use label IDs referencing VM_IDLE label markers, matching
// the assembler's resolution mechanism.
func flattenFunction(
	fn *ir.FunctionIR,
	blocks []basicBlock,
	stateIDs []int,
	stateLocal int,
	dispatch string,
	rng *rand.Rand,
	labels *Labels,
	fl *FunctionLabels,
) {
	// We need constants for state IDs.
	stateConstIdx := make(map[int]int) // stateID -> const pool index
	for _, sid := range stateIDs {
		stateConstIdx[sid] = findOrAddIntConst(fn, int64(sid))
	}

	// Shuffled order for dispatcher if-chain.
	dispatchOrder := make([]int, len(blocks))
	for i := range dispatchOrder {
		dispatchOrder[i] = i
	}
	rng.Shuffle(len(dispatchOrder), func(i, j int) {
		dispatchOrder[i], dispatchOrder[j] = dispatchOrder[j], dispatchOrder[i]
	})

	// Allocate label IDs for all jump targets.
	dispatcherLabel := labels.AllocUID() // label for the dispatcher loop head
	blockLabels := make([]int, len(blocks))
	for i := range blocks {
		blockLabels[i] = labels.AllocUID() // label for each block's entry
	}

	// Build the new instruction list.
	var newInstrs []ir.Instr

	// First: store initial state ID (block 0's state).
	initUID1 := labels.AllocUID()
	initUID2 := labels.AllocUID()
	newInstrs = append(newInstrs,
		ir.Instr{Op: isa.VM_IMM, Operands: []int{stateConstIdx[stateIDs[0]]}, UID: initUID1, Comment: "flatten:init_state"},
		ir.Instr{Op: isa.VM_STL, Operands: []int{stateLocal}, UID: initUID2, Comment: "flatten:store_state"},
	)

	// Dispatcher top: label marker that GOTO instructions jump back to.
	dispatcherNopUID := labels.AllocUID()
	newInstrs = append(newInstrs, ir.Instr{
		Op: isa.VM_IDLE, Operands: []int{dispatcherLabel},
		UID: dispatcherNopUID, Comment: "flatten:dispatcher_top",
	})

	// Record dispatcher block UIDs for labels.
	dispatcherUIDs := []int{initUID1, initUID2, dispatcherNopUID}

	dispatcherEntryUIDs := make([]int, 0)
	if dispatch == DispatchIfChain {
		// Emit dispatcher entries: LDL state; IMM stateID; TEQ; BRT blockLabel
		for _, bi := range dispatchOrder {
			uid1 := labels.AllocUID()
			uid2 := labels.AllocUID()
			uid3 := labels.AllocUID()
			uid4 := labels.AllocUID()
			dispatcherEntryUIDs = append(dispatcherEntryUIDs, uid1, uid2, uid3, uid4)

			newInstrs = append(newInstrs,
				ir.Instr{Op: isa.VM_LDL, Operands: []int{stateLocal}, UID: uid1, Comment: "flatten:dispatch_load"},
				ir.Instr{Op: isa.VM_IMM, Operands: []int{stateConstIdx[stateIDs[bi]]}, UID: uid2, Comment: "flatten:dispatch_cmp"},
				ir.Instr{Op: isa.VM_TEQ, UID: uid3, Comment: "flatten:dispatch_eq"},
				ir.Instr{Op: isa.VM_BRT, Operands: []int{blockLabels[bi]}, UID: uid4, Comment: "flatten:dispatch_branch"},
			)
		}

		// Fallback STOP (should never be reached).
		stopUID := labels.AllocUID()
		newInstrs = append(newInstrs, ir.Instr{Op: isa.VM_STOP, UID: stopUID, Comment: "flatten:dispatch_fallback"})
		dispatcherEntryUIDs = append(dispatcherEntryUIDs, stopUID)
	} else {
		// Binary search over the sorted state IDs: inner nodes
		// LDL state; IMM pivot; TLT; BRF right, leaves GOTO blockLabel.
		byState := make([]int, len(blocks))
		for i := range byState {
			byState[i] = i
		}
		sort.Slice(byState, func(i, j int) bool { return stateIDs[byState[i]] < stateIDs[byState[j]] })
		var emit func(lo, hi int)
		emit = func(lo, hi int) {
			if hi-lo == 1 {
				uid := labels.AllocUID()
				dispatcherEntryUIDs = append(dispatcherEntryUIDs, uid)
				newInstrs = append(newInstrs, ir.Instr{Op: isa.VM_GOTO,
					Operands: []int{blockLabels[byState[lo]]}, UID: uid, Comment: "flatten:dispatch_leaf"})
				return
			}
			mid := (lo + hi) / 2
			rightLabel := labels.AllocUID()
			uid1 := labels.AllocUID()
			uid2 := labels.AllocUID()
			uid3 := labels.AllocUID()
			uid4 := labels.AllocUID()
			uid5 := labels.AllocUID() // VM_IDLE for rightLabel
			dispatcherEntryUIDs = append(dispatcherEntryUIDs, uid1, uid2, uid3, uid4)
			newInstrs = append(newInstrs,
				ir.Instr{Op: isa.VM_LDL, Operands: []int{stateLocal}, UID: uid1, Comment: "flatten:dispatch_load"},
				ir.Instr{Op: isa.VM_IMM, Operands: []int{stateConstIdx[stateIDs[byState[mid]]]}, UID: uid2, Comment: "flatten:dispatch_pivot"},
				ir.Instr{Op: isa.VM_TLT, UID: uid3, Comment: "flatten:dispatch_lt"},
				ir.Instr{Op: isa.VM_BRF, Operands: []int{rightLabel}, UID: uid4, Comment: "flatten:dispatch_branch"},
			)
			emit(lo, mid)
			dispatcherEntryUIDs = append(dispatcherEntryUIDs, uid5)
			newInstrs = append(newInstrs, ir.Instr{Op: isa.VM_IDLE, Operands: []int{rightLabel},
				UID: uid5, Comment: "flatten:dispatch_right"})
			emit(mid, hi)
		}
		emit(0, len(blocks))
	}

	dispatcherUIDs = append(dispatcherUIDs, dispatcherEntryUIDs...)

	// Emit block bodies.
	allDispatcherSuccs := make([]int, len(blocks))
	for i := range allDispatcherSuccs {
		allDispatcherSuccs[i] = i
	}

	// Record observed CFG.
	fl.CFGObserved = make([]CFGBlock, 0, len(blocks)+1)
	fl.CFGObserved = append(fl.CFGObserved, CFGBlock{
		BlockID:   0,
		Role:      "dispatcher",
		InstrUIDs: dispatcherUIDs,
		Succ:      allDispatcherSuccs,
	})

	for bi, bb := range blocks {
		var bodyInstrs []ir.Instr
		var blockUIDs []int

		// Block entry: label marker so the dispatcher's BRT can target this block.
		entryLabelUID := labels.AllocUID()
		bodyInstrs = append(bodyInstrs, ir.Instr{
			Op: isa.VM_IDLE, Operands: []int{blockLabels[bi]},
			UID: entryLabelUID, Comment: "flatten:block_entry",
		})
		blockUIDs = append(blockUIDs, entryLabelUID)

		if bb.isReturn {
			// Keep all instructions including the return.
			for _, instr := range bb.instrs {
				bodyInstrs = append(bodyInstrs, instr)
				blockUIDs = append(blockUIDs, instr.UID)
			}
		} else if bb.isConditional {
			// Emit body instructions except the terminal branch.
			for _, instr := range bb.instrs[:len(bb.instrs)-1] {
				bodyInstrs = append(bodyInstrs, instr)
				blockUIDs = append(blockUIDs, instr.UID)
			}

			// The condition is on the stack. Use it to select the next state.
			lastInstr := bb.instrs[len(bb.instrs)-1]

			// Determine true/false successor state IDs.
			var trueSucc, falseSucc int
			if len(bb.succs) >= 2 {
				if lastInstr.Op == isa.VM_BRT {
					falseSucc = bb.succs[0] // fall-through
					trueSucc = bb.succs[1]  // branch target
				} else {
					// BRF: branch on false
					falseSucc = bb.succs[1] // branch target
					trueSucc = bb.succs[0]  // fall-through
				}
			} else if len(bb.succs) == 1 {
				trueSucc = bb.succs[0]
				falseSucc = bb.succs[0]
			}

			// Allocate labels for conditional state selection.
			falseBranchLabel := labels.AllocUID()
			mergeLabel := labels.AllocUID()

			uid1 := labels.AllocUID()
			uid2 := labels.AllocUID()
			uid3 := labels.AllocUID()
			uid4 := labels.AllocUID()
			uid5 := labels.AllocUID()
			uid6 := labels.AllocUID()
			uid7 := labels.AllocUID() // VM_IDLE for falseBranchLabel
			uid8 := labels.AllocUID() // VM_IDLE for mergeLabel

			// BRF falseBranchLabel; IMM(trueState); GOTO mergeLabel;
			// IDLE(falseBranchLabel); IMM(falseState);
			// IDLE(mergeLabel); STL state; GOTO dispatcherLabel
			bodyInstrs = append(bodyInstrs,
				ir.Instr{Op: isa.VM_BRF, Operands: []int{falseBranchLabel}, UID: uid1, Comment: "flatten:cond_branch"},
				ir.Instr{Op: isa.VM_IMM, Operands: []int{stateConstIdx[stateIDs[trueSucc]]}, UID: uid2, Comment: "flatten:set_true_state"},
				ir.Instr{Op: isa.VM_GOTO, Operands: []int{mergeLabel}, UID: uid3, Comment: "flatten:skip_false"},
				ir.Instr{Op: isa.VM_IDLE, Operands: []int{falseBranchLabel}, UID: uid7, Comment: "flatten:false_label"},
				ir.Instr{Op: isa.VM_IMM, Operands: []int{stateConstIdx[stateIDs[falseSucc]]}, UID: uid4, Comment: "flatten:set_false_state"},
				ir.Instr{Op: isa.VM_IDLE, Operands: []int{mergeLabel}, UID: uid8, Comment: "flatten:merge_label"},
				ir.Instr{Op: isa.VM_STL, Operands: []int{stateLocal}, UID: uid5, Comment: "flatten:store_state"},
				ir.Instr{Op: isa.VM_GOTO, Operands: []int{dispatcherLabel}, UID: uid6, Comment: "flatten:goto_dispatcher"},
			)
			blockUIDs = append(blockUIDs, uid1, uid2, uid3, uid7, uid4, uid8, uid5, uid6)
		} else {
			// Unconditional flow — emit body instrs (minus terminal GOTO if any).
			endIdx := len(bb.instrs)
			if bb.instrs[len(bb.instrs)-1].Op == isa.VM_GOTO {
				endIdx = len(bb.instrs) - 1
			}
			for _, instr := range bb.instrs[:endIdx] {
				bodyInstrs = append(bodyInstrs, instr)
				blockUIDs = append(blockUIDs, instr.UID)
			}

			// Set next state and jump to dispatcher.
			nextBlock := 0
			if len(bb.succs) > 0 {
				nextBlock = bb.succs[0]
			}
			uid1 := labels.AllocUID()
			uid2 := labels.AllocUID()
			uid3 := labels.AllocUID()

			bodyInstrs = append(bodyInstrs,
				ir.Instr{Op: isa.VM_IMM, Operands: []int{stateConstIdx[stateIDs[nextBlock]]}, UID: uid1, Comment: "flatten:set_next_state"},
				ir.Instr{Op: isa.VM_STL, Operands: []int{stateLocal}, UID: uid2, Comment: "flatten:store_state"},
				ir.Instr{Op: isa.VM_GOTO, Operands: []int{dispatcherLabel}, UID: uid3, Comment: "flatten:goto_dispatcher"},
			)
			blockUIDs = append(blockUIDs, uid1, uid2, uid3)
		}

		// Add observed CFG block.
		obsSucc := []int{0} // all non-return blocks go back to the dispatcher
		if bb.isReturn {
			obsSucc = nil
		}
		fl.CFGObserved = append(fl.CFGObserved, CFGBlock{
			BlockID:   bi + 1, // 0 is the dispatcher
			Role:      "body",
			SrcBlock:  intPtr(bi),
			StateID:   intPtr(stateIDs[bi]),
			InstrUIDs: blockUIDs,
			Succ:      obsSucc,
		})

		newInstrs = append(newInstrs, bodyInstrs...)
	}

	fn.Instrs = newInstrs
}
