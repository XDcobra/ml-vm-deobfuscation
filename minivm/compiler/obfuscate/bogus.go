package obfuscate

import (
	"fmt"
	"math/rand"

	"minivm/ir"
	"minivm/isa"
)

// BogusPass inserts executing-but-net-zero loops that iterate, test conditions,
// and mutate scratch locals. Unlike simple junk (push+pop), bogus loops generate
// realistic-looking trace patterns with control flow, arithmetic, and local
// variable mutations that behaviorally resemble real computation. This targets
// T3 (dummy detection) by making dummy code much harder to distinguish from real
// code.
//
// Each bogus loop iterates 3–6 times (bounded to limit trace bloat), performing
// arithmetic on scratch locals whose values are never read by real code. The
// loop scaffold uses label-based jumps (VM_IDLE markers + VM_GOTO/VM_BRF), the
// same pattern as the flatten and opaque passes.
type BogusPass struct {
	// Density is the probability of inserting a bogus loop before each
	// original instruction. Default: 0.08 (low — bogus loops generate many
	// trace events per insertion, so lower density than simple junk).
	Density float64
	// MinIter is the minimum iteration count per loop. Default: 3.
	MinIter int
	// MaxIter is the maximum iteration count per loop. Default: 6.
	MaxIter int
	// Templates restricts the loop body templates (bit k = bogusTemplates[k]); 0 = all (ADR-035).
	Templates uint
}

// NewBogusPass returns a BogusPass with default parameters.
func NewBogusPass() *BogusPass {
	return &BogusPass{Density: 0.04, MinIter: 3, MaxIter: 5}
}

func (p *BogusPass) Name() string { return "bogus" }

// coreScaffoldOps are the ops that every bogus loop needs and that cannot be
// substituted. A function missing any of these is skipped entirely.
var coreScaffoldOps = []isa.Op{
	isa.VM_IMM, isa.VM_STL, isa.VM_LDL,
	isa.VM_BRF, isa.VM_GOTO, isa.VM_IDLE,
}

// loopConfig holds the ops chosen for the adaptable parts of the scaffold.
// The decrement and comparison ops are picked from whatever the original
// function already uses, so the op-identity constraint is maintained.
type loopConfig struct {
	decOp isa.Op // VM_DIFI or VM_SUMI (with constant -1)
	cmpOp isa.Op // any comparison op (TGT, TNE, TGE, TLT, TLE)
	// cmpReversed is true when the operand order on the stack must be
	// reversed relative to the natural "load ctr, push const" order.
	// TLT and TLE need "push const, load ctr" to express "const < ctr".
	cmpReversed bool
	// cmpConst is the constant to compare against (0 for TGT/TNE/TLT, 1 for TGE/TLE).
	cmpConst int64
}

// pickLoopConfig selects decrement and comparison ops from the function's
// original op set. Returns nil if no viable combination exists.
func pickLoopConfig(origOps map[isa.Op]bool) *loopConfig {
	// Decrement: prefer DIFI, fall back to SUMI (we'll push -1).
	var decOp isa.Op
	switch {
	case origOps[isa.VM_DIFI]:
		decOp = isa.VM_DIFI
	case origOps[isa.VM_SUMI]:
		decOp = isa.VM_SUMI
	default:
		return nil
	}

	// Comparison: pick the first available, ordered by simplicity.
	type cmpChoice struct {
		op       isa.Op
		reversed bool
		cval     int64
	}
	choices := []cmpChoice{
		{isa.VM_TGT, false, 0}, // ctr > 0
		{isa.VM_TNE, false, 0}, // ctr != 0
		{isa.VM_TGE, false, 1}, // ctr >= 1
		{isa.VM_TLT, true, 0},  // 0 < ctr  (reversed)
		{isa.VM_TLE, true, 1},  // 1 <= ctr (reversed)
	}
	for _, c := range choices {
		if origOps[c.op] {
			return &loopConfig{
				decOp:       decOp,
				cmpOp:       c.op,
				cmpReversed: c.reversed,
				cmpConst:    c.cval,
			}
		}
	}
	return nil
}

// bogusTemplate describes one loop body template. All templates are
// stack-neutral per iteration and write only to scratch locals.
type bogusTemplate struct {
	name     string
	extraOps []isa.Op // ops needed beyond the scaffold
	emit     func(rng *rand.Rand, labels *Labels, fn *ir.FunctionIR, scratchAcc, scratchCtr int) []ir.Instr
}

// bogusTemplates is the set of available loop body templates.
var bogusTemplates = []bogusTemplate{
	{
		// counter_sum: accumulates counter values into scratch accumulator.
		// acc = acc + ctr
		name:     "counter_sum",
		extraOps: []isa.Op{isa.VM_SUMI},
		emit: func(_ *rand.Rand, labels *Labels, _ *ir.FunctionIR, scratchAcc, scratchCtr int) []ir.Instr {
			uids := labels.AllocUIDs(4)
			return []ir.Instr{
				{Op: isa.VM_LDL, Operands: []int{scratchAcc}, UID: uids[0], Comment: "junk:bogus_loop:counter_sum:load_acc"},
				{Op: isa.VM_LDL, Operands: []int{scratchCtr}, UID: uids[1], Comment: "junk:bogus_loop:counter_sum:load_ctr"},
				{Op: isa.VM_SUMI, UID: uids[2], Comment: "junk:bogus_loop:counter_sum:add"},
				{Op: isa.VM_STL, Operands: []int{scratchAcc}, UID: uids[3], Comment: "junk:bogus_loop:counter_sum:store_acc"},
			}
		},
	},
	{
		// counter_product: multiplies accumulator by counter.
		// acc = acc * ctr
		name:     "counter_product",
		extraOps: []isa.Op{isa.VM_PRDI},
		emit: func(_ *rand.Rand, labels *Labels, _ *ir.FunctionIR, scratchAcc, scratchCtr int) []ir.Instr {
			uids := labels.AllocUIDs(4)
			return []ir.Instr{
				{Op: isa.VM_LDL, Operands: []int{scratchAcc}, UID: uids[0], Comment: "junk:bogus_loop:counter_product:load_acc"},
				{Op: isa.VM_LDL, Operands: []int{scratchCtr}, UID: uids[1], Comment: "junk:bogus_loop:counter_product:load_ctr"},
				{Op: isa.VM_PRDI, UID: uids[2], Comment: "junk:bogus_loop:counter_product:mul"},
				{Op: isa.VM_STL, Operands: []int{scratchAcc}, UID: uids[3], Comment: "junk:bogus_loop:counter_product:store_acc"},
			}
		},
	},
	{
		// conditional_step: conditionally modifies accumulator based on counter
		// parity. If ctr % 2 == 0, acc += 1; otherwise skip.
		name:     "conditional_step",
		extraOps: []isa.Op{isa.VM_REMI, isa.VM_TEQ, isa.VM_SUMI},
		emit: func(_ *rand.Rand, labels *Labels, fn *ir.FunctionIR, scratchAcc, scratchCtr int) []ir.Instr {
			skipLabel := labels.AllocUID()
			constTwo := findOrAddIntConst(fn, 2)
			constZero := findOrAddIntConst(fn, 0)
			constOne := findOrAddIntConst(fn, 1)
			uids := labels.AllocUIDs(11)
			return []ir.Instr{
				{Op: isa.VM_LDL, Operands: []int{scratchCtr}, UID: uids[0], Comment: "junk:bogus_loop:conditional_step:load_ctr"},
				{Op: isa.VM_IMM, Operands: []int{constTwo}, UID: uids[1], Comment: "junk:bogus_loop:conditional_step:push2"},
				{Op: isa.VM_REMI, UID: uids[2], Comment: "junk:bogus_loop:conditional_step:mod"},
				{Op: isa.VM_IMM, Operands: []int{constZero}, UID: uids[3], Comment: "junk:bogus_loop:conditional_step:push0"},
				{Op: isa.VM_TEQ, UID: uids[4], Comment: "junk:bogus_loop:conditional_step:eq"},
				{Op: isa.VM_BRF, Operands: []int{skipLabel}, UID: uids[5], Comment: "junk:bogus_loop:conditional_step:brf"},
				{Op: isa.VM_LDL, Operands: []int{scratchAcc}, UID: uids[6], Comment: "junk:bogus_loop:conditional_step:load_acc"},
				{Op: isa.VM_IMM, Operands: []int{constOne}, UID: uids[7], Comment: "junk:bogus_loop:conditional_step:push1"},
				{Op: isa.VM_SUMI, UID: uids[8], Comment: "junk:bogus_loop:conditional_step:add"},
				{Op: isa.VM_STL, Operands: []int{scratchAcc}, UID: uids[9], Comment: "junk:bogus_loop:conditional_step:store_acc"},
				{Op: isa.VM_IDLE, Operands: []int{skipLabel}, UID: uids[10], Comment: "junk:bogus_loop:conditional_step:skip_label"},
			}
		},
	},
}

func (p *BogusPass) Apply(fns []*ir.FunctionIR, rng *rand.Rand, labels *Labels) error {
	density := p.Density
	minIter := p.MinIter
	if minIter <= 0 {
		minIter = 3
	}
	maxIter := p.MaxIter
	if maxIter <= 0 {
		maxIter = 6
	}
	if maxIter < minIter {
		maxIter = minIter
	}

	labels.PassParams["bogus"] = map[string]interface{}{
		"density":        density,
		"min_iter":       minIter,
		"max_iter":       maxIter,
		"scratch_locals": 3,
	}

	for fnIdx, fn := range fns {
		fl := labels.GetFunctionLabels(fn.Name, fnIdx)

		origOps := collectOriginalOps(fn)

		// Check that all core scaffold ops are present.
		hasCore := true
		for _, op := range coreScaffoldOps {
			if !origOps[op] {
				hasCore = false
				break
			}
		}
		if !hasCore {
			continue
		}

		// Pick adaptive decrement and comparison ops from what's available.
		lc := pickLoopConfig(origOps)
		if lc == nil {
			continue
		}

		// Find templates whose extra ops are all in the original op set.
		var available []bogusTemplate
		for k, tmpl := range bogusTemplates {
			if !maskAllows(p.Templates, k) {
				continue
			}
			allPresent := true
			for _, op := range tmpl.extraOps {
				if !origOps[op] {
					allPresent = false
					break
				}
			}
			if allPresent {
				available = append(available, tmpl)
			}
		}
		if len(available) == 0 {
			continue
		}

		// Allocate 3 scratch locals: loop counter, accumulator, temp.
		scratchCtr := fn.NumLocals
		scratchAcc := fn.NumLocals + 1
		scratchTmp := fn.NumLocals + 2
		_ = scratchTmp // temp reserved for future templates
		fn.NumLocals += 3
		fl.BogusLocals = []int{scratchCtr, scratchAcc, scratchTmp}
		fl.Locals = fn.NumLocals

		// Walk instructions and insert bogus loops with probability density.
		// Stop inserting once approaching the REL16 jump limit (±32767 bytes).
		// A single bogus loop is ~20 instructions, each ~4 bytes ≈ ~80 bytes.
		// Cap at 8000 total instructions to stay safely within range.
		const maxInstrSafe = 8000
		var newInstrs []ir.Instr
		groupID := len(fl.DummyGroups)

		for _, instr := range fn.Instrs {
			if rng.Float64() < density && len(newInstrs) < maxInstrSafe {
				tmpl := available[rng.Intn(len(available))]
				iterCount := minIter + rng.Intn(maxIter-minIter+1)

				loop := generateBogusLoop(labels, fn, tmpl, scratchCtr, scratchAcc, iterCount, lc)

				uids := make([]int, len(loop))
				for i := range loop {
					uids[i] = loop[i].UID
				}
				fl.DummyGroups = append(fl.DummyGroups, DummyGroup{
					ID:   groupID,
					Kind: "bogus_loop",
					UIDs: uids,
				})
				groupID++
				newInstrs = append(newInstrs, loop...)
			}
			newInstrs = append(newInstrs, instr)
		}

		fn.Instrs = newInstrs
	}
	return nil
}

// generateBogusLoop generates the full instruction sequence for one bogus loop:
// accumulator init, counter init, loop head with condition, template body,
// counter decrement, loop back-edge, and exit label.
func generateBogusLoop(
	labels *Labels,
	fn *ir.FunctionIR,
	tmpl bogusTemplate,
	scratchCtr, scratchAcc int,
	iterCount int,
	lc *loopConfig,
) []ir.Instr {
	prefix := fmt.Sprintf("junk:bogus_loop:%s", tmpl.name)

	headLabel := labels.AllocUID()
	exitLabel := labels.AllocUID()

	constAccInit := findOrAddIntConst(fn, 1)
	constIterCount := findOrAddIntConst(fn, int64(iterCount))
	constCmp := findOrAddIntConst(fn, lc.cmpConst)

	// Decrement constant: 1 for DIFI (ctr - 1), -1 for SUMI (ctr + (-1)).
	var constDec int
	if lc.decOp == isa.VM_SUMI {
		constDec = findOrAddIntConst(fn, -1)
	} else {
		constDec = findOrAddIntConst(fn, 1)
	}

	var instrs []ir.Instr

	// === Init accumulator ===
	uid := labels.AllocUID()
	instrs = append(instrs, ir.Instr{Op: isa.VM_IMM, Operands: []int{constAccInit}, UID: uid, Comment: prefix + ":init_acc_push"})
	uid = labels.AllocUID()
	instrs = append(instrs, ir.Instr{Op: isa.VM_STL, Operands: []int{scratchAcc}, UID: uid, Comment: prefix + ":init_acc_store"})

	// === Init counter ===
	uid = labels.AllocUID()
	instrs = append(instrs, ir.Instr{Op: isa.VM_IMM, Operands: []int{constIterCount}, UID: uid, Comment: prefix + ":init_ctr_push"})
	uid = labels.AllocUID()
	instrs = append(instrs, ir.Instr{Op: isa.VM_STL, Operands: []int{scratchCtr}, UID: uid, Comment: prefix + ":init_ctr_store"})

	// === Loop head (label + condition) ===
	uid = labels.AllocUID()
	instrs = append(instrs, ir.Instr{Op: isa.VM_IDLE, Operands: []int{headLabel}, UID: uid, Comment: prefix + ":loop_head"})

	// Comparison: for most ops the order is "load ctr, push const, CMP".
	// For TLT/TLE (reversed) it is "push const, load ctr, CMP" so that
	// the comparison reads as "const < ctr" or "const <= ctr".
	if lc.cmpReversed {
		uid = labels.AllocUID()
		instrs = append(instrs, ir.Instr{Op: isa.VM_IMM, Operands: []int{constCmp}, UID: uid, Comment: prefix + ":push_cmp_const"})
		uid = labels.AllocUID()
		instrs = append(instrs, ir.Instr{Op: isa.VM_LDL, Operands: []int{scratchCtr}, UID: uid, Comment: prefix + ":load_ctr"})
	} else {
		uid = labels.AllocUID()
		instrs = append(instrs, ir.Instr{Op: isa.VM_LDL, Operands: []int{scratchCtr}, UID: uid, Comment: prefix + ":load_ctr"})
		uid = labels.AllocUID()
		instrs = append(instrs, ir.Instr{Op: isa.VM_IMM, Operands: []int{constCmp}, UID: uid, Comment: prefix + ":push_cmp_const"})
	}
	uid = labels.AllocUID()
	instrs = append(instrs, ir.Instr{Op: lc.cmpOp, UID: uid, Comment: prefix + ":cmp"})
	uid = labels.AllocUID()
	instrs = append(instrs, ir.Instr{Op: isa.VM_BRF, Operands: []int{exitLabel}, UID: uid, Comment: prefix + ":brf_exit"})

	// === Loop body (template) ===
	bodyInstrs := tmpl.emit(nil, labels, fn, scratchAcc, scratchCtr)
	instrs = append(instrs, bodyInstrs...)

	// === Decrement counter ===
	uid = labels.AllocUID()
	instrs = append(instrs, ir.Instr{Op: isa.VM_LDL, Operands: []int{scratchCtr}, UID: uid, Comment: prefix + ":dec_load_ctr"})
	uid = labels.AllocUID()
	instrs = append(instrs, ir.Instr{Op: isa.VM_IMM, Operands: []int{constDec}, UID: uid, Comment: prefix + ":dec_push"})
	uid = labels.AllocUID()
	instrs = append(instrs, ir.Instr{Op: lc.decOp, UID: uid, Comment: prefix + ":dec_op"})
	uid = labels.AllocUID()
	instrs = append(instrs, ir.Instr{Op: isa.VM_STL, Operands: []int{scratchCtr}, UID: uid, Comment: prefix + ":dec_store_ctr"})

	// === Loop back ===
	uid = labels.AllocUID()
	instrs = append(instrs, ir.Instr{Op: isa.VM_GOTO, Operands: []int{headLabel}, UID: uid, Comment: prefix + ":goto_head"})

	// === Exit ===
	uid = labels.AllocUID()
	instrs = append(instrs, ir.Instr{Op: isa.VM_IDLE, Operands: []int{exitLabel}, UID: uid, Comment: prefix + ":exit"})

	return instrs
}
