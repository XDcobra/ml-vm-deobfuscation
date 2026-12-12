package obfuscate

import (
	"math/rand"

	"minivm/ir"
	"minivm/isa"
)

// OpaquePass inserts opaque predicates: conditional branches whose outcome is
// statically predetermined but data-dependent, so they cannot be
// constant-folded from the bytecode alone. The dead branch leads to dummy code.
type OpaquePass struct {
	// Probability is the chance of inserting before each original instruction
	// that starts a basic block. Default: 0.5.
	Probability float64
	// Families restricts the predicate families (bit k = families[k]); 0 = all (ADR-035).
	Families uint
}

// NewOpaquePass returns an OpaquePass with default parameters.
func NewOpaquePass() *OpaquePass {
	return &OpaquePass{Probability: 0.5}
}

func (p *OpaquePass) Name() string { return "opaque" }

// predicateFamily describes an always-true predicate family.
type predicateFamily struct {
	name string
	// emit generates the guard instructions that leave a boolean on the stack.
	// The boolean is true for the always-true branch (taken). The guard reads
	// the local at slot `readLocal` but writes nothing.
	emit func(rng *rand.Rand, labels *Labels, readLocal int) []ir.Instr
	// emitOps, when set, replaces emit: it may choose a variant from the ops the function's
	// original code uses (op-identity constraint) and returns nil when none is available.
	emitOps func(rng *rand.Rand, labels *Labels, fn *ir.FunctionIR, readLocal int, ops map[isa.Op]bool) []ir.Instr
	// useBRF: the predicate is always false and the guard ends in a VM_BRF that is always taken
	// (the default is an always-true predicate with VM_BRT).
	useBRF bool
}

// extraFamilies are predicate families outside the default list (ADR-035, experiment E1b). They
// are reachable only through a family mask (bit 3 = extraFamilies[0]), so builds without a mask
// draw exactly as before.
//
// self_compare is structurally unlike the default families: no squaring, an always-false
// comparison of a local with itself (x<x, x>x, x!=x or x-x!=0), only operations the function's
// original code uses, and the branch is the program's own VM_BRF.
var extraFamilies = []predicateFamily{
	{
		name:   "self_compare",
		useBRF: true,
		emitOps: func(rng *rand.Rand, labels *Labels, fn *ir.FunctionIR, readLocal int, ops map[isa.Op]bool) []ir.Instr {
			if !ops[isa.VM_LDL] || !ops[isa.VM_BRF] {
				return nil
			}
			type variant struct {
				need []isa.Op
				tail []isa.Op
			}
			cands := []variant{
				{[]isa.Op{isa.VM_TLT}, []isa.Op{isa.VM_TLT}},
				{[]isa.Op{isa.VM_TGT}, []isa.Op{isa.VM_TGT}},
				{[]isa.Op{isa.VM_TNE}, []isa.Op{isa.VM_TNE}},
				{[]isa.Op{isa.VM_DIFI, isa.VM_IMM, isa.VM_TNE}, []isa.Op{isa.VM_DIFI, isa.VM_IMM, isa.VM_TNE}},
			}
			var ok []variant
			for _, c := range cands {
				all := true
				for _, op := range c.need {
					all = all && ops[op]
				}
				if all {
					ok = append(ok, c)
				}
			}
			if len(ok) == 0 {
				return nil
			}
			v := ok[rng.Intn(len(ok))]
			out := []ir.Instr{
				{Op: isa.VM_LDL, Operands: []int{readLocal}, UID: labels.AllocUID(), Comment: "opaque:self_compare:load_x"},
				{Op: isa.VM_LDL, Operands: []int{readLocal}, UID: labels.AllocUID(), Comment: "opaque:self_compare:load_x2"},
			}
			for _, op := range v.tail {
				in := ir.Instr{Op: op, UID: labels.AllocUID(), Comment: "opaque:self_compare:op"}
				if op == isa.VM_IMM {
					in.Operands = []int{findOrAddIntConst(fn, 0)}
				}
				out = append(out, in)
			}
			return out
		},
	},
}

// families are the three always-true predicate families from the spec.
// Each holds under int64 wraparound because parity is preserved mod 2^64.
var families = []predicateFamily{
	{
		// (x*x - x) % 2 == 0, i.e. x(x-1) is always even.
		name: "sq_minus_x_even",
		emit: func(rng *rand.Rand, labels *Labels, readLocal int) []ir.Instr {
			// Stack: -> x, x, *, x, -, 2, %, 0, ==
			// LDL x; COPY; PRDI; LDL x; DIFI; IMM(2); REMI; IMM(0); TEQ
			// But COPY is never emitted by lowering and would leak op identity.
			// Use LDL twice instead.
			uids := labels.AllocUIDs(9)
			return []ir.Instr{
				{Op: isa.VM_LDL, Operands: []int{readLocal}, UID: uids[0], Comment: "opaque:sq_minus_x_even:load_x"},
				{Op: isa.VM_LDL, Operands: []int{readLocal}, UID: uids[1], Comment: "opaque:sq_minus_x_even:load_x2"},
				{Op: isa.VM_PRDI, UID: uids[2], Comment: "opaque:sq_minus_x_even:mul"},     // x*x
				{Op: isa.VM_LDL, Operands: []int{readLocal}, UID: uids[3], Comment: "opaque:sq_minus_x_even:load_x3"},
				{Op: isa.VM_DIFI, UID: uids[4], Comment: "opaque:sq_minus_x_even:sub"},      // x*x - x
				{Op: isa.VM_IMM, Operands: []int{-2}, UID: uids[5], Comment: "opaque:sq_minus_x_even:push2"}, // placeholder const index
				{Op: isa.VM_REMI, UID: uids[6], Comment: "opaque:sq_minus_x_even:mod"},      // % 2
				{Op: isa.VM_IMM, Operands: []int{-3}, UID: uids[7], Comment: "opaque:sq_minus_x_even:push0"}, // placeholder const index
				{Op: isa.VM_TEQ, UID: uids[8], Comment: "opaque:sq_minus_x_even:eq"},        // == 0 -> true
			}
		},
	},
	{
		// (x*x) % 4 != 2  — squares are 0 or 1 mod 4.
		name: "sq_mod4_ne2",
		emit: func(rng *rand.Rand, labels *Labels, readLocal int) []ir.Instr {
			uids := labels.AllocUIDs(7)
			return []ir.Instr{
				{Op: isa.VM_LDL, Operands: []int{readLocal}, UID: uids[0], Comment: "opaque:sq_mod4_ne2:load_x"},
				{Op: isa.VM_LDL, Operands: []int{readLocal}, UID: uids[1], Comment: "opaque:sq_mod4_ne2:load_x2"},
				{Op: isa.VM_PRDI, UID: uids[2], Comment: "opaque:sq_mod4_ne2:mul"},
				{Op: isa.VM_IMM, Operands: []int{-4}, UID: uids[3], Comment: "opaque:sq_mod4_ne2:push4"},
				{Op: isa.VM_REMI, UID: uids[4], Comment: "opaque:sq_mod4_ne2:mod"},
				{Op: isa.VM_IMM, Operands: []int{-5}, UID: uids[5], Comment: "opaque:sq_mod4_ne2:push2"},
				{Op: isa.VM_TNE, UID: uids[6], Comment: "opaque:sq_mod4_ne2:ne"},
			}
		},
	},
	{
		// (x*x + x + 1) % 2 != 0 — x(x+1)+1 is always odd.
		name: "sq_plus_x_plus1_odd",
		emit: func(rng *rand.Rand, labels *Labels, readLocal int) []ir.Instr {
			uids := labels.AllocUIDs(10)
			return []ir.Instr{
				{Op: isa.VM_LDL, Operands: []int{readLocal}, UID: uids[0], Comment: "opaque:sq_plus_x_plus1_odd:load_x"},
				{Op: isa.VM_LDL, Operands: []int{readLocal}, UID: uids[1], Comment: "opaque:sq_plus_x_plus1_odd:load_x2"},
				{Op: isa.VM_PRDI, UID: uids[2], Comment: "opaque:sq_plus_x_plus1_odd:mul"},
				{Op: isa.VM_LDL, Operands: []int{readLocal}, UID: uids[3], Comment: "opaque:sq_plus_x_plus1_odd:load_x3"},
				{Op: isa.VM_SUMI, UID: uids[4], Comment: "opaque:sq_plus_x_plus1_odd:add_x"},
				{Op: isa.VM_IMM, Operands: []int{-6}, UID: uids[5], Comment: "opaque:sq_plus_x_plus1_odd:push1"},
				{Op: isa.VM_SUMI, UID: uids[6], Comment: "opaque:sq_plus_x_plus1_odd:add1"},
				{Op: isa.VM_IMM, Operands: []int{-7}, UID: uids[7], Comment: "opaque:sq_plus_x_plus1_odd:push2"},
				{Op: isa.VM_REMI, UID: uids[8], Comment: "opaque:sq_plus_x_plus1_odd:mod"},
				{Op: isa.VM_IMM, Operands: []int{-8}, UID: uids[9], Comment: "opaque:sq_plus_x_plus1_odd:push0"},
				// TNE would follow but we need one more instruction
			}
			// Actually, we need the TNE at the end too.
		},
	},
}

func (p *OpaquePass) Apply(fns []*ir.FunctionIR, rng *rand.Rand, labels *Labels) error {
	prob := p.Probability
	if prob <= 0 {
		prob = 0.5
	}

	labels.PassParams["opaque"] = map[string]interface{}{
		"prob":     prob,
		"dead_len": []int{2, 5},
	}
	if p.Families != 0 {
		labels.PassParams["opaque"].(map[string]interface{})["families_mask"] = int(p.Families)
	}

	for fnIdx, fn := range fns {
		fl := labels.GetFunctionLabels(fn.Name, fnIdx)
		if fn.NumParams == 0 {
			// No locals to read for the predicate — skip this function.
			continue
		}

		// Add constants needed by opaque predicates to the function's pool.
		// We use negative operand indices as placeholders, then resolve them.
		constMap := addOpaqueConstants(fn)

		opaqueID := len(fl.OpaquePreds)
		origOps := collectOriginalOps(fn)
		var newInstrs []ir.Instr

		for i, instr := range fn.Instrs {
			if rng.Float64() < prob {
				// Pick a random live local to read (any param slot is safe).
				readLocal := rng.Intn(fn.NumParams)

				// Pick a random family.
				family := families[rng.Intn(len(families))]
				if p.Families != 0 {
					var allowed []predicateFamily
					for k, f := range append(append([]predicateFamily{}, families...), extraFamilies...) {
						if maskAllows(p.Families, k) {
							allowed = append(allowed, f)
						}
					}
					family = allowed[rng.Intn(len(allowed))]
				}

				// Generate the guard and dead block.
				guard, branch, deadBlock := generateOpaquePredicate(
					rng, labels, fn, family, readLocal, constMap, origOps,
				)
				if len(guard) == 0 {
					newInstrs = append(newInstrs, instr)
					continue
				}

				// Record in labels.
				guardUIDs := make([]int, len(guard))
				for j := range guard {
					guardUIDs[j] = guard[j].UID
				}
				deadUIDs := make([]int, len(deadBlock))
				for j := range deadBlock {
					deadUIDs[j] = deadBlock[j].UID
				}

				// DeadEdgeTaken: guard value under which the fall-through (dead) edge would be taken --
				// false for the always-true VM_BRT families, true for the always-false VM_BRF family.
				fl.OpaquePreds = append(fl.OpaquePreds, OpaquePredicate{
					ID:            opaqueID,
					Family:        family.name,
					ReadsLocal:    readLocal,
					GuardUIDs:     guardUIDs,
					BranchUID:     branch.UID,
					DeadEdgeTaken: family.useBRF,
					DeadBlockUIDs: deadUIDs,
					GuardsBlock:   i,
				})
				opaqueID++

				// Insert: guard -> BRT(skipLabel) -> dead block -> label(skipLabel) -> original instruction.
				// The guard evaluates to true, so BRT jumps over the dead block.
				// We use label-based jumps: a VM_IDLE label marker at the target,
				// and the label ID as the BRT operand.
				skipLabel := labels.AllocUID()
				newInstrs = append(newInstrs, guard...)
				branch.Operands = []int{skipLabel}
				newInstrs = append(newInstrs, branch)
				newInstrs = append(newInstrs, deadBlock...)
				// Label marker at the skip target (after dead block, before original instruction).
				newInstrs = append(newInstrs, ir.Instr{
					Op:       isa.VM_IDLE,
					Operands: []int{skipLabel},
					UID:      labels.AllocUID(),
					Comment:  "opaque:skip_label",
				})
			}
			newInstrs = append(newInstrs, instr)
		}
		fn.Instrs = newInstrs
	}
	return nil
}

// addOpaqueConstants adds the constants needed by opaque predicates (0, 1, 2, 4)
// to the function's constant pool and returns a map from placeholder negative
// indices to actual pool indices.
func addOpaqueConstants(fn *ir.FunctionIR) map[int]int {
	m := make(map[int]int)

	// Find or add each needed constant.
	needed := map[int]int64{
		-2: 2, // for % 2
		-3: 0, // for == 0
		-4: 4, // for % 4
		-5: 2, // for != 2
		-6: 1, // for + 1
		-7: 2, // for % 2
		-8: 0, // for != 0
	}

	// Fixed order: ranging over the map would append constants to the pool in a
	// random order and make the bytecode differ between runs.
	for placeholder := -2; placeholder >= -8; placeholder-- {
		m[placeholder] = findOrAddIntConst(fn, needed[placeholder])
	}
	return m
}

// findOrAddIntConst finds an existing int constant with the given value, or
// adds one and returns its index.
func findOrAddIntConst(fn *ir.FunctionIR, val int64) int {
	for i, c := range fn.Constants {
		if c.Kind == ir.Int && c.I64 == val {
			return i
		}
	}
	idx := len(fn.Constants)
	fn.Constants = append(fn.Constants, ir.IntVal(val))
	return idx
}

// generateOpaquePredicate generates the guard instructions, the branch
// instruction, and the dead block for one opaque predicate.
func generateOpaquePredicate(
	rng *rand.Rand,
	labels *Labels,
	fn *ir.FunctionIR,
	family predicateFamily,
	readLocal int,
	constMap map[int]int,
	origOps map[isa.Op]bool,
) (guard []ir.Instr, branch ir.Instr, deadBlock []ir.Instr) {
	// Generate guard instructions.
	if family.emitOps != nil {
		guard = family.emitOps(rng, labels, fn, readLocal, origOps)
		if len(guard) == 0 {
			return nil, ir.Instr{}, nil
		}
	} else {
		guard = family.emit(rng, labels, readLocal)
	}

	// Resolve placeholder constant indices in guard instructions.
	for i := range guard {
		if guard[i].Op == isa.VM_IMM && len(guard[i].Operands) > 0 && guard[i].Operands[0] < 0 {
			if idx, ok := constMap[guard[i].Operands[0]]; ok {
				guard[i].Operands[0] = idx
			}
		}
	}

	// For sq_plus_x_plus1_odd, we need to add the final TNE instruction
	// that was mentioned in the emit function comment.
	if family.name == "sq_plus_x_plus1_odd" {
		uid := labels.AllocUID()
		// Resolve the last IMM (push 0) in the guard.
		zeroIdx := findOrAddIntConst(fn, 0)
		guard = append(guard, ir.Instr{
			Op:       isa.VM_TNE,
			UID:      uid,
			Comment:  "opaque:sq_plus_x_plus1_odd:ne",
		})
		// Fix the last IMM operand before TNE to be 0.
		for j := len(guard) - 2; j >= 0; j-- {
			if guard[j].Op == isa.VM_IMM && len(guard[j].Operands) > 0 && guard[j].Operands[0] < 0 {
				guard[j].Operands[0] = zeroIdx
				break
			}
		}
	}

	// Generate the BRT instruction (always-true guard -> skip dead block).
	branchUID := labels.AllocUID()
	branch = ir.Instr{
		Op:      isa.VM_BRT,
		UID:     branchUID,
		Comment: "opaque:branch",
	}
	if family.useBRF {
		branch.Op = isa.VM_BRF // always-false predicate: VM_BRF always jumps over the dead block
	}

	// Generate dead block (2-4 dummy instructions).
	deadLen := 2 + rng.Intn(3) // 2..4
	deadBlock = generateDeadBlock(rng, labels, fn, deadLen)

	return guard, branch, deadBlock
}

// generateDeadBlock generates a sequence of dummy instructions for the dead
// branch of an opaque predicate. These instructions will never execute.
func generateDeadBlock(
	rng *rand.Rand,
	labels *Labels,
	fn *ir.FunctionIR,
	length int,
) []ir.Instr {
	instrs := make([]ir.Instr, 0, length)
	// Generate push-pop pairs to fill the dead block.
	for len(instrs) < length {
		constIdx := findOrAddIntConst(fn, int64(rng.Intn(100)))
		uid1 := labels.AllocUID()
		instrs = append(instrs, ir.Instr{
			Op:       isa.VM_IMM,
			Operands: []int{constIdx},
			UID:      uid1,
			Comment:  "opaque:dead_block",
		})
		if len(instrs) < length {
			uid2 := labels.AllocUID()
			instrs = append(instrs, ir.Instr{
				Op:      isa.VM_DROP,
				UID:     uid2,
				Comment: "opaque:dead_block",
			})
		}
	}
	return instrs[:length]
}
