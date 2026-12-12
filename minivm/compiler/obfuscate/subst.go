package obfuscate

import (
	"fmt"
	"math/rand"

	"minivm/ir"
	"minivm/isa"
)

// SubstPass replaces individual arithmetic/comparison/boolean operations with
// semantically equivalent multi-instruction sequences. E.g., a + b becomes
// neg(b); a - (-b). This creates sequence-level challenges for the ML classifier
// (T2) which must learn algebraic equivalences.
type SubstPass struct {
	// Probability is the chance of substituting each eligible instruction.
	// Default: 0.50.
	Probability float64
}

// NewSubstPass returns a SubstPass with default parameters.
func NewSubstPass() *SubstPass {
	return &SubstPass{Probability: 0.50}
}

func (p *SubstPass) Name() string { return "subst" }

// substRule describes a single substitution scheme: which op it replaces and
// what ops the replacement sequence uses.
type substRule struct {
	scheme  string
	target  isa.Op   // the op to replace
	needOps []isa.Op // ops that must be in original set (op-identity constraint)
	// emit builds the replacement instruction sequence. It receives the
	// function IR (to add constants), the labels allocator, and the UID of
	// the original instruction. It returns the replacement instructions.
	emit func(fn *ir.FunctionIR, labels *Labels, origUID int) []ir.Instr
}

// substRules is the table of all substitution rules.
var substRules = []substRule{
	{
		// VM_SUMI -> VM_NEGI; VM_DIFI
		// [a,b] -> [a,-b] -> [a-(-b) = a+b]
		scheme:  "neg_sub",
		target:  isa.VM_SUMI,
		needOps: []isa.Op{isa.VM_NEGI, isa.VM_DIFI},
		emit: func(fn *ir.FunctionIR, labels *Labels, origUID int) []ir.Instr {
			uids := labels.AllocUIDs(2)
			return []ir.Instr{
				{Op: isa.VM_NEGI, UID: uids[0], Comment: fmt.Sprintf("subst:neg_sub:src=%d:neg", origUID)},
				{Op: isa.VM_DIFI, UID: uids[1], Comment: fmt.Sprintf("subst:neg_sub:src=%d:sub", origUID)},
			}
		},
	},
	{
		// VM_DIFI -> VM_NEGI; VM_SUMI
		// [a,b] -> [a,-b] -> [a+(-b) = a-b]
		scheme:  "neg_add",
		target:  isa.VM_DIFI,
		needOps: []isa.Op{isa.VM_NEGI, isa.VM_SUMI},
		emit: func(fn *ir.FunctionIR, labels *Labels, origUID int) []ir.Instr {
			uids := labels.AllocUIDs(2)
			return []ir.Instr{
				{Op: isa.VM_NEGI, UID: uids[0], Comment: fmt.Sprintf("subst:neg_add:src=%d:neg", origUID)},
				{Op: isa.VM_SUMI, UID: uids[1], Comment: fmt.Sprintf("subst:neg_add:src=%d:add", origUID)},
			}
		},
	},
	{
		// VM_NEGI -> VM_IMM(-1); VM_PRDI
		// [a] -> [a,-1] -> [a*(-1) = -a]
		scheme:  "mul_neg1",
		target:  isa.VM_NEGI,
		needOps: []isa.Op{isa.VM_IMM, isa.VM_PRDI},
		emit: func(fn *ir.FunctionIR, labels *Labels, origUID int) []ir.Instr {
			idx := len(fn.Constants)
			fn.Constants = append(fn.Constants, ir.IntVal(-1))
			uids := labels.AllocUIDs(2)
			return []ir.Instr{
				{Op: isa.VM_IMM, Operands: []int{idx}, UID: uids[0], Comment: fmt.Sprintf("subst:mul_neg1:src=%d:imm", origUID)},
				{Op: isa.VM_PRDI, UID: uids[1], Comment: fmt.Sprintf("subst:mul_neg1:src=%d:mul", origUID)},
			}
		},
	},
	{
		// VM_TEQ -> VM_DIFI; VM_IMM(0); VM_TEQ
		// [a,b] -> [a-b] -> [a-b,0] -> [(a-b)==0 = (a==b)]
		scheme:  "diff_eq_zero",
		target:  isa.VM_TEQ,
		needOps: []isa.Op{isa.VM_DIFI, isa.VM_IMM, isa.VM_TEQ},
		emit: func(fn *ir.FunctionIR, labels *Labels, origUID int) []ir.Instr {
			idx := len(fn.Constants)
			fn.Constants = append(fn.Constants, ir.IntVal(0))
			uids := labels.AllocUIDs(3)
			return []ir.Instr{
				{Op: isa.VM_DIFI, UID: uids[0], Comment: fmt.Sprintf("subst:diff_eq_zero:src=%d:sub", origUID)},
				{Op: isa.VM_IMM, Operands: []int{idx}, UID: uids[1], Comment: fmt.Sprintf("subst:diff_eq_zero:src=%d:imm", origUID)},
				{Op: isa.VM_TEQ, UID: uids[2], Comment: fmt.Sprintf("subst:diff_eq_zero:src=%d:eq", origUID)},
			}
		},
	},
	{
		// VM_TNE -> VM_DIFI; VM_IMM(0); VM_TNE
		scheme:  "diff_ne_zero",
		target:  isa.VM_TNE,
		needOps: []isa.Op{isa.VM_DIFI, isa.VM_IMM, isa.VM_TNE},
		emit: func(fn *ir.FunctionIR, labels *Labels, origUID int) []ir.Instr {
			idx := len(fn.Constants)
			fn.Constants = append(fn.Constants, ir.IntVal(0))
			uids := labels.AllocUIDs(3)
			return []ir.Instr{
				{Op: isa.VM_DIFI, UID: uids[0], Comment: fmt.Sprintf("subst:diff_ne_zero:src=%d:sub", origUID)},
				{Op: isa.VM_IMM, Operands: []int{idx}, UID: uids[1], Comment: fmt.Sprintf("subst:diff_ne_zero:src=%d:imm", origUID)},
				{Op: isa.VM_TNE, UID: uids[2], Comment: fmt.Sprintf("subst:diff_ne_zero:src=%d:ne", origUID)},
			}
		},
	},
	{
		// VM_TLT -> VM_DIFI; VM_IMM(0); VM_TLT
		scheme:  "diff_lt_zero",
		target:  isa.VM_TLT,
		needOps: []isa.Op{isa.VM_DIFI, isa.VM_IMM, isa.VM_TLT},
		emit: func(fn *ir.FunctionIR, labels *Labels, origUID int) []ir.Instr {
			idx := len(fn.Constants)
			fn.Constants = append(fn.Constants, ir.IntVal(0))
			uids := labels.AllocUIDs(3)
			return []ir.Instr{
				{Op: isa.VM_DIFI, UID: uids[0], Comment: fmt.Sprintf("subst:diff_lt_zero:src=%d:sub", origUID)},
				{Op: isa.VM_IMM, Operands: []int{idx}, UID: uids[1], Comment: fmt.Sprintf("subst:diff_lt_zero:src=%d:imm", origUID)},
				{Op: isa.VM_TLT, UID: uids[2], Comment: fmt.Sprintf("subst:diff_lt_zero:src=%d:lt", origUID)},
			}
		},
	},
	{
		// VM_TLE -> VM_DIFI; VM_IMM(0); VM_TLE
		scheme:  "diff_le_zero",
		target:  isa.VM_TLE,
		needOps: []isa.Op{isa.VM_DIFI, isa.VM_IMM, isa.VM_TLE},
		emit: func(fn *ir.FunctionIR, labels *Labels, origUID int) []ir.Instr {
			idx := len(fn.Constants)
			fn.Constants = append(fn.Constants, ir.IntVal(0))
			uids := labels.AllocUIDs(3)
			return []ir.Instr{
				{Op: isa.VM_DIFI, UID: uids[0], Comment: fmt.Sprintf("subst:diff_le_zero:src=%d:sub", origUID)},
				{Op: isa.VM_IMM, Operands: []int{idx}, UID: uids[1], Comment: fmt.Sprintf("subst:diff_le_zero:src=%d:imm", origUID)},
				{Op: isa.VM_TLE, UID: uids[2], Comment: fmt.Sprintf("subst:diff_le_zero:src=%d:le", origUID)},
			}
		},
	},
	{
		// VM_TGT -> VM_DIFI; VM_IMM(0); VM_TGT
		scheme:  "diff_gt_zero",
		target:  isa.VM_TGT,
		needOps: []isa.Op{isa.VM_DIFI, isa.VM_IMM, isa.VM_TGT},
		emit: func(fn *ir.FunctionIR, labels *Labels, origUID int) []ir.Instr {
			idx := len(fn.Constants)
			fn.Constants = append(fn.Constants, ir.IntVal(0))
			uids := labels.AllocUIDs(3)
			return []ir.Instr{
				{Op: isa.VM_DIFI, UID: uids[0], Comment: fmt.Sprintf("subst:diff_gt_zero:src=%d:sub", origUID)},
				{Op: isa.VM_IMM, Operands: []int{idx}, UID: uids[1], Comment: fmt.Sprintf("subst:diff_gt_zero:src=%d:imm", origUID)},
				{Op: isa.VM_TGT, UID: uids[2], Comment: fmt.Sprintf("subst:diff_gt_zero:src=%d:gt", origUID)},
			}
		},
	},
	{
		// VM_TGE -> VM_DIFI; VM_IMM(0); VM_TGE
		scheme:  "diff_ge_zero",
		target:  isa.VM_TGE,
		needOps: []isa.Op{isa.VM_DIFI, isa.VM_IMM, isa.VM_TGE},
		emit: func(fn *ir.FunctionIR, labels *Labels, origUID int) []ir.Instr {
			idx := len(fn.Constants)
			fn.Constants = append(fn.Constants, ir.IntVal(0))
			uids := labels.AllocUIDs(3)
			return []ir.Instr{
				{Op: isa.VM_DIFI, UID: uids[0], Comment: fmt.Sprintf("subst:diff_ge_zero:src=%d:sub", origUID)},
				{Op: isa.VM_IMM, Operands: []int{idx}, UID: uids[1], Comment: fmt.Sprintf("subst:diff_ge_zero:src=%d:imm", origUID)},
				{Op: isa.VM_TGE, UID: uids[2], Comment: fmt.Sprintf("subst:diff_ge_zero:src=%d:ge", origUID)},
			}
		},
	},
	{
		// VM_LNOT -> VM_IMM(false); VM_TEQ
		// [a] -> [a, false] -> [a == false = !a]
		scheme:  "eq_false",
		target:  isa.VM_LNOT,
		needOps: []isa.Op{isa.VM_IMM, isa.VM_TEQ},
		emit: func(fn *ir.FunctionIR, labels *Labels, origUID int) []ir.Instr {
			idx := len(fn.Constants)
			fn.Constants = append(fn.Constants, ir.BoolVal(false))
			uids := labels.AllocUIDs(2)
			return []ir.Instr{
				{Op: isa.VM_IMM, Operands: []int{idx}, UID: uids[0], Comment: fmt.Sprintf("subst:eq_false:src=%d:imm", origUID)},
				{Op: isa.VM_TEQ, UID: uids[1], Comment: fmt.Sprintf("subst:eq_false:src=%d:eq", origUID)},
			}
		},
	},
}

// substRulesByOp indexes the rules by their target op for fast lookup.
var substRulesByOp map[isa.Op][]substRule

func init() {
	substRulesByOp = make(map[isa.Op][]substRule)
	for _, r := range substRules {
		substRulesByOp[r.target] = append(substRulesByOp[r.target], r)
	}
}

func (p *SubstPass) Apply(fns []*ir.FunctionIR, rng *rand.Rand, labels *Labels) error {
	prob := p.Probability
	if prob <= 0 {
		prob = 0.50
	}

	labels.PassParams["subst"] = map[string]interface{}{
		"prob": prob,
	}

	for fnIdx, fn := range fns {
		fl := labels.GetFunctionLabels(fn.Name, fnIdx)

		// Collect the set of ops used by original code (for op-identity constraint).
		origOps := collectOriginalOps(fn)

		var newInstrs []ir.Instr
		groupID := len(fl.Substitutions) // start after any existing groups

		for _, instr := range fn.Instrs {
			// Only substitute original instructions (UID < passUIDBase).
			if instr.UID >= 1_000_000 {
				newInstrs = append(newInstrs, instr)
				continue
			}

			// Check if any substitution rule exists for this op.
			rules, ok := substRulesByOp[instr.Op]
			if !ok {
				newInstrs = append(newInstrs, instr)
				continue
			}

			// Filter rules by op-identity constraint: all ops used by the
			// replacement must already be in the original code.
			var eligible []substRule
			for _, r := range rules {
				allPresent := true
				for _, need := range r.needOps {
					if !origOps[need] {
						allPresent = false
						break
					}
				}
				if allPresent {
					eligible = append(eligible, r)
				}
			}

			if len(eligible) == 0 {
				newInstrs = append(newInstrs, instr)
				continue
			}

			// With probability, apply the substitution.
			if rng.Float64() >= prob {
				newInstrs = append(newInstrs, instr)
				continue
			}

			// Pick one rule at random (if multiple eligible).
			rule := eligible[rng.Intn(len(eligible))]

			// Emit the replacement sequence.
			replacement := rule.emit(fn, labels, instr.UID)

			// Record the substitution group.
			spanUIDs := make([]int, len(replacement))
			for i := range replacement {
				spanUIDs[i] = replacement[i].UID
			}
			fl.Substitutions = append(fl.Substitutions, SubstGroup{
				ID:          groupID,
				Scheme:      rule.scheme,
				OriginalOp:  isa.Lookup(instr.Op).Mnemonic,
				OriginalUID: instr.UID,
				SpanUIDs:    spanUIDs,
			})
			groupID++

			newInstrs = append(newInstrs, replacement...)
		}

		fn.Instrs = newInstrs
	}
	return nil
}
