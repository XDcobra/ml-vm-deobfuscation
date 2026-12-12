package obfuscate

import (
	"math/rand"

	"minivm/ir"
	"minivm/isa"
)

// JunkPass inserts semantically neutral (dummy) instruction sequences into the
// IR. Each inserted instruction is marked is_dummy=true in the labels. The pass
// allocates scratch locals beyond the function's real local count so dummy
// stores never interfere with real data.
type JunkPass struct {
	// Density is the probability of inserting one junk group before each
	// original instruction. Default: 0.30.
	Density float64
	// Kinds restricts the group kinds (bit 0 = net_zero, bit 1 = dead_store); 0 = both (ADR-035).
	Kinds uint
}

// NewJunkPass returns a JunkPass with the default density.
func NewJunkPass() *JunkPass {
	return &JunkPass{Density: 0.30}
}

func (p *JunkPass) Name() string { return "junk" }

// minGroupsPerFunction is the minimum number of junk groups every function
// should have. If the density-driven loop produces fewer groups, the fallback
// inserts dead_store groups (VM_IMM + VM_STL) at random positions, provided
// the original code uses those ops.
const minGroupsPerFunction = 2

func (p *JunkPass) Apply(fns []*ir.FunctionIR, rng *rand.Rand, labels *Labels) error {
	density := p.Density
	if density <= 0 {
		density = 0.30
	}

	labels.PassParams["junk"] = map[string]interface{}{
		"density":        density,
		"group_len":      []int{2, 4},
		"scratch_locals": 2,
		"min_groups":     minGroupsPerFunction,
	}
	if p.Kinds != 0 {
		labels.PassParams["junk"].(map[string]interface{})["kinds_mask"] = int(p.Kinds)
	}

	for fnIdx, fn := range fns {
		fl := labels.GetFunctionLabels(fn.Name, fnIdx)

		// Allocate 2 scratch locals that real code never touches.
		scratch0 := fn.NumLocals
		scratch1 := fn.NumLocals + 1
		fn.NumLocals += 2
		fl.ScratchLocals = []int{scratch0, scratch1}
		fl.Locals = fn.NumLocals

		// Collect the set of ops used by original code (for op-identity constraint).
		origOps := collectOriginalOps(fn)

		// Collect constants from the function's pool for junk immediates.
		constIndices := collectConstIndices(fn)

		var newInstrs []ir.Instr
		groupID := len(fl.DummyGroups) // start after any existing groups

		for _, instr := range fn.Instrs {
			// With probability density, insert a junk group before this instruction.
			if rng.Float64() < density {
				group, kind := generateJunkGroup(
					rng, labels, fn, origOps, constIndices,
					scratch0, scratch1, p.Kinds,
				)
				if len(group) > 0 {
					uids := make([]int, len(group))
					for i := range group {
						uids[i] = group[i].UID
					}
					fl.DummyGroups = append(fl.DummyGroups, DummyGroup{
						ID:   groupID,
						Kind: kind,
						UIDs: uids,
					})
					groupID++
					newInstrs = append(newInstrs, group...)
				}
			}
			newInstrs = append(newInstrs, instr)
		}

		// Fallback: guarantee at least minGroupsPerFunction groups. If the
		// density-based loop produced fewer (e.g. very short function or bad
		// luck), force-insert dead_store groups at random positions, provided
		// the original code uses VM_IMM and VM_STL.
		fallbackDS := origOps[isa.VM_IMM] && origOps[isa.VM_STL] && maskAllows(p.Kinds, 1)
		fallbackNZ := !fallbackDS && origOps[isa.VM_IMM] && origOps[isa.VM_DROP] && maskAllows(p.Kinds, 0)
		for len(fl.DummyGroups) < minGroupsPerFunction && (fallbackDS || fallbackNZ) && len(newInstrs) > 0 {
			var group []ir.Instr
			kind := "dead_store"
			if fallbackDS {
				group = generateDeadStore(rng, labels, fn, constIndices, scratch0, scratch1)
			} else {
				group, kind = generateNetZero(rng, labels, fn, constIndices), "net_zero"
			}
			uids := make([]int, len(group))
			for i := range group {
				uids[i] = group[i].UID
			}
			fl.DummyGroups = append(fl.DummyGroups, DummyGroup{
				ID:   groupID,
				Kind: kind,
				UIDs: uids,
			})
			groupID++
			// Insert at a random position.
			pos := rng.Intn(len(newInstrs) + 1)
			tail := make([]ir.Instr, len(newInstrs[pos:]))
			copy(tail, newInstrs[pos:])
			newInstrs = append(newInstrs[:pos], group...)
			newInstrs = append(newInstrs, tail...)
		}

		fn.Instrs = newInstrs
	}
	return nil
}

// collectOriginalOps returns the set of ops used in the function's original code.
// Per the spec, junk must only use ops that the original code uses.
func collectOriginalOps(fn *ir.FunctionIR) map[isa.Op]bool {
	ops := make(map[isa.Op]bool)
	for _, instr := range fn.Instrs {
		ops[instr.Op] = true
	}
	return ops
}

// collectConstIndices returns indices into the function's constant pool that
// hold integer values, for use as junk immediates.
func collectConstIndices(fn *ir.FunctionIR) []int {
	var indices []int
	for i, c := range fn.Constants {
		if c.Kind == ir.Int {
			indices = append(indices, i)
		}
	}
	return indices
}

// generateJunkGroup creates a group of dummy instructions. It returns the
// instructions and the kind string. The group is stack-neutral.
func generateJunkGroup(
	rng *rand.Rand,
	labels *Labels,
	fn *ir.FunctionIR,
	origOps map[isa.Op]bool,
	constIndices []int,
	scratch0, scratch1 int,
	kinds uint,
) ([]ir.Instr, string) {
	// Choose kind based on what ops are available.
	// net_zero needs VM_IMM + VM_DROP.
	// dead_store needs VM_IMM + VM_STL.
	canNetZero := origOps[isa.VM_IMM] && origOps[isa.VM_DROP] && maskAllows(kinds, 0)
	canDeadStore := origOps[isa.VM_IMM] && origOps[isa.VM_STL] && maskAllows(kinds, 1)

	if !canNetZero && !canDeadStore {
		// Cannot generate junk without leaking new ops.
		return nil, ""
	}

	// Weight net_zero and dead_store equally when both available.
	var kind string
	if canNetZero && canDeadStore {
		if rng.Float64() < 0.5 {
			kind = "net_zero"
		} else {
			kind = "dead_store"
		}
	} else if canNetZero {
		kind = "net_zero"
	} else {
		kind = "dead_store"
	}

	switch kind {
	case "net_zero":
		return generateNetZero(rng, labels, fn, constIndices), kind
	case "dead_store":
		return generateDeadStore(rng, labels, fn, constIndices, scratch0, scratch1), kind
	default:
		return nil, ""
	}
}

// generateNetZero creates a push-pop pair: VM_IMM constIdx; VM_DROP.
// Stack effect: net zero.
func generateNetZero(
	rng *rand.Rand,
	labels *Labels,
	fn *ir.FunctionIR,
	constIndices []int,
) []ir.Instr {
	// Pick a constant from the pool, or add a small integer.
	constIdx := pickOrAddConst(rng, fn, constIndices)

	uid1 := labels.AllocUID()
	uid2 := labels.AllocUID()
	return []ir.Instr{
		{Op: isa.VM_IMM, Operands: []int{constIdx}, UID: uid1, Comment: "junk:net_zero:push"},
		{Op: isa.VM_DROP, Operands: nil, UID: uid2, Comment: "junk:net_zero:drop"},
	}
}

// generateDeadStore creates: VM_IMM constIdx; VM_STL scratchSlot.
// Stack effect: net zero (push then store pops).
func generateDeadStore(
	rng *rand.Rand,
	labels *Labels,
	fn *ir.FunctionIR,
	constIndices []int,
	scratch0, scratch1 int,
) []ir.Instr {
	constIdx := pickOrAddConst(rng, fn, constIndices)
	slot := scratch0
	if rng.Intn(2) == 1 {
		slot = scratch1
	}

	uid1 := labels.AllocUID()
	uid2 := labels.AllocUID()
	return []ir.Instr{
		{Op: isa.VM_IMM, Operands: []int{constIdx}, UID: uid1, Comment: "junk:dead_store:push"},
		{Op: isa.VM_STL, Operands: []int{slot}, UID: uid2, Comment: "junk:dead_store:store"},
	}
}

// pickOrAddConst picks a random existing integer constant index, or adds a
// small integer to the pool and returns its index. Junk immediates should be
// distributionally similar to real code constants.
func pickOrAddConst(rng *rand.Rand, fn *ir.FunctionIR, constIndices []int) int {
	if len(constIndices) > 0 && rng.Float64() < 0.7 {
		return constIndices[rng.Intn(len(constIndices))]
	}
	// Add a small integer constant.
	val := int64(rng.Intn(100) - 50) // range [-50, 49]
	idx := len(fn.Constants)
	fn.Constants = append(fn.Constants, ir.IntVal(val))
	return idx
}
