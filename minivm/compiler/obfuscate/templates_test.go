package obfuscate

import (
	"math/rand"
	"strings"
	"testing"

	"minivm/ir"
	"minivm/isa"
)

// TestBogusTemplateMask checks that a bogus template mask (ADR-035) admits only the enabled loop
// body templates; the labels do not carry the template name, so it is read from the IR comments.
func TestBogusTemplateMask(t *testing.T) {
	names := []string{"counter_sum", "counter_product", "conditional_step"}
	for k := range names {
		seen := map[string]bool{}
		for seed := int64(0); seed < 40; seed++ {
			fn := makeBogusEligibleFunction()
			p := NewBogusPass()
			p.Density = 0.5
			p.Templates = 1 << uint(k)
			if err := p.Apply([]*ir.FunctionIR{fn}, rand.New(rand.NewSource(seed)), NewLabels(seed, "test")); err != nil {
				t.Fatal(err)
			}
			for _, in := range fn.Instrs {
				for _, n := range names {
					if strings.Contains(in.Comment, "bogus_loop:"+n+":") {
						seen[n] = true
					}
				}
			}
		}
		for j, n := range names {
			if seen[n] != (j == k) {
				t.Errorf("mask only %d: template %s seen=%v", k, n, seen[n])
			}
		}
	}
}

// TestSelfCompareFamily checks the E1b family (mask bit 3): only self_compare predicates, guards built
// from the function's original operations, an always-taken VM_BRF and the matching dead-edge label.
func TestSelfCompareFamily(t *testing.T) {
	n := 0
	for seed := int64(0); seed < 40; seed++ {
		fn := makeBogusEligibleFunction()
		orig := collectOriginalOps(fn)
		p := NewOpaquePass()
		p.Families = 1 << 3
		labels := NewLabels(seed, "test")
		if err := p.Apply([]*ir.FunctionIR{fn}, rand.New(rand.NewSource(seed)), labels); err != nil {
			t.Fatal(err)
		}
		byUID := map[int]ir.Instr{}
		for _, in := range fn.Instrs {
			byUID[in.UID] = in
		}
		for _, fl := range labels.Functions {
			for _, op := range fl.OpaquePreds {
				n++
				if op.Family != "self_compare" || !op.DeadEdgeTaken {
					t.Errorf("seed %d: family %s dead_edge_taken_when %v", seed, op.Family, op.DeadEdgeTaken)
				}
				if br := byUID[op.BranchUID]; br.Op != isa.VM_BRF {
					t.Errorf("seed %d: branch op %v, want VM_BRF", seed, br.Op)
				}
				for _, u := range op.GuardUIDs {
					if !orig[byUID[u].Op] {
						t.Errorf("seed %d: guard op %v not in the original code", seed, byUID[u].Op)
					}
				}
			}
		}
	}
	if n == 0 {
		t.Fatal("no self_compare predicate inserted")
	}
}
