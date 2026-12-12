package main

import "fmt"

// experimentConfigs are configs outside the 32-config grid (ADR-035). They are generated only when
// named in --configs, so the default grid and its manifest stay unchanged. Build seeds do not depend
// on the config, so an experiment build differs from the grid build of the same program and seed only
// through the pass parameters.
var experimentConfigs = append(append(templateHoldoutConfigs(), doseConfigs()...), novelFamilyConfigs()...)

// templateHoldoutConfigs returns the E1 configs: for a pass with n templates, "<base>@only<k>" keeps
// only template k and (n > 2) "<base>@no<k>" keeps all but template k.
func templateHoldoutConfigs() []Config {
	type spec struct {
		base   string
		passes []string
		params map[string]float64
		mask   string
		n      int
	}
	specs := []spec{
		{"opaque+permute", []string{"opaque", "permute"}, map[string]float64{"opaque_prob": 0.5}, "opaque_families", 3},
		{"encode+permute", []string{"encode", "permute"}, map[string]float64{"encode_prob": 0.5}, "encode_schemes", 2},
		{"junk+permute", []string{"junk", "permute"}, map[string]float64{"junk_density": 0.3}, "junk_kinds", 2},
		{"junk", []string{"junk"}, map[string]float64{"junk_density": 0.3}, "junk_kinds", 2},
		{"junk+opaque", []string{"junk", "opaque"}, map[string]float64{"junk_density": 0.3, "opaque_prob": 0.5}, "opaque_families", 3},
		{"junk+bogus", []string{"junk", "bogus"}, map[string]float64{"junk_density": 0.3, "bogus_density": 0.08}, "bogus_templates", 3},
	}
	var out []Config
	for _, s := range specs {
		all := (1 << s.n) - 1
		add := func(suffix string, mask int) {
			params := map[string]float64{s.mask: float64(mask)}
			for k, v := range s.params {
				params[k] = v
			}
			out = append(out, Config{Name: s.base + "@" + suffix, Passes: s.passes, Params: params})
		}
		for k := 0; k < s.n; k++ {
			add(fmt.Sprintf("only%d", k), 1<<k)
		}
		if s.n > 2 {
			for k := 0; k < s.n; k++ {
				add(fmt.Sprintf("no%d", k), all&^(1<<k))
			}
		}
	}
	return out
}

// doseConfigs returns the E7 configs: one insertion parameter of a pass varied while everything else
// keeps the grid value. Name "<base>@<param><percent>", e.g. "opaque+permute@opaque_prob25".
func doseConfigs() []Config {
	type spec struct {
		base   string
		passes []string
		params map[string]float64
		vary   string
		values []float64
	}
	specs := []spec{
		{"opaque+permute", []string{"opaque", "permute"}, map[string]float64{"opaque_prob": 0.5}, "opaque_prob", []float64{0.1, 0.25, 0.75, 1.0}},
		{"encode+permute", []string{"encode", "permute"}, map[string]float64{"encode_prob": 0.5}, "encode_prob", []float64{0.25, 1.0}},
		{"junk+permute", []string{"junk", "permute"}, map[string]float64{"junk_density": 0.3}, "junk_density", []float64{0.1, 0.5, 0.8}},
		{"junk", []string{"junk"}, map[string]float64{"junk_density": 0.3}, "junk_density", []float64{0.1, 0.5, 0.8}},
		{"junk+opaque", []string{"junk", "opaque"}, map[string]float64{"junk_density": 0.3, "opaque_prob": 0.5}, "opaque_prob", []float64{0.1, 0.25, 0.75, 1.0}},
		{"junk+bogus", []string{"junk", "bogus"}, map[string]float64{"junk_density": 0.3, "bogus_density": 0.08}, "bogus_density", []float64{0.02, 0.2}},
	}
	var out []Config
	for _, s := range specs {
		for _, v := range s.values {
			params := map[string]float64{}
			for k, x := range s.params {
				params[k] = x
			}
			params[s.vary] = v
			out = append(out, Config{Name: fmt.Sprintf("%s@%s%d", s.base, s.vary, int(v*100+0.5)), Passes: s.passes, Params: params})
		}
	}
	return out
}

// novelFamilyConfigs returns the E1b configs: only the structurally new opaque family
// self_compare (mask bit 3), which no default config uses.
func novelFamilyConfigs() []Config {
	return []Config{
		{Name: "opaque+permute@only3", Passes: []string{"opaque", "permute"},
			Params: map[string]float64{"opaque_prob": 0.5, "opaque_families": 8}},
		{Name: "junk+opaque@only3", Passes: []string{"junk", "opaque"},
			Params: map[string]float64{"junk_density": 0.3, "opaque_prob": 0.5, "opaque_families": 8}},
	}
}
