package obfuscate

// Template masks (ADR-035, experiment E1). A pass with several templates can be restricted to a
// subset of them: bit k of the mask enables template k in the pass's template list order. A zero
// mask means "all templates" and leaves every random draw exactly as without the mask, so builds of
// configs that do not set a mask are byte-identical to builds made before masks existed.

// maskAllows reports whether template k is enabled by mask (0 = all).
func maskAllows(mask uint, k int) bool { return mask == 0 || mask&(1<<uint(k)) != 0 }

// maskCount returns the number of enabled templates out of n.
func maskCount(mask uint, n int) int {
	c := 0
	for k := 0; k < n; k++ {
		if maskAllows(mask, k) {
			c++
		}
	}
	return c
}
