package corpus

// isqrtNewton computes the integer square root of n using Newton's method
// (Heron's method). Converges to floor(sqrt(n)) in O(log n) iterations.
// n < 0 yields 0.
//
//mini:protect
func isqrtNewton(n int) int {
	if n <= 0 {
		return 0
	}
	x := n
	for {
		x1 := (x + n/x) / 2
		if x1 >= x {
			return x
		}
		x = x1
	}
}

var isqrtNewtonInputs = [][]int64{
	{0}, {1}, {2}, {3}, {4}, {9}, {15}, {16}, {100}, {144}, {1000}, {1000000},
}

func isqrtNewtonOracle(args ...int64) int64 {
	return int64(isqrtNewton(int(args[0])))
}
