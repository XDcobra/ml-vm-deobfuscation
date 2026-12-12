package corpus

// powBySquaring computes base^exp by square-and-multiply. Parity branch in
// the loop body; wraps like native Go on overflow. exp < 0 yields 1.
//
//mini:protect
func powBySquaring(base, exp int) int {
	result := 1
	for exp > 0 {
		if exp%2 == 1 {
			result *= base
		}
		base *= base
		exp /= 2
	}
	return result
}

var powBySquaringInputs = [][]int64{
	{0, 0}, {5, 0}, {0, 3}, {1, 100},
	{2, 10}, {3, 13}, {7, 7}, {10, 18},
	{-2, 31}, {2, 62}, {3, 40}, {123, 5},
}

func powBySquaringOracle(args ...int64) int64 {
	return int64(powBySquaring(int(args[0]), int(args[1])))
}
