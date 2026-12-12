package corpus

// fibRec computes the n-th Fibonacci number by binary recursion: two calls
// per frame, a wide call tree of tiny frames. Inputs stay small because the
// trace length grows exponentially in n.
//
//mini:protect
func fibRec(n int) int {
	if n < 2 {
		return n
	}
	return fibRec(n-1) + fibRec(n-2)
}

var fibRecInputs = [][]int64{
	{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}, {10}, {11},
}

func fibRecOracle(args ...int64) int64 {
	return int64(fibRec(int(args[0])))
}
