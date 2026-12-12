package corpus

// factorialRec computes n! by linear self-recursion: one multiply per frame,
// call depth equals n.
//
//mini:protect
func factorialRec(n int) int {
	if n <= 1 {
		return 1
	}
	return n * factorialRec(n-1)
}

var factorialRecInputs = [][]int64{
	{0}, {1}, {2}, {3}, {4}, {6}, {8}, {9}, {11}, {13}, {16}, {20},
}

func factorialRecOracle(args ...int64) int64 {
	return int64(factorialRec(int(args[0])))
}
