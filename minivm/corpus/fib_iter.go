package corpus

// fibIter computes the n-th Fibonacci number with a counted loop and a
// two-variable rotation.
//
//mini:protect
func fibIter(n int) int {
	a := 0
	b := 1
	for i := 0; i < n; i++ {
		t := a + b
		a = b
		b = t
	}
	return a
}

var fibIterInputs = [][]int64{
	{0}, {1}, {2}, {3}, {5}, {8}, {13}, {21}, {34}, {50}, {70}, {90},
}

func fibIterOracle(args ...int64) int64 {
	return int64(fibIter(int(args[0])))
}
