package corpus

// collatzLength counts the Collatz steps needed to reach 1. Unbounded
// data-dependent loop with a parity branch. n <= 1 yields 0.
//
//mini:protect
func collatzLength(n int) int {
	steps := 0
	for n > 1 {
		if n%2 == 0 {
			n /= 2
		} else {
			n = 3*n + 1
		}
		steps++
	}
	return steps
}

var collatzLengthInputs = [][]int64{
	{0}, {1}, {2}, {3}, {6}, {7}, {9}, {12}, {16}, {19}, {25}, {64},
}

func collatzLengthOracle(args ...int64) int64 {
	return int64(collatzLength(int(args[0])))
}
