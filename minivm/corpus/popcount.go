package corpus

// popcount counts the set bits of a non-negative n using repeated %2 and /2
// (the ISA has no bitwise operators). n <= 0 yields 0.
//
//mini:protect
func popcount(n int) int {
	count := 0
	for n > 0 {
		count += n % 2
		n /= 2
	}
	return count
}

var popcountInputs = [][]int64{
	{0}, {1}, {2}, {3}, {7}, {8}, {255}, {256}, {1023}, {43690}, {123456789}, {4294967295},
}

func popcountOracle(args ...int64) int64 {
	return int64(popcount(int(args[0])))
}
