package corpus

// countDivisors counts the number of positive divisors of n. For n <= 0
// the result is 0.
//
//mini:protect
func countDivisors(n int) int {
	if n <= 0 {
		return 0
	}
	count := 0
	for d := 1; d*d <= n; d++ {
		if n%d == 0 {
			count++
			if d != n/d {
				count++
			}
		}
	}
	return count
}

var countDivisorsInputs = [][]int64{
	{0}, {1}, {2}, {3}, {4}, {6}, {12}, {16}, {28}, {100}, {97}, {360},
}

func countDivisorsOracle(args ...int64) int64 {
	return int64(countDivisors(int(args[0])))
}
