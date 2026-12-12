package corpus

// largestPrimeFactor returns the largest prime factor of n. For n <= 1
// the result is 0. Uses trial division up to sqrt(n).
//
//mini:protect
func largestPrimeFactor(n int) int {
	if n <= 1 {
		return 0
	}
	largest := 0
	// Remove factors of 2.
	for n%2 == 0 {
		largest = 2
		n /= 2
	}
	// Try odd factors from 3 upward.
	d := 3
	for d*d <= n {
		for n%d == 0 {
			largest = d
			n /= d
		}
		d += 2
	}
	// If n > 1 then it is prime.
	if n > 1 {
		largest = n
	}
	return largest
}

var largestPrimeFactorInputs = [][]int64{
	{0}, {1}, {2}, {3}, {4}, {6}, {12}, {17}, {100}, {97}, {1001}, {2310},
}

func largestPrimeFactorOracle(args ...int64) int64 {
	return int64(largestPrimeFactor(int(args[0])))
}
