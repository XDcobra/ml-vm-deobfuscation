package corpus

// isPrime tests primality by trial division with early exit. The corpus's
// bool-returning program.
//
//mini:protect
func isPrime(n int) bool {
	if n < 2 {
		return false
	}
	for d := 2; d*d <= n; d++ {
		if n%d == 0 {
			return false
		}
	}
	return true
}

var isPrimeInputs = [][]int64{
	{0}, {1}, {2}, {4}, {17}, {91}, {97}, {221}, {997}, {1001}, {7919}, {8633},
}

// isPrimeOracle returns 1 for true and 0 for false.
func isPrimeOracle(args ...int64) int64 {
	if isPrime(int(args[0])) {
		return 1
	}
	return 0
}
