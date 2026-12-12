package corpus

// sumDigits sums the decimal digits of n (%10 / /10 accumulation). The sign
// is dropped first.
//
//mini:protect
func sumDigits(n int) int {
	if n < 0 {
		n = -n
	}
	sum := 0
	for n > 0 {
		sum += n % 10
		n /= 10
	}
	return sum
}

var sumDigitsInputs = [][]int64{
	{0}, {5}, {10}, {-42}, {99}, {123}, {1000}, {98765}, {-271828}, {1234567890}, {999999999999}, {4611686018427387904},
}

func sumDigitsOracle(args ...int64) int64 {
	return int64(sumDigits(int(args[0])))
}
