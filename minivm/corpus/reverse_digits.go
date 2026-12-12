package corpus

// reverseDigits reverses the decimal digits of n. The sign is dropped first.
// reverseDigits(0) = 0.
//
//mini:protect
func reverseDigits(n int) int {
	if n < 0 {
		n = -n
	}
	rev := 0
	for n > 0 {
		rev = rev*10 + n%10
		n /= 10
	}
	return rev
}

var reverseDigitsInputs = [][]int64{
	{0}, {1}, {10}, {12}, {123}, {1000}, {9999}, {-42}, {12345}, {100200}, {987654321}, {1000000001},
}

func reverseDigitsOracle(args ...int64) int64 {
	return int64(reverseDigits(int(args[0])))
}
