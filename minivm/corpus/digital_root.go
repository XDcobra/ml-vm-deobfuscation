package corpus

// digitalRoot computes the repeated digit sum of n until the result is a
// single digit (< 10). The sign is dropped first. digitalRoot(0) = 0.
//
//mini:protect
func digitalRoot(n int) int {
	if n < 0 {
		n = -n
	}
	for n >= 10 {
		sum := 0
		for n > 0 {
			sum += n % 10
			n /= 10
		}
		n = sum
	}
	return n
}

var digitalRootInputs = [][]int64{
	{0}, {5}, {9}, {10}, {18}, {39}, {99}, {123}, {9999}, {-42}, {123456789}, {999999999},
}

func digitalRootOracle(args ...int64) int64 {
	return int64(digitalRoot(int(args[0])))
}
