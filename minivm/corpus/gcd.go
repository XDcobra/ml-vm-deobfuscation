package corpus

// gcd computes the greatest common divisor with the iterative Euclidean
// algorithm. Modular-arithmetic loop; the running example of the docs.
//
//mini:protect
func gcd(a, b int) int {
	for b != 0 {
		t := a % b
		a = b
		b = t
	}
	return a
}

var gcdInputs = [][]int64{
	{0, 0}, {0, 7}, {7, 0}, {1, 1},
	{48, 36}, {100, 75}, {17, 5}, {1071, 462},
	{270, 192}, {89, 55}, {1000000, 999983}, {123456, 7890},
}

func gcdOracle(args ...int64) int64 {
	return int64(gcd(int(args[0]), int(args[1])))
}
