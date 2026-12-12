package corpus

// ackermann computes the Ackermann function for small m, n. Because it grows
// hyper-exponentially, inputs are capped at m <= 2, n <= 3 so every vector
// terminates well within 1,500 T1 steps.
//
//mini:protect
func ackermann(m, n int) int {
	if m == 0 {
		return n + 1
	}
	if n == 0 {
		return ackermann(m-1, 1)
	}
	return ackermann(m-1, ackermann(m, n-1))
}

var ackermannInputs = [][]int64{
	{0, 0}, {0, 1}, {0, 5}, {1, 0},
	{1, 1}, {1, 2}, {1, 5}, {2, 0},
	{2, 1}, {2, 2}, {2, 3}, {1, 3},
}

func ackermannOracle(args ...int64) int64 {
	return int64(ackermann(int(args[0]), int(args[1])))
}
