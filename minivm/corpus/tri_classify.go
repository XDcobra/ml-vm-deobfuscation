package corpus

// triClassify classifies a triangle with sides a, b, c:
//
//	0 = not a triangle (triangle inequality fails or any side <= 0)
//	1 = scalene (all sides different)
//	2 = isosceles (exactly two sides equal)
//	3 = equilateral (all three sides equal)
//
//mini:protect
func triClassify(a, b, c int) int {
	if a <= 0 {
		return 0
	}
	if b <= 0 {
		return 0
	}
	if c <= 0 {
		return 0
	}
	if a+b <= c {
		return 0
	}
	if a+c <= b {
		return 0
	}
	if b+c <= a {
		return 0
	}
	if a == b {
		if b == c {
			return 3
		}
		return 2
	}
	if a == c {
		return 2
	}
	if b == c {
		return 2
	}
	return 1
}

var triClassifyInputs = [][]int64{
	{1, 1, 1}, {3, 4, 5}, {5, 5, 3}, {0, 1, 1},
	{1, 2, 3}, {7, 7, 7}, {10, 6, 10}, {3, 3, 5},
	{100, 100, 100}, {1, 1, 2}, {5, 12, 13}, {-1, 2, 3},
}

func triClassifyOracle(args ...int64) int64 {
	return int64(triClassify(int(args[0]), int(args[1]), int(args[2])))
}
