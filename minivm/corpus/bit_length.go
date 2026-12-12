package corpus

// bitLength counts the number of halvings needed to reach zero, i.e., the
// position of the highest set bit plus one. Uses n/2 as the arithmetic
// equivalent of a right shift. bitLength(0) = 0.
//
//mini:protect
func bitLength(n int) int {
	if n < 0 {
		n = -n
	}
	count := 0
	for n > 0 {
		count++
		n /= 2
	}
	return count
}

var bitLengthInputs = [][]int64{
	{0}, {1}, {2}, {3}, {4}, {7}, {8}, {15}, {16}, {255}, {1024}, {1000000},
}

func bitLengthOracle(args ...int64) int64 {
	return int64(bitLength(int(args[0])))
}
