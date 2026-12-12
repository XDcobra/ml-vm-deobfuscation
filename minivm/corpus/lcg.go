package corpus

// lcgNext performs one step of a linear congruential generator
// (a = 1103515245, c = 12345, m = 2^31). Loop-free, constant-heavy code.
//
//mini:protect
func lcgNext(seed int) int {
	return (seed*1103515245 + 12345) % 2147483648
}

var lcgNextInputs = [][]int64{
	{0}, {1}, {2}, {42}, {12345}, {65535}, {1000003}, {20261115}, {123456789}, {1103515245}, {2147483646}, {2147483647},
}

func lcgNextOracle(args ...int64) int64 {
	return int64(lcgNext(int(args[0])))
}
