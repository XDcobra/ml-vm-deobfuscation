package corpus

// bitReverse8 reverses the low 8 bits of n using arithmetic equivalents of
// bit operations: n%2 for the low bit, n/2 for right shift, and
// result*2+bit for shift-left-and-or. Only the low 8 bits are considered;
// higher bits are discarded.
//
//mini:protect
func bitReverse8(n int) int {
	if n < 0 {
		n = -n
	}
	// Isolate low 8 bits: n % 256.
	n = n % 256
	result := 0
	for i := 0; i < 8; i++ {
		result = result*2 + n%2
		n = n / 2
	}
	return result
}

var bitReverse8Inputs = [][]int64{
	{0}, {1}, {2}, {128}, {255}, {3}, {170}, {85},
	{15}, {240}, {100}, {256},
}

func bitReverse8Oracle(args ...int64) int64 {
	return int64(bitReverse8(int(args[0])))
}
