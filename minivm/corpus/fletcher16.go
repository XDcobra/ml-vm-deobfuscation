package corpus

// fletcher16 computes the Fletcher-16 checksum over the decimal-encoded bytes
// of n. The number is treated as a sequence of byte-sized chunks obtained by
// repeated %256 and /256 (arithmetic equivalent of extracting 8-bit groups).
// For n <= 0 the sign is dropped first; fletcher16(0) returns the checksum
// of the single byte 0.
//
//mini:protect
func fletcher16(n int) int {
	if n < 0 {
		n = -n
	}
	sum1 := 0
	sum2 := 0
	if n == 0 {
		// Single zero byte.
		sum1 = 0
		sum2 = 0
		return sum2*256 + sum1
	}
	for n > 0 {
		b := n % 256
		sum1 = (sum1 + b) % 255
		sum2 = (sum2 + sum1) % 255
		n = n / 256
	}
	return sum2*256 + sum1
}

var fletcher16Inputs = [][]int64{
	{0}, {1}, {255}, {256}, {1000}, {12345}, {65535}, {100000},
	{-42}, {16777215}, {123456789}, {1000000000},
}

func fletcher16Oracle(args ...int64) int64 {
	return int64(fletcher16(int(args[0])))
}
