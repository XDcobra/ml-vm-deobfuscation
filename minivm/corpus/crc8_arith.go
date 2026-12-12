package corpus

// crcXor8 computes the bitwise XOR of two 8-bit values using arithmetic.
// It iterates over each bit position, comparing the bits via %2 and
// conditionally adding 1 at that position if the bits differ. This private
// helper belongs exclusively to crc8Arith.
func crcXor8(a, b int) int {
	result := 0
	pos := 1
	for i := 0; i < 8; i++ {
		bitA := a % 2
		bitB := b % 2
		if bitA != bitB {
			result = result + pos
		}
		a = a / 2
		b = b / 2
		pos = pos * 2
	}
	return result
}

// crc8Arith computes a simple CRC-8 style checksum over the decimal digits
// of n. Each digit is folded into the CRC via arithmetic XOR (crcXor8-style
// inline loop), then the CRC is rotated left by one bit position within 8
// bits. This gives a mixing/checksum behavior without the cost of a full
// polynomial-division CRC. For n < 0 the sign is dropped. crc8Arith(0) = 0.
//
//mini:protect
func crc8Arith(n int) int {
	if n < 0 {
		n = -n
	}
	crc := 0
	for n > 0 {
		digit := n % 10
		// Inline arithmetic XOR: crc = crc ^ digit
		xA := crc
		xB := digit
		xR := 0
		xP := 1
		for xi := 0; xi < 8; xi++ {
			aB := xA % 2
			bB := xB % 2
			if aB != bB {
				xR = xR + xP
			}
			xA = xA / 2
			xB = xB / 2
			xP = xP * 2
		}
		crc = xR
		// Rotate left by 1 within 8 bits.
		highBit := (crc / 128) % 2
		crc = ((crc * 2) % 256) + highBit
		n = n / 10
	}
	return crc
}

var crc8ArithInputs = [][]int64{
	{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7},
	{8}, {9}, {10}, {-5},
}

func crc8ArithOracle(args ...int64) int64 {
	return int64(crc8Arith(int(args[0])))
}
