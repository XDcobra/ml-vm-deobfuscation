package corpus

// seqDetectFSM is a Mealy machine that counts non-overlapping occurrences of
// the bit pattern 1011 in the binary representation of n (from LSB to MSB).
// Uses n%2 for the current bit and n/2 to advance. Returns the count.
//
// States:
//
//	0 = initial (no partial match)
//	1 = matched "1"
//	2 = matched "10"
//	3 = matched "101"
//
//mini:protect
func seqDetectFSM(n int) int {
	if n < 0 {
		n = -n
	}
	state := 0
	count := 0
	for n > 0 {
		bit := n % 2
		n = n / 2
		if state == 0 {
			if bit == 1 {
				state = 1
			}
		} else if state == 1 {
			if bit == 0 {
				state = 2
			}
			// bit == 1: stay in state 1 (new potential start)
		} else if state == 2 {
			if bit == 1 {
				state = 3
			} else {
				state = 0
			}
		} else {
			// state == 3: matched "101", need final "1"
			if bit == 1 {
				count++
				state = 1 // non-overlapping: start fresh after match, but "1" is a new start
			} else {
				state = 2 // "1010" — the "10" suffix could be start of new match
			}
		}
	}
	return count
}

var seqDetectFSMInputs = [][]int64{
	{0}, {1}, {11}, {13}, {27}, {109}, {255}, {1023},
	{48059}, {12345}, {99999}, {1000000},
}

func seqDetectFSMOracle(args ...int64) int64 {
	return int64(seqDetectFSM(int(args[0])))
}
