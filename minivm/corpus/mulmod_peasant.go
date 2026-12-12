package corpus

// mulmodPeasant computes (a * b) % m using the Russian-peasant (binary)
// multiplication algorithm, with all intermediate results kept below 2*m.
// Uses arithmetic equivalents for bit ops: n%2 for low bit, n/2 for right
// shift. Requires m > 0.
//
//mini:protect
func mulmodPeasant(a, b, m int) int {
	a = a % m
	if a < 0 {
		a = a + m
	}
	b = b % m
	if b < 0 {
		b = b + m
	}
	result := 0
	for b > 0 {
		if b%2 == 1 {
			result = (result + a) % m
		}
		a = (a * 2) % m
		b = b / 2
	}
	return result
}

var mulmodPeasantInputs = [][]int64{
	{0, 0, 7}, {1, 1, 7}, {3, 4, 5}, {6, 7, 13},
	{10, 20, 17}, {100, 200, 97}, {1000, 2000, 101}, {12345, 67890, 1009},
	{999, 998, 997}, {50, 0, 11}, {0, 50, 11}, {7, 3, 1000003},
}

func mulmodPeasantOracle(args ...int64) int64 {
	return int64(mulmodPeasant(int(args[0]), int(args[1]), int(args[2])))
}
