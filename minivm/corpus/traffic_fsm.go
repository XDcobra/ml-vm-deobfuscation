package corpus

// trafficFSM simulates a 4-state traffic-light FSM for the given number of
// steps. The state transitions are driven by pseudo-random bits from a linear
// congruential generator seeded with seed. States: 0=green, 1=yellow,
// 2=red, 3=left-turn. Returns the final state.
//
// Transition rule: each step, a pseudo-random value r = (seed*1103515245+12345) % 2147483648
// is computed, then direction = r % 4.
//
//	state 0 (green):     if direction < 2 → stay 0, else → 1
//	state 1 (yellow):    always → 2
//	state 2 (red):       if direction < 1 → 3, else → 0
//	state 3 (left-turn): always → 0
//
//mini:protect
func trafficFSM(steps, seed int) int {
	state := 0
	for i := 0; i < steps; i++ {
		seed = (seed*1103515245 + 12345) % 2147483648
		dir := seed % 4
		if dir < 0 {
			dir = -dir
		}
		if state == 0 {
			if dir < 2 {
				state = 0
			} else {
				state = 1
			}
		} else if state == 1 {
			state = 2
		} else if state == 2 {
			if dir < 1 {
				state = 3
			} else {
				state = 0
			}
		} else {
			state = 0
		}
	}
	return state
}

var trafficFSMInputs = [][]int64{
	{0, 0}, {1, 0}, {1, 42}, {2, 1},
	{3, 7}, {4, 100}, {5, 999}, {6, 12345},
	{7, 0}, {8, 55}, {9, 7890}, {10, 20261115},
}

func trafficFSMOracle(args ...int64) int64 {
	return int64(trafficFSM(int(args[0]), int(args[1])))
}
