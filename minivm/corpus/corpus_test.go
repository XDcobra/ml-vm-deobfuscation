package corpus

import "testing"

// expected holds hand-derived results for the input vectors (a prefix of the
// vectors where the list is shorter), so the oracles themselves are pinned
// independently of the VM.
var expected = map[string][]int64{
	// F1 — recursion
	"factorial_rec": {1, 1, 2, 6, 24, 720, 40320, 362880, 39916800, 6227020800, 20922789888000, 2432902008176640000},
	"ackermann":     {1, 2, 6, 2, 3, 4, 7, 3, 5, 7, 9, 5},
	"fib_rec":       {0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89},
	// F2 — convergence loops
	"fib_iter":     {0, 1, 1, 2, 5, 21, 233, 10946, 5702887, 12586269025, 190392490709135, 2880067194370816120},
	"collatz_len":  {0, 0, 1, 7, 8, 16, 19, 9, 4, 20, 23, 6},
	"isqrt_newton": {0, 1, 1, 1, 2, 3, 3, 4, 10, 12, 31, 1000},
	// F3 — modular arithmetic
	"gcd":             {0, 7, 7, 1, 12, 25, 1, 21, 6, 1, 1, 6},
	"pow_by_squaring": {1, 1, 0, 1, 1024, 1594323, 823543, 1000000000000000000, -2147483648, 4611686018427387904, -6289078614652622815, 28153056843},
	"mulmod_peasant":  {0, 1, 2, 3, 13, 18, 99, 416, 2, 0, 0, 21},
	// F4 — decimal digits
	"sum_digits":     {0, 5, 1, 6, 18, 6, 1, 35, 28, 45, 108, 85},
	"reverse_digits": {0, 1, 1, 21, 321, 1, 9999, 24, 54321, 2001, 123456789, 1000000001},
	"digital_root":   {0, 5, 9, 1, 9, 3, 9, 6, 9, 6, 9, 9},
	// F5 — binary digits
	"popcount":     {0, 1, 1, 2, 3, 1, 8, 1, 10, 8, 16, 32},
	"bit_length":   {0, 1, 2, 2, 3, 3, 4, 4, 5, 8, 11, 20},
	"bit_reverse8": {0, 128, 64, 1, 255, 192, 85, 170, 240, 15, 38, 0},
	// F6 — divisor search
	"is_prime":             {0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0},
	"count_divisors":       {0, 1, 2, 2, 3, 4, 6, 5, 6, 9, 2, 24},
	"largest_prime_factor": {0, 0, 2, 3, 2, 3, 3, 17, 5, 97, 13, 11},
	// F7 — mixing / checksum
	// lcg_prng: only the first four vectors are pinned by hand.
	"lcg_prng":   {12345, 1103527590, 59559187, 1250496027},
	"fletcher16": {0, 257, 0, 257, 54507, 41577, 0, 61224, 10794, 0, 31557, 53408},
	"crc8_arith": {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 2, 10},
	// F8 — state machines
	"traffic_fsm":    {0, 0, 1, 2, 1, 3, 3, 2, 2, 2, 2, 0},
	"tri_classify":   {3, 1, 2, 0, 0, 3, 2, 2, 3, 0, 1, 0},
	"seq_detect_fsm": {0, 0, 0, 1, 1, 2, 0, 0, 3, 0, 1, 1},
}

func TestCorpusShape(t *testing.T) {
	seen := map[string]bool{}
	for _, e := range All {
		if seen[e.Name] {
			t.Errorf("%s: listed twice", e.Name)
		}
		seen[e.Name] = true
		if len(e.Inputs) != InputsPerFunction {
			t.Errorf("%s: %d input vectors, want %d", e.Name, len(e.Inputs), InputsPerFunction)
		}
		dup := map[string]bool{}
		for i, in := range e.Inputs {
			if len(in) != e.Params {
				t.Errorf("%s input %d: %d args, want %d", e.Name, i, len(in), e.Params)
			}
			key := ""
			for _, v := range in {
				key += string(rune(0)) + itoa(v)
			}
			if dup[key] {
				t.Errorf("%s input %d: duplicate vector %v", e.Name, i, in)
			}
			dup[key] = true
		}
		if _, err := e.Source(); err != nil {
			t.Errorf("%s: source %s not embedded: %v", e.Name, e.File, err)
		}
	}
}

func TestOracles(t *testing.T) {
	for _, e := range All {
		want, ok := expected[e.Name]
		if !ok {
			t.Errorf("%s: no expected outputs", e.Name)
			continue
		}
		for i, in := range e.Inputs {
			if i >= len(want) {
				break
			}
			if got := e.Oracle(in...); got != want[i] {
				t.Errorf("%s%v = %d, want %d", e.Name, in, got, want[i])
			}
		}
	}
}

func itoa(v int64) string {
	b := []byte{}
	if v < 0 {
		b = append(b, '-')
		v = -v
	}
	if v == 0 {
		return "0"
	}
	var d []byte
	for v > 0 {
		d = append([]byte{byte('0' + v%10)}, d...)
		v /= 10
	}
	return string(append(b, d...))
}
