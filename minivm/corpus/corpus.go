// Package corpus holds the target programs of the research dataset.
//
// Every program is one function marked //mini:protect that uses only int and
// bool, a fixed list of input vectors, and an oracle (the same function run
// natively). Language rules (docs/04_trace-and-dataset.md): no bitwise
// operators, no switch/range/defer, && and || must be safe to evaluate
// eagerly, and no division by a value that can be zero for a listed input.
// No code is shared between programs: a held-out program must not contain
// code that also occurs in a training program.
package corpus

import (
	"embed"
	"fmt"
)

// PkgPath is the import path of this package inside the minivm module.
const PkgPath = "minivm/corpus"

// InputsPerFunction is the fixed number of input vectors of every program.
const InputsPerFunction = 12

//go:embed *.go
var sources embed.FS

// CorpusEntry describes one program of the corpus.
type CorpusEntry struct {
	Name     string               // snake_case corpus id (dataset paths, split files)
	FuncName string               // Go identifier of the entry function (camelCase)
	PkgPath  string               // import path of the package that declares it
	File     string               // source file name inside the package directory
	Params   int                  // number of int parameters
	Returns  string               // "int" or "bool"
	Inputs   [][]int64            // fixed input vectors, identical for every config and seed
	Oracle   func(...int64) int64 // native reference; a bool result is reported as 0/1
}

// Source returns the Go source text of the file that declares the entry.
func (e CorpusEntry) Source() ([]byte, error) {
	return sources.ReadFile(e.File)
}

// All lists every program, in the fixed order the dataset generator iterates.
// Order: F1 recursion, F2 convergence, F3 modular arith, F4 decimal digits,
// F5 binary digits, F6 divisor search, F7 mixing, F8 state machines.
var All = []CorpusEntry{
	// F1 — recursion
	{"factorial_rec", "factorialRec", PkgPath, "factorial_rec.go", 1, "int", factorialRecInputs, factorialRecOracle},
	{"ackermann", "ackermann", PkgPath, "ackermann.go", 2, "int", ackermannInputs, ackermannOracle},
	{"fib_rec", "fibRec", PkgPath, "fib_rec.go", 1, "int", fibRecInputs, fibRecOracle},
	// F2 — convergence loops
	{"fib_iter", "fibIter", PkgPath, "fib_iter.go", 1, "int", fibIterInputs, fibIterOracle},
	{"collatz_len", "collatzLength", PkgPath, "collatz.go", 1, "int", collatzLengthInputs, collatzLengthOracle},
	{"isqrt_newton", "isqrtNewton", PkgPath, "isqrt_newton.go", 1, "int", isqrtNewtonInputs, isqrtNewtonOracle},
	// F3 — modular arithmetic
	{"gcd", "gcd", PkgPath, "gcd.go", 2, "int", gcdInputs, gcdOracle},
	{"pow_by_squaring", "powBySquaring", PkgPath, "pow.go", 2, "int", powBySquaringInputs, powBySquaringOracle},
	{"mulmod_peasant", "mulmodPeasant", PkgPath, "mulmod_peasant.go", 3, "int", mulmodPeasantInputs, mulmodPeasantOracle},
	// F4 — decimal digits
	{"sum_digits", "sumDigits", PkgPath, "sum_digits.go", 1, "int", sumDigitsInputs, sumDigitsOracle},
	{"reverse_digits", "reverseDigits", PkgPath, "reverse_digits.go", 1, "int", reverseDigitsInputs, reverseDigitsOracle},
	{"digital_root", "digitalRoot", PkgPath, "digital_root.go", 1, "int", digitalRootInputs, digitalRootOracle},
	// F5 — binary digits
	{"popcount", "popcount", PkgPath, "popcount.go", 1, "int", popcountInputs, popcountOracle},
	{"bit_length", "bitLength", PkgPath, "bit_length.go", 1, "int", bitLengthInputs, bitLengthOracle},
	{"bit_reverse8", "bitReverse8", PkgPath, "bit_reverse8.go", 1, "int", bitReverse8Inputs, bitReverse8Oracle},
	// F6 — divisor search
	{"is_prime", "isPrime", PkgPath, "is_prime.go", 1, "bool", isPrimeInputs, isPrimeOracle},
	{"count_divisors", "countDivisors", PkgPath, "count_divisors.go", 1, "int", countDivisorsInputs, countDivisorsOracle},
	{"largest_prime_factor", "largestPrimeFactor", PkgPath, "largest_prime_factor.go", 1, "int", largestPrimeFactorInputs, largestPrimeFactorOracle},
	// F7 — mixing / checksum
	{"lcg_prng", "lcgNext", PkgPath, "lcg.go", 1, "int", lcgNextInputs, lcgNextOracle},
	{"fletcher16", "fletcher16", PkgPath, "fletcher16.go", 1, "int", fletcher16Inputs, fletcher16Oracle},
	{"crc8_arith", "crc8Arith", PkgPath, "crc8_arith.go", 1, "int", crc8ArithInputs, crc8ArithOracle},
	// F8 — state machines / branch chains
	{"traffic_fsm", "trafficFSM", PkgPath, "traffic_fsm.go", 2, "int", trafficFSMInputs, trafficFSMOracle},
	{"tri_classify", "triClassify", PkgPath, "tri_classify.go", 3, "int", triClassifyInputs, triClassifyOracle},
	{"seq_detect_fsm", "seqDetectFSM", PkgPath, "seq_detect_fsm.go", 1, "int", seqDetectFSMInputs, seqDetectFSMOracle},
}

// Lookup returns the entry with the given name.
func Lookup(name string) (CorpusEntry, error) {
	for _, e := range All {
		if e.Name == name {
			return e, nil
		}
	}
	return CorpusEntry{}, fmt.Errorf("corpus: unknown function %q", name)
}
