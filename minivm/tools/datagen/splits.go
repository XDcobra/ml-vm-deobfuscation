package main

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// splitNames is the fixed order of the splits.
var splitNames = []string{"train", "val", "test"}

// fixedSplits is the split assignment BY FUNCTION. It is a fixed list, never
// a shuffle, and never per sample: every (config, seed, input) sample of a
// function inherits the function's split.
var fixedSplits = map[string][]string{
	"train": {
		"factorial_rec", "ackermann", "fib_iter", "collatz_len",
		"gcd", "pow_by_squaring", "sum_digits", "reverse_digits",
		"popcount", "bit_length", "is_prime", "count_divisors",
		"lcg_prng", "fletcher16", "traffic_fsm", "tri_classify",
	},
	"val":  {"isqrt_newton", "digital_root", "largest_prime_factor", "seq_detect_fsm"},
	"test": {"fib_rec", "mulmod_peasant", "bit_reverse8", "crc8_arith"},
}

// families maps each corpus function to its behavior family (F1..F8).
// The assignment is fixed and matches the order in docs/04_trace-and-dataset.md.
var families = map[string]string{
	"factorial_rec":        "F1",
	"ackermann":            "F1",
	"fib_rec":              "F1",
	"fib_iter":             "F2",
	"collatz_len":          "F2",
	"isqrt_newton":         "F2",
	"gcd":                  "F3",
	"pow_by_squaring":      "F3",
	"mulmod_peasant":       "F3",
	"sum_digits":           "F4",
	"reverse_digits":       "F4",
	"digital_root":         "F4",
	"popcount":             "F5",
	"bit_length":           "F5",
	"bit_reverse8":         "F5",
	"is_prime":             "F6",
	"count_divisors":       "F6",
	"largest_prime_factor": "F6",
	"lcg_prng":             "F7",
	"fletcher16":           "F7",
	"crc8_arith":           "F7",
	"traffic_fsm":          "F8",
	"tri_classify":         "F8",
	"seq_detect_fsm":       "F8",
}

// checkPartition asserts that splits is a partition of functions: every
// function is in exactly one split and no split lists an unknown function.
func checkPartition(splits map[string][]string, functions []string) error {
	owner := map[string]string{}
	for _, s := range splitNames {
		for _, fn := range splits[s] {
			if prev, dup := owner[fn]; dup {
				return fmt.Errorf("split leak: function %q is in both %q and %q", fn, prev, s)
			}
			owner[fn] = s
		}
	}
	for name := range splits {
		if !contains(splitNames, name) {
			return fmt.Errorf("unknown split %q", name)
		}
	}
	known := map[string]bool{}
	for _, fn := range functions {
		known[fn] = true
		if _, ok := owner[fn]; !ok {
			return fmt.Errorf("function %q is in no split", fn)
		}
	}
	var unknown []string
	for fn := range owner {
		if !known[fn] {
			unknown = append(unknown, fn)
		}
	}
	if len(unknown) > 0 {
		sort.Strings(unknown)
		return fmt.Errorf("splits list functions that are not generated: %s", strings.Join(unknown, ", "))
	}
	return nil
}

// restrictSplits keeps only the selected functions, preserving split order.
func restrictSplits(splits map[string][]string, selected []string) map[string][]string {
	out := map[string][]string{}
	for _, s := range splitNames {
		out[s] = []string{}
		for _, fn := range splits[s] {
			if contains(selected, fn) {
				out[s] = append(out[s], fn)
			}
		}
	}
	return out
}

// readSplitFiles reads <root>/splits/{train,val,test}.txt.
func readSplitFiles(root string) (map[string][]string, error) {
	out := map[string][]string{}
	for _, s := range splitNames {
		data, err := os.ReadFile(filepath.Join(root, "splits", s+".txt"))
		if err != nil {
			return nil, err
		}
		out[s] = []string{}
		for _, line := range strings.Split(string(data), "\n") {
			if line = strings.TrimSpace(line); line != "" {
				out[s] = append(out[s], line)
			}
		}
	}
	return out, nil
}

func contains(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}
