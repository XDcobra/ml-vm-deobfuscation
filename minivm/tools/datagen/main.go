// Command datagen generates the ML dataset: for every corpus function x
// config x seed it compiles once, runs every input vector under the JSONL
// tracer, checks the result against native Go, and writes trace.jsonl and
// labels.json. Splits are by function and are asserted before anything is
// written.
//
//	datagen --seed 42 --output ../dataset
//	datagen verify --output ../dataset
//	datagen export --configs plain,full --corpus gcd --seeds 1 --output ../native_pilot/builds
package main

import (
	"flag"
	"fmt"
	"os"
	"strings"

	"minivm/corpus"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "datagen:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	verify := len(args) > 0 && args[0] == "verify"
	export := len(args) > 0 && args[0] == "export"
	if verify || export {
		args = args[1:]
	}
	fs := flag.NewFlagSet("datagen", flag.ContinueOnError)
	seed := fs.Int64("seed", 20261115, "base seed; every build seed derives from it")
	seeds := fs.Int("seeds", 5, "seed indices per obfuscated config")
	configs := fs.String("configs", "", "comma-separated configs (default: all)")
	functions := fs.String("corpus", "", "comma-separated corpus functions (default: all)")
	output := fs.String("output", "dataset", "dataset directory")
	maxSteps := fs.Int("max-steps", 1000000, "step limit per run; exceeding it is an error")
	clean := fs.Bool("clean", false, "replace an existing dataset in --output")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if verify {
		_, err := verifySplits(*output, os.Stdout)
		return err
	}

	opts := Options{SeedBase: *seed, Seeds: *seeds, Output: *output, MaxSteps: *maxSteps, Clean: *clean}
	var err error
	if opts.Configs, err = selectConfigs(*configs); err != nil {
		return err
	}
	if opts.Corpus, err = selectCorpus(*functions); err != nil {
		return err
	}
	backend, err := newBackend()
	if err != nil {
		return err
	}
	if export {
		mb, ok := backend.(minivmBackend)
		if !ok {
			return fmt.Errorf("export needs the minivm backend")
		}
		return exportNative(opts, mb)
	}
	m, err := generate(opts, backend)
	if err != nil {
		return err
	}
	fmt.Printf("wrote %d builds, %d traces, %d steps to %s\ncontent_sha256 %s\n",
		m.Counts["builds"], m.Counts["traces"], m.Counts["steps"], *output, m.ContentSHA256)
	if len(m.Skipped) > 0 {
		fmt.Printf("skipped %d traces (step limit exceeded)\n", len(m.Skipped))
	}
	_, err = verifySplits(*output, os.Stdout)
	return err
}

// selectConfigs resolves --configs, keeping the canonical grid order.
func selectConfigs(list string) ([]Config, error) {
	if list == "" {
		return allConfigs, nil
	}
	want := splitList(list)
	known := append(append([]Config{}, allConfigs...), experimentConfigs...)
	var out []Config
	for _, c := range known {
		if contains(want, c.Name) {
			out = append(out, c)
		}
	}
	for _, name := range want {
		found := false
		for _, c := range known {
			found = found || c.Name == name
		}
		if !found {
			return nil, fmt.Errorf("unknown config %q", name)
		}
	}
	return out, nil
}

// selectCorpus resolves --corpus, keeping the canonical corpus order.
func selectCorpus(list string) ([]corpus.CorpusEntry, error) {
	if list == "" {
		return corpus.All, nil
	}
	want := splitList(list)
	for _, name := range want {
		if _, err := corpus.Lookup(name); err != nil {
			return nil, err
		}
	}
	var out []corpus.CorpusEntry
	for _, e := range corpus.All {
		if contains(want, e.Name) {
			out = append(out, e)
		}
	}
	return out, nil
}

func splitList(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ",") {
		if p = strings.TrimSpace(p); p != "" && !contains(out, p) {
			out = append(out, p)
		}
	}
	return out
}
