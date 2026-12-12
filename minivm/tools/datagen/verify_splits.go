package main

import (
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
)

// splitStats are the per-split numbers reported by verifySplits.
type splitStats struct {
	Functions  int
	Traces     int
	TraceBytes int64
}

// verifySplits checks an existing dataset directory for split leakage:
//
//   - no function is listed twice, within or across splits/*.txt;
//   - every function directory under data/ belongs to exactly one split;
//   - every listed function has a data directory.
//
// It writes per-split statistics to w and returns an error describing every
// violation found.
func verifySplits(root string, w io.Writer) (map[string]splitStats, error) {
	splits, err := readSplitFiles(root)
	if err != nil {
		return nil, fmt.Errorf("verify: %w", err)
	}
	var problems []string
	owners := map[string][]string{} // function -> splits listing it (one entry per listing)
	for _, s := range splitNames {
		for _, fn := range splits[s] {
			owners[fn] = append(owners[fn], s)
		}
	}
	for fn, in := range owners {
		if len(in) > 1 {
			problems = append(problems, fmt.Sprintf("function %q is listed %d times (%v)", fn, len(in), in))
		}
	}

	entries, err := os.ReadDir(filepath.Join(root, "data"))
	if err != nil {
		return nil, fmt.Errorf("verify: %w", err)
	}
	stats := map[string]splitStats{}
	onDisk := map[string]bool{}
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		fn := e.Name()
		onDisk[fn] = true
		in := owners[fn]
		if len(in) == 0 {
			problems = append(problems, fmt.Sprintf("data/%s belongs to no split", fn))
			continue
		}
		if len(in) > 1 {
			continue // already reported above
		}
		st := stats[in[0]]
		st.Functions++
		err := filepath.WalkDir(filepath.Join(root, "data", fn), func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if !d.IsDir() && (d.Name() == "trace.jsonl" || d.Name() == "trace.jsonl.gz") {
				info, err := d.Info()
				if err != nil {
					return err
				}
				st.Traces++
				st.TraceBytes += info.Size()
			}
			return nil
		})
		if err != nil {
			return nil, fmt.Errorf("verify: %w", err)
		}
		stats[in[0]] = st
	}
	for fn := range owners {
		if !onDisk[fn] {
			problems = append(problems, fmt.Sprintf("function %q is listed in a split but has no data directory", fn))
		}
	}

	total := 0
	for _, s := range splitNames {
		st := stats[s]
		total += st.Traces
		fmt.Fprintf(w, "%-5s  functions=%-3d traces=%-6d trace_bytes=%d\n", s, st.Functions, st.Traces, st.TraceBytes)
	}
	fmt.Fprintf(w, "total  functions=%-3d traces=%d\n", len(onDisk), total)

	if len(problems) > 0 {
		sort.Strings(problems)
		for _, p := range problems {
			fmt.Fprintln(w, "VIOLATION:", p)
		}
		return stats, fmt.Errorf("verify: %d split violation(s), first: %s", len(problems), problems[0])
	}
	fmt.Fprintln(w, "splits OK: every function is in exactly one split")
	return stats, nil
}
