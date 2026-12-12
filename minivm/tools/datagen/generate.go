package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"minivm/corpus"
)

const (
	schemaID  = "minivm-dataset/1"
	generator = "datagen v0.1"
)

// Options are the resolved settings of one generation run.
type Options struct {
	SeedBase int64
	Seeds    int // seed indices 0..Seeds-1 per seeded config
	Output   string
	MaxSteps int
	Configs  []Config
	Corpus   []corpus.CorpusEntry
	Clean    bool
}

// Manifest is the content of dataset/manifest.json. It holds no timestamps
// and no host paths, so equal inputs give a byte-identical file.
type Manifest struct {
	Schema        string                    `json:"schema"`
	Generator     string                    `json:"generator"`
	ISAHash       string                    `json:"isa_hash"`
	SeedBase      int64                     `json:"seed_base"`
	SeedDeriv     string                    `json:"seed_derivation"`
	MaxSteps      int                       `json:"max_steps"`
	Corpus        []string                  `json:"corpus"`
	Configs       map[string]map[string]any `json:"configs"`
	Splits        map[string][]string       `json:"splits"`
	Counts        map[string]int            `json:"counts"`
	Equivalence   map[string]any            `json:"equivalence"`
	Skipped       []string                  `json:"skipped,omitempty"`
	ContentSHA256 string                    `json:"content_sha256"`
}

// buildSeed derives the seed of one build. The config is deliberately not
// part of the derivation: with per-pass RNG streams, seed index k of "junk"
// and of "junk+permute" then contain the same junk.
func buildSeed(seedBase int64, function string, seedIndex int) int64 {
	h := sha256.New()
	fmt.Fprintf(h, "%s|%d|%s|%d", schemaID, seedBase, function, seedIndex)
	return int64(binary.BigEndian.Uint64(h.Sum(nil)[:8]))
}

// generate writes the dataset described by opts and returns its manifest.
func generate(opts Options, backend Backend) (*Manifest, error) {
	names := make([]string, len(opts.Corpus))
	for i, e := range opts.Corpus {
		names[i] = e.Name
	}
	// The split check comes first: nothing is emitted for a corpus that is
	// not cleanly partitioned.
	splits := restrictSplits(fixedSplits, names)
	if err := checkPartition(splits, names); err != nil {
		return nil, err
	}
	if opts.Seeds < 1 {
		return nil, errors.New("need at least one seed index")
	}
	if err := prepareOutput(opts.Output, opts.Clean); err != nil {
		return nil, err
	}

	hashes := map[string]string{} // relative path -> sha256, for content_sha256
	write := func(rel string, data []byte) error {
		path := filepath.Join(opts.Output, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			return err
		}
		sum := sha256.Sum256(data)
		hashes[rel] = hex.EncodeToString(sum[:])
		return os.WriteFile(path, data, 0o644)
	}

	for _, s := range splitNames {
		body := strings.Join(splits[s], "\n")
		if body != "" {
			body += "\n"
		}
		if err := write("splits/"+s+".txt", []byte(body)); err != nil {
			return nil, err
		}
	}
	// Write families.json: restrict to selected corpus.
	selectedFamilies := make(map[string]string)
	for _, name := range names {
		if f, ok := families[name]; ok {
			selectedFamilies[name] = f
		}
	}
	famJSON, err := json.MarshalIndent(selectedFamilies, "", "    ")
	if err != nil {
		return nil, err
	}
	if err := write("splits/families.json", append(famJSON, '\n')); err != nil {
		return nil, err
	}

	builds, traces, steps := 0, 0, 0
	var skipped []string
	for _, entry := range opts.Corpus {
		for _, cfg := range opts.Configs {
			nSeeds := opts.Seeds
			if !cfg.Seeded() {
				nSeeds = 1
			}
			for k := 0; k < nSeeds; k++ {
				seed := buildSeed(opts.SeedBase, entry.Name, k)
				build, err := backend.Compile(entry, cfg, seed)
				if err != nil {
					if strings.Contains(err.Error(), "REL16 delta") {
						buildID := fmt.Sprintf("%s/%s/seed=%d", entry.Name, cfg.Name, k)
						fmt.Fprintf(os.Stderr, "SKIP %s: compile: %v\n", buildID, err)
						skipped = append(skipped, buildID+"/*")
						continue
					}
					return nil, fmt.Errorf("%s/%s/seed=%d: compile: %w", entry.Name, cfg.Name, k, err)
				}
				labels, err := build.Labels()
				if err != nil {
					return nil, fmt.Errorf("%s/%s/seed=%d: labels: %w", entry.Name, cfg.Name, k, err)
				}
				builds++
				for i, input := range entry.Inputs {
					id := fmt.Sprintf("%s/%s/seed=%d/input=%d", entry.Name, cfg.Name, k, i)
					var trace bytes.Buffer
					got, n, err := build.Run(input, &trace, opts.MaxSteps)
					if err != nil {
						fmt.Fprintf(os.Stderr, "SKIP %s: %v\n", id, err)
						skipped = append(skipped, id)
						continue
					}
					if n > opts.MaxSteps {
						fmt.Fprintf(os.Stderr, "SKIP %s: %d steps exceed --max-steps=%d\n", id, n, opts.MaxSteps)
						skipped = append(skipped, id)
						continue
					}
					// Semantics-preservation guard: VM result == native Go.
					if want := entry.Oracle(input...); got != want {
						return nil, fmt.Errorf("%s: SEMANTICS MISMATCH %s%v: vm=%d native=%d", id, entry.Name, input, got, want)
					}
					if err := write("data/"+id+"/trace.jsonl", trace.Bytes()); err != nil {
						return nil, err
					}
					if err := write("data/"+id+"/labels.json", labels); err != nil {
						return nil, err
					}
					traces++
					steps += n
				}
			}
		}
	}

	m := &Manifest{
		Schema:    schemaID,
		Generator: generator,
		ISAHash:   backend.ISAHash(),
		SeedBase:  opts.SeedBase,
		SeedDeriv: "sha256('minivm-dataset/1|<seed_base>|<function>|<seed_index>')[:8] as int64 BE",
		MaxSteps:  opts.MaxSteps,
		Corpus:    names,
		Configs:   map[string]map[string]any{},
		Splits:    splits,
		Counts: map[string]int{
			"functions":     len(opts.Corpus),
			"configs":       len(opts.Configs),
			"seeds":         opts.Seeds,
			"inputs_per_fn": corpus.InputsPerFunction,
			"builds":        builds,
			"traces":        traces,
			"steps":         steps,
		},
		Equivalence:   map[string]any{"native_eq_vm": true, "runs_checked": traces},
		Skipped:       skipped,
		ContentSHA256: contentHash(hashes),
	}
	for _, cfg := range opts.Configs {
		c := map[string]any{}
		if len(cfg.Passes) > 0 {
			c["passes"] = cfg.Passes
		}
		for k, v := range cfg.Params {
			c[k] = v
		}
		m.Configs[cfg.Name] = c
	}
	data, err := json.MarshalIndent(m, "", "    ") // map keys are sorted by encoding/json
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(filepath.Join(opts.Output, "manifest.json"), append(data, '\n'), 0o644); err != nil {
		return nil, err
	}
	return m, nil
}

// contentHash is SHA-256 over the sorted (relative path, file sha256) list.
func contentHash(hashes map[string]string) string {
	paths := make([]string, 0, len(hashes))
	for p := range hashes {
		paths = append(paths, p)
	}
	sort.Strings(paths)
	h := sha256.New()
	for _, p := range paths {
		fmt.Fprintf(h, "%s  %s\n", hashes[p], p)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// prepareOutput makes sure generation starts from an empty dataset, so stale
// files of an earlier run can never mix into this one. Existing data is only
// removed when clean is set.
func prepareOutput(root string, clean bool) error {
	stale := []string{"data", "splits", "manifest.json"}
	for _, name := range stale {
		path := filepath.Join(root, name)
		if _, err := os.Lstat(path); err == nil {
			if !clean {
				return fmt.Errorf("%s already exists; pass --clean to replace the dataset in %s", path, root)
			}
			if err := os.RemoveAll(path); err != nil {
				return err
			}
		} else if !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	return os.MkdirAll(root, 0o755)
}
