package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
)

// exportNative writes, for every selected program x config x seed, the material the native-trace
// pilot (ADR-033) needs: the module blob exactly as the runtime loads it, the entry function, the
// input vectors, and labels.json. The builds are the dataset builds (same master seed and seed
// derivation), so a native run of input i corresponds to data/<prog>/<cfg>/seed=<k>/input=<i>.
//
//	datagen export --configs plain,permute,full --corpus gcd,fib_rec --seeds 1 --output ../native_pilot/builds
func exportNative(opts Options, backend minivmBackend) error {
	n := 0
	for _, entry := range opts.Corpus {
		for _, cfg := range opts.Configs {
			nSeeds := opts.Seeds
			if !cfg.Seeded() {
				nSeeds = 1
			}
			for k := 0; k < nSeeds; k++ {
				seed := buildSeed(opts.SeedBase, entry.Name, k)
				b, err := backend.Compile(entry, cfg, seed)
				if err != nil {
					return fmt.Errorf("%s/%s/seed=%d: compile: %w", entry.Name, cfg.Name, k, err)
				}
				mb := b.(*minivmBuild)
				dir := filepath.Join(opts.Output, entry.Name, cfg.Name, "seed="+strconv.Itoa(k))
				if err := os.MkdirAll(dir, 0o755); err != nil {
					return err
				}
				labels, err := mb.Labels()
				if err != nil {
					return err
				}
				meta, err := json.MarshalIndent(map[string]any{
					"program": entry.Name, "entry": mb.entry, "config": cfg.Name, "seed_index": k,
					"build_seed": seed, "inputs": entry.Inputs,
				}, "", "  ")
				if err != nil {
					return err
				}
				for name, data := range map[string][]byte{
					"module.bin": mb.blob, "labels.json": labels, "build.json": append(meta, '\n'),
				} {
					if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
						return err
					}
				}
				n++
			}
		}
	}
	fmt.Printf("exported %d builds to %s\n", n, opts.Output)
	return nil
}
