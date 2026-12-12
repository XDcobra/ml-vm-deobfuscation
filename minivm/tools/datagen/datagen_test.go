package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"minivm/compiler/obfuscate"
	"minivm/corpus"
)

// fakeBackend stands in for the VM: it "runs" a function with its oracle and
// writes a seed-dependent pseudo trace. bias corrupts results to exercise the
// semantics guard.
type fakeBackend struct{ bias int64 }

func (fakeBackend) ISAHash() string { return "fake" }

func (b fakeBackend) Compile(e corpus.CorpusEntry, cfg Config, seed int64) (Build, error) {
	return fakeBuild{e, cfg, seed, b.bias}, nil
}

type fakeBuild struct {
	e    corpus.CorpusEntry
	cfg  Config
	seed int64
	bias int64
}

func (b fakeBuild) Labels() ([]byte, error) {
	return []byte(fmt.Sprintf("{\"fn\":%q,\"config\":%q,\"seed\":%d}\n", b.e.Name, b.cfg.Name, b.seed)), nil
}

func (b fakeBuild) Run(args []int64, w io.Writer, maxSteps int) (int64, int, error) {
	r := b.e.Oracle(args...)
	fmt.Fprintf(w, "{\"type\":\"call\",\"fn\":%q,\"depth\":0}\n", b.e.Name)
	fmt.Fprintf(w, "{\"type\":\"return\",\"fn\":%q,\"result\":%d,\"depth\":0}\n", b.e.Name, r)
	return r + b.bias, 1, nil
}

func testOptions(t *testing.T, dir string) Options {
	t.Helper()
	entries, err := selectCorpus("gcd,is_prime,sum_digits,fib_rec")
	if err != nil {
		t.Fatal(err)
	}
	return Options{SeedBase: 42, Seeds: 2, Output: dir, MaxSteps: 1000000, Configs: allConfigs, Corpus: entries}
}

func TestFixedSplitsPartitionTheCorpus(t *testing.T) {
	var names []string
	for _, e := range corpus.All {
		names = append(names, e.Name)
	}
	if err := checkPartition(fixedSplits, names); err != nil {
		t.Fatal(err)
	}
	if n := len(fixedSplits["train"]); n != 16 {
		t.Errorf("train has %d functions, want 16", n)
	}
}

func TestCheckPartitionRejectsLeaks(t *testing.T) {
	fns := []string{"a", "b"}
	bad := []map[string][]string{
		{"train": {"a", "b"}, "test": {"b"}}, // in two splits
		{"train": {"a"}},                     // b in no split
		{"train": {"a", "b"}, "val": {"c"}},  // unknown function
		{"train": {"a", "a", "b"}},           // listed twice
	}
	for i, s := range bad {
		if checkPartition(s, fns) == nil {
			t.Errorf("case %d: expected an error", i)
		}
	}
}

func TestGenerateLayoutAndDeterminism(t *testing.T) {
	dirA, dirB := t.TempDir(), t.TempDir()
	a, err := generate(testOptions(t, dirA), fakeBackend{})
	if err != nil {
		t.Fatal(err)
	}
	b, err := generate(testOptions(t, dirB), fakeBackend{})
	if err != nil {
		t.Fatal(err)
	}
	if a.ContentSHA256 != b.ContentSHA256 {
		t.Errorf("content hash differs between runs")
	}
	ma, _ := os.ReadFile(filepath.Join(dirA, "manifest.json"))
	mb, _ := os.ReadFile(filepath.Join(dirB, "manifest.json"))
	if string(ma) != string(mb) || len(ma) == 0 {
		t.Errorf("manifest is not byte-identical between runs")
	}
	// 4 functions x (plain once + 31 seeded configs x 2 seeds) x 12 inputs.
	if want := 4 * 63 * 12; a.Counts["traces"] != want {
		t.Errorf("traces = %d, want %d", a.Counts["traces"], want)
	}
	for _, rel := range []string{
		"data/gcd/plain/seed=0/input=0/trace.jsonl",
		"data/gcd/junk+permute/seed=1/input=11/labels.json",
		"splits/train.txt", "splits/val.txt", "splits/test.txt",
	} {
		if _, err := os.Stat(filepath.Join(dirA, filepath.FromSlash(rel))); err != nil {
			t.Errorf("missing %s", rel)
		}
	}
	if _, err := os.Stat(filepath.Join(dirA, "data/gcd/plain/seed=1")); err == nil {
		t.Errorf("plain must be built once")
	}
	if buildSeed(42, "gcd", 0) == buildSeed(42, "gcd", 1) || buildSeed(42, "gcd", 0) == buildSeed(43, "gcd", 0) {
		t.Errorf("build seeds collide")
	}

	stats, err := verifySplits(dirA, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	if stats["train"].Functions != 3 || stats["val"].Functions != 0 || stats["test"].Functions != 1 {
		t.Errorf("unexpected split stats: %+v", stats)
	}

	// Refuses to mix into an existing dataset unless --clean is given.
	if _, err := generate(testOptions(t, dirA), fakeBackend{}); err == nil {
		t.Errorf("expected an error for a non-empty output directory")
	}
	opts := testOptions(t, dirA)
	opts.Clean = true
	if _, err := generate(opts, fakeBackend{}); err != nil {
		t.Errorf("--clean: %v", err)
	}
}

func TestGenerateFailsOnSemanticsMismatch(t *testing.T) {
	_, err := generate(testOptions(t, t.TempDir()), fakeBackend{bias: 1})
	if err == nil || !strings.Contains(err.Error(), "SEMANTICS MISMATCH") {
		t.Fatalf("expected a semantics mismatch, got %v", err)
	}
}

func TestVerifyDetectsLeaks(t *testing.T) {
	dir := t.TempDir()
	if _, err := generate(testOptions(t, dir), fakeBackend{}); err != nil {
		t.Fatal(err)
	}
	// A function listed in two splits.
	test := filepath.Join(dir, "splits", "test.txt")
	if err := os.WriteFile(test, []byte("fib_rec\ngcd\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := verifySplits(dir, io.Discard); err == nil {
		t.Errorf("leak across splits not detected")
	}
	// A data directory that is in no split.
	if err := os.WriteFile(test, []byte("fib_rec\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "data", "stray"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := verifySplits(dir, io.Discard); err == nil {
		t.Errorf("unassigned data directory not detected")
	}
}

// TestRealBackendDeterminism runs the real minivm backend twice: fakeBackend
// cannot catch nondeterminism inside the passes (a map-ordered constant pool in
// the opaque pass once made bytecode differ between runs).
func TestRealBackendDeterminism(t *testing.T) {
	if testing.Short() {
		t.Skip("generates real traces")
	}
	backend, err := newBackend()
	if err != nil {
		t.Fatal(err)
	}
	entries, err := selectCorpus("gcd,ackermann,reverse_digits")
	if err != nil {
		t.Fatal(err)
	}
	var hashes []string
	for i := 0; i < 2; i++ {
		opts := Options{SeedBase: 7, Seeds: 2, Output: t.TempDir(), MaxSteps: 1000000,
			Configs: allConfigs, Corpus: entries}
		m, err := generate(opts, backend)
		if err != nil {
			t.Fatal(err)
		}
		hashes = append(hashes, m.ContentSHA256)
	}
	if hashes[0] != hashes[1] {
		t.Errorf("real backend is nondeterministic: %s vs %s", hashes[0], hashes[1])
	}
}

// TestTemplateMasks checks the E1 template masks (ADR-035): every experiment config preserves
// semantics (generate compares against native Go), and the labels contain only enabled templates.
func TestTemplateMasks(t *testing.T) {
	if testing.Short() {
		t.Skip("generates real traces")
	}
	backend, err := newBackend()
	if err != nil {
		t.Fatal(err)
	}
	entries, err := selectCorpus("gcd,ackermann,reverse_digits,crc8_arith,is_prime")
	if err != nil {
		t.Fatal(err)
	}
	names := map[string][]string{
		"opaque_families": {"sq_minus_x_even", "sq_mod4_ne2", "sq_plus_x_plus1_odd", "self_compare"},
		"encode_schemes":  {"\"scheme\": \"split_add\"", "\"scheme\": \"affine\""},
		"junk_kinds":      {"\"net_zero\"", "\"dead_store\""},
	}
	for _, cfg := range experimentConfigs {
		out := t.TempDir()
		opts := Options{SeedBase: 20261115, Seeds: 2, Output: out, MaxSteps: 1000000,
			Configs: []Config{cfg}, Corpus: entries}
		if _, err := generate(opts, backend); err != nil {
			t.Fatalf("%s: %v", cfg.Name, err)
		}
		var all []byte
		files, _ := filepath.Glob(filepath.Join(out, "data", "*", cfg.Name, "seed=*", "input=0", "labels.json"))
		for _, f := range files {
			b, _ := os.ReadFile(f)
			all = append(all, b...)
		}
		for param, list := range names {
			mask, ok := cfg.Params[param]
			if !ok {
				continue
			}
			for k, name := range list {
				present := bytes.Contains(all, []byte(name))
				if !maskAllowsTest(uint(mask), k) && present {
					t.Errorf("%s: disabled template %s present in labels", cfg.Name, name)
				}
			}
		}
	}
}

func maskAllowsTest(mask uint, k int) bool { return mask == 0 || mask&(1<<uint(k)) != 0 }

// TestSubstEncodeProvenance pins ADR-042: a decode span that replaces a
// constant inserted by the substitution pass inherits the original
// instruction of that substitution, and no substitution lists a vanished uid.
func TestSubstEncodeProvenance(t *testing.T) {
	if testing.Short() {
		t.Skip("generates real traces")
	}
	backend, err := newBackend()
	if err != nil {
		t.Fatal(err)
	}
	cfgs, err := selectConfigs("full_extended")
	if err != nil {
		t.Fatal(err)
	}
	entries, err := selectCorpus("fib_rec,gcd,crc8_arith,mulmod_peasant,bit_reverse8")
	if err != nil {
		t.Fatal(err)
	}
	out := t.TempDir()
	opts := Options{SeedBase: 20261115, Seeds: 5, Output: out, MaxSteps: 1000000, Configs: cfgs, Corpus: entries}
	if _, err := generate(opts, backend); err != nil {
		t.Fatal(err)
	}
	files, _ := filepath.Glob(filepath.Join(out, "data", "*", "full_extended", "seed=*", "input=0", "labels.json"))
	if len(files) == 0 {
		t.Fatal("no labels written")
	}
	checked := 0
	for _, f := range files {
		raw, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		var ml obfuscate.Labels
		if err := json.Unmarshal(raw, &ml); err != nil {
			t.Fatal(err)
		}
		for _, fl := range ml.Functions {
			present := map[int]bool{}
			for _, il := range fl.Instructions {
				present[il.UID] = true
				if il.Origin == "encode" && il.SubstID != nil {
					checked++
					if il.OriginUID == nil {
						t.Errorf("%s: decode uid %d of substitution %d has no origin_uid", f, il.UID, *il.SubstID)
					}
				}
			}
			for _, sg := range fl.Substitutions {
				for _, uid := range sg.SpanUIDs {
					if !present[uid] {
						t.Errorf("%s: substitution %d lists vanished uid %d", f, sg.ID, uid)
					}
				}
			}
		}
	}
	if checked == 0 {
		t.Fatal("no encoded constant inside a substitution in the sample; widen it")
	}
}
