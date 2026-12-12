package main

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"

	"minivm/compiler/assembler"
	"minivm/compiler/obfuscate"
	"minivm/compiler/pipeline"
	"minivm/corpus"
	"minivm/ir"
	"minivm/isa"
	"minivm/runtime"
)

// This file links the real compiler pipeline and runtime into datagen.

func init() {
	newBackend = func() (Backend, error) { return minivmBackend{}, nil }
}

// Module blob layout facts used to patch in the opcode permutation
// (see runtime.RegisterModule): magic(4) version(1) flags(1) isa_hash(4),
// then the 256-byte decode table; the code section is the blob's tail.
const blobDecodeOffset = 10

// passUIDBase is the first uid the obfuscation passes allocate; smaller uids
// were assigned by the lowering and belong to the original program.
const passUIDBase = 1_000_000

// minivmBackend compiles corpus functions in-process.
type minivmBackend struct{}

func (minivmBackend) ISAHash() string { return isa.Hash() }

// buildPasses maps the pass names of a config to configured pass instances.
func buildPasses(cfg Config) ([]obfuscate.Pass, error) {
	var passes []obfuscate.Pass
	for _, name := range cfg.Passes {
		switch name {
		case "shuffle":
			p := obfuscate.NewShufflePass()
			passes = append(passes, p)
		case "junk":
			p := obfuscate.NewJunkPass()
			if v, ok := cfg.Params["junk_density"]; ok {
				p.Density = v
			}
			if v, ok := cfg.Params["junk_kinds"]; ok {
				p.Kinds = uint(v)
			}
			passes = append(passes, p)
		case "bogus":
			p := obfuscate.NewBogusPass()
			if v, ok := cfg.Params["bogus_density"]; ok {
				p.Density = v
			}
			if v, ok := cfg.Params["bogus_templates"]; ok {
				p.Templates = uint(v)
			}
			passes = append(passes, p)
		case "opaque":
			p := obfuscate.NewOpaquePass()
			if v, ok := cfg.Params["opaque_prob"]; ok {
				p.Probability = v
			}
			if v, ok := cfg.Params["opaque_families"]; ok {
				p.Families = uint(v)
			}
			passes = append(passes, p)
		case "flatten":
			p := obfuscate.NewFlattenPass()
			if v, ok := cfg.Params["dispatch_chain"]; ok && v > 0 {
				p.Dispatch = obfuscate.DispatchIfChain
			}
			passes = append(passes, p)
		case "noise":
			p := obfuscate.NewNoisePass()
			if v, ok := cfg.Params["noise_density"]; ok {
				p.Density = v
			}
			passes = append(passes, p)
		case "subst":
			p := obfuscate.NewSubstPass()
			if v, ok := cfg.Params["subst_prob"]; ok {
				p.Probability = v
			}
			passes = append(passes, p)
		case "transpose":
			passes = append(passes, obfuscate.NewTransposePass())
		case "encode":
			p := obfuscate.NewEncodePass()
			if v, ok := cfg.Params["encode_prob"]; ok {
				p.Probability = v
			}
			if v, ok := cfg.Params["encode_schemes"]; ok {
				p.Schemes = uint(v)
			}
			passes = append(passes, p)
		case "permute":
			p := obfuscate.NewPermutePass()
			if v, ok := cfg.Params["dup_ops"]; ok {
				p.NumDuplicatedOps = int(v)
			}
			if v, ok := cfg.Params["dup_aliases_min"]; ok {
				p.AliasesMin = int(v)
			}
			if v, ok := cfg.Params["dup_aliases_max"]; ok {
				p.AliasesMax = int(v)
			}
			if v, ok := cfg.Params["context_sensitive"]; ok && v > 0 {
				p.ContextSensitive = true
			}
			passes = append(passes, p)
		default:
			return nil, fmt.Errorf("config %q: unknown pass %q", cfg.Name, name)
		}
	}
	return passes, nil
}

// Compile lowers the entry's source, applies the passes of cfg, assembles the
// module, applies the opcode permutation to the encoded bytes, and derives the
// per-instruction labels from the final layout.
func (minivmBackend) Compile(entry corpus.CorpusEntry, cfg Config, buildSeed int64) (Build, error) {
	src, err := entry.Source()
	if err != nil {
		return nil, err
	}
	res, err := pipeline.CompileSource(string(src), "corpus", pipeline.Options{Seed: buildSeed})
	if err != nil {
		return nil, err
	}
	fns := make([]*ir.FunctionIR, len(res.Functions))
	for i, f := range res.Functions {
		fns[i] = f.IR
	}

	passes, err := buildPasses(cfg)
	if err != nil {
		return nil, err
	}
	labels, err := obfuscate.RunPipeline(fns, passes, buildSeed)
	if err != nil {
		return nil, fmt.Errorf("passes: %w", err)
	}
	labels.ISAHash = isa.Hash()

	asm, err := assembler.Assemble(fns)
	if err != nil {
		return nil, fmt.Errorf("assemble: %w", err)
	}
	blob := append([]byte(nil), asm.Blob...)

	codeLen := 0
	for _, f := range asm.Functions {
		codeLen += f.Length
	}
	code := blob[len(blob)-codeLen:]

	permuted := false
	for _, name := range cfg.Passes {
		permuted = permuted || name == "permute"
	}
	if permuted {
		decode := obfuscate.BuildDecodeTable(labels.OpcodePermutation)
		copy(blob[blobDecodeOffset:blobDecodeOffset+256], decode[:])
	} else {
		// Canonical encoding: record the identity mapping of the ISA.
		for i := 0; i < isa.NumOps; i++ {
			labels.OpcodePermutation[strconv.Itoa(int(isa.Table[i].Canonical))] = isa.Table[i].Mnemonic
		}
	}

	for i, fn := range fns {
		fa := asm.Functions[i]
		fl := labels.GetFunctionLabels(fn.Name, i)
		fl.FuncID = fa.FuncID
		fl.Offset = fa.Offset
		fl.Length = fa.Length
		fl.Params = fn.NumParams
		fl.Locals = fn.NumLocals
		fl.Returns = fn.NumReturns
		if err := layoutFunction(fn, fl, code[fa.Offset:fa.Offset+fa.Length], permuted); err != nil {
			return nil, fmt.Errorf("function %s: %w", fn.Name, err)
		}
	}

	// Rename the entry function's label from the Go identifier (camelCase)
	// to the corpus id (snake_case) so labels.json uses dataset-consistent names.
	// This must happen AFTER layoutFunction, which looks up by Go name.
	for _, fl := range labels.Functions {
		if fl.Name == entry.FuncName {
			fl.Name = entry.Name
		}
	}

	mod, err := runtime.RegisterModule(blob)
	if err != nil {
		return nil, fmt.Errorf("load module: %w", err)
	}
	if _, ok := mod.Funcs[entry.FuncName]; !ok {
		return nil, fmt.Errorf("entry function %q not in module", entry.FuncName)
	}
	return &minivmBuild{entry: entry.FuncName, mod: mod, labels: labels, blob: blob}, nil
}

// layoutFunction walks the final IR of one function next to its encoded
// bytes. It rewrites every opcode byte to the physical byte the permute pass
// chose (if permuted) and fills fl.Instructions.
func layoutFunction(fn *ir.FunctionIR, fl *obfuscate.FunctionLabels, code []byte, permuted bool) error {
	idx := newLabelIndex(fl)
	fl.Instructions = make([]obfuscate.InstrLabel, 0, len(fn.Instrs))

	type span struct {
		enc *obfuscate.EncodedImmediate
		src int
	}
	spans := map[int]*span{} // replaced uid -> its decode span

	pc := 0
	for _, instr := range fn.Instrs {
		info := isa.Lookup(instr.Op)
		n := info.InstrLen()
		if pc+n > len(code) {
			return fmt.Errorf("uid %d: instruction exceeds code (%d+%d > %d)", instr.UID, pc, n, len(code))
		}
		if code[pc] != info.Canonical {
			return fmt.Errorf("uid %d: layout out of sync at offset %d", instr.UID, pc)
		}
		if permuted {
			phys, err := physByte(instr.Comment)
			if err != nil {
				return fmt.Errorf("uid %d (%s): %w", instr.UID, info.Mnemonic, err)
			}
			code[pc] = phys
		}

		il := obfuscate.InstrLabel{
			UID:            instr.UID,
			ByteOffset:     pc,
			Length:         n,
			PhysicalOpcode: int(code[pc]),
			SemanticOp:     info.Mnemonic,
			Operands:       wireOperands(code[pc+1:pc+n], info),
			Origin:         "orig",
		}
		if instr.Op == isa.VM_IMM && len(instr.Operands) > 0 {
			if ci := instr.Operands[0]; ci >= 0 && ci < len(fn.Constants) {
				v := fn.Constants[ci].I64
				if fn.Constants[ci].Kind == ir.Bool && fn.Constants[ci].B {
					v = 1
				}
				il.Imm = &v
			}
		}

		// ref is the uid whose provenance this instruction inherits: itself,
		// or the VM_IMM it replaces when it is part of an encode span.
		ref := instr.UID
		encSrc := -1 // uid of the VM_IMM an encode span replaces
		comment := instr.Comment
		switch {
		case strings.HasPrefix(comment, "encode:"):
			il.Origin = "encode"
			scheme, src, val, err := parseEncodeTag(comment)
			if err != nil {
				return fmt.Errorf("uid %d: %w", instr.UID, err)
			}
			ref = src
			encSrc = src
			// A constant inserted by the substitution pass inherits the
			// provenance of the instruction that substitution replaced
			// (ADR-042); without this the decode span would look inserted.
			if orig, ok := idx.substOrig[src]; ok {
				ref = orig
			}
			sp := spans[src]
			if sp == nil {
				sp = &span{enc: &obfuscate.EncodedImmediate{Scheme: scheme, Original: val}, src: src}
				spans[src] = sp
			}
			sp.enc.SpanUIDs = append(sp.enc.SpanUIDs, instr.UID)
			il.EncodedImm = sp.enc
		case strings.HasPrefix(comment, "subst:"):
			il.Origin = "subst"
			if src, err := parseSubstTag(comment); err == nil {
				ref = src
			}
		case strings.HasPrefix(comment, "noise:"):
			il.Origin = "noise"
		case strings.HasPrefix(comment, "junk:"):
			il.Origin = "junk"
		case strings.HasPrefix(comment, "opaque:"):
			il.Origin = "opaque"
		case strings.HasPrefix(comment, "flatten:"):
			il.Origin = "flatten"
		case strings.HasPrefix(comment, "transpose:"):
			il.Origin = "transpose"
		case instr.UID >= passUIDBase:
			return fmt.Errorf("uid %d: pass-inserted instruction without origin tag %q", instr.UID, comment)
		}

		if ref < passUIDBase {
			u := ref
			il.OriginUID = &u
		}
		if g, ok := idx.dummy[ref]; ok {
			id, kind := g.ID, g.Kind
			il.IsDummy = true
			il.DummyGroup = &id
			il.DummyKind = &kind
		}
		if id, ok := idx.opaque[ref]; ok {
			il.OpaqueID = &id
		}
		if id, ok := idx.subst[instr.UID]; ok {
			il.SubstID = &id
		} else if id, ok := idx.subst[encSrc]; ok && encSrc >= 0 {
			il.SubstID = &id
		}
		if b, ok := idx.srcBlock[ref]; ok {
			il.SrcBlock = &b
		}
		if b, ok := idx.obsBlock[instr.UID]; ok {
			il.ObsBlock = b
		} else if b, ok := idx.obsBlock[ref]; ok {
			il.ObsBlock = b
		}

		fl.Instructions = append(fl.Instructions, il)
		pc += n
	}
	// A substitution span may list a VM_IMM that the encode pass replaced by a
	// decode span afterwards; list the decode span instead (ADR-042).
	for i := range fl.Substitutions {
		sg := &fl.Substitutions[i]
		var uids []int
		for _, uid := range sg.SpanUIDs {
			if sp := spans[uid]; sp != nil {
				uids = append(uids, sp.enc.SpanUIDs...)
			} else {
				uids = append(uids, uid)
			}
		}
		sg.SpanUIDs = uids
	}
	if pc != len(code) {
		return fmt.Errorf("layout covers %d of %d code bytes", pc, len(code))
	}
	return nil
}

// labelIndex maps instruction uids to the pass metadata that mentions them.
type labelIndex struct {
	dummy  map[int]obfuscate.DummyGroup
	opaque map[int]int
	subst  map[int]int
	// substOrig maps every span uid of a substitution to the original
	// instruction it replaced.
	substOrig map[int]int
	srcBlock  map[int]int
	obsBlock  map[int]int
}

func newLabelIndex(fl *obfuscate.FunctionLabels) labelIndex {
	idx := labelIndex{
		dummy:     map[int]obfuscate.DummyGroup{},
		opaque:    map[int]int{},
		subst:     map[int]int{},
		substOrig: map[int]int{},
		srcBlock:  map[int]int{},
		obsBlock:  map[int]int{},
	}
	for _, g := range fl.DummyGroups {
		for _, uid := range g.UIDs {
			idx.dummy[uid] = g
		}
	}
	for _, p := range fl.OpaquePreds {
		for _, uid := range p.GuardUIDs {
			idx.opaque[uid] = p.ID
		}
		idx.opaque[p.BranchUID] = p.ID
		for _, uid := range p.DeadBlockUIDs {
			idx.opaque[uid] = p.ID
		}
	}
	for _, sg := range fl.Substitutions {
		for _, uid := range sg.SpanUIDs {
			idx.subst[uid] = sg.ID
			idx.substOrig[uid] = sg.OriginalUID
		}
	}
	for _, b := range fl.CFGTrue {
		for _, uid := range b.InstrUIDs {
			idx.srcBlock[uid] = b.BlockID
		}
	}
	for _, b := range fl.CFGObserved {
		for _, uid := range b.InstrUIDs {
			idx.obsBlock[uid] = b.BlockID
		}
	}
	return idx
}

// physByte extracts the physical opcode byte the permute pass recorded in an
// instruction comment ("...|phys:0xNN").
func physByte(comment string) (byte, error) {
	const tag = "|phys:0x"
	i := strings.LastIndex(comment, tag)
	if i < 0 {
		return 0, errors.New("no physical opcode assigned by permute")
	}
	v, err := strconv.ParseUint(comment[i+len(tag):], 16, 8)
	if err != nil {
		return 0, fmt.Errorf("bad physical opcode tag in %q: %w", comment, err)
	}
	return byte(v), nil
}

// parseSubstTag reads "subst:<scheme>:src=<uid>:..." as written by the subst
// pass and returns the original instruction's UID.
func parseSubstTag(comment string) (src int, err error) {
	parts := strings.SplitN(comment, ":", 4)
	if len(parts) < 3 || !strings.HasPrefix(parts[2], "src=") {
		return 0, fmt.Errorf("malformed subst tag %q", comment)
	}
	if src, err = strconv.Atoi(parts[2][4:]); err != nil {
		return 0, fmt.Errorf("malformed subst tag %q: %w", comment, err)
	}
	return src, nil
}

// parseEncodeTag reads "encode:<scheme>:src=<uid>:val=<original>:..." as
// written by the encode pass.
func parseEncodeTag(comment string) (scheme string, src int, val int64, err error) {
	parts := strings.SplitN(comment, ":", 5)
	if len(parts) < 4 || !strings.HasPrefix(parts[2], "src=") || !strings.HasPrefix(parts[3], "val=") {
		return "", 0, 0, fmt.Errorf("malformed encode tag %q", comment)
	}
	if src, err = strconv.Atoi(parts[2][4:]); err != nil {
		return "", 0, 0, fmt.Errorf("malformed encode tag %q: %w", comment, err)
	}
	if val, err = strconv.ParseInt(parts[3][4:], 10, 64); err != nil {
		return "", 0, 0, fmt.Errorf("malformed encode tag %q: %w", comment, err)
	}
	return parts[1], src, val, nil
}

// wireOperands decodes the operand bytes of one instruction exactly as the
// runtime (and therefore the trace "args" field) sees them.
func wireOperands(b []byte, info isa.Info) []int {
	out := make([]int, 0, len(info.Args))
	for _, a := range info.Args {
		switch a {
		case isa.ArgU8:
			out = append(out, int(b[0]))
		case isa.ArgU16:
			out = append(out, int(binary.BigEndian.Uint16(b)))
		case isa.ArgRel16:
			out = append(out, int(int16(binary.BigEndian.Uint16(b))))
		case isa.ArgU24:
			out = append(out, int(b[0])<<16|int(b[1])<<8|int(b[2]))
		}
		b = b[a.Width():]
	}
	return out
}

// minivmBuild is one loaded module together with its labels.
type minivmBuild struct {
	entry  string
	mod    *runtime.Module
	labels *obfuscate.Labels
	blob   []byte // the module as loaded, for the native-trace pilot (export.go)
}

func (b *minivmBuild) Labels() ([]byte, error) {
	data, err := json.MarshalIndent(b.labels, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(data, '\n'), nil
}

// errStepLimit is the panic value limitTracer uses to stop a run.
type errStepLimit struct{ max int }

func (e errStepLimit) Error() string {
	return fmt.Sprintf("step limit of %d instructions exceeded", e.max)
}

// limitTracer forwards to a JSONL tracer and aborts the run once the step
// budget is used up. The runtime has no step limit of its own, so the abort
// is a panic that Run recovers.
type limitTracer struct {
	*runtime.JSONLTracer
	max int
}

func (t *limitTracer) OnStep(frame *runtime.Frame, op isa.Op, args []int) {
	if t.Steps() >= t.max {
		panic(errStepLimit{t.max})
	}
	t.JSONLTracer.OnStep(frame, op, args)
}

func (b *minivmBuild) Run(args []int64, trace io.Writer, maxSteps int) (result int64, steps int, err error) {
	tracer := &limitTracer{JSONLTracer: runtime.NewJSONLTracer(trace), max: maxSteps}
	defer func() {
		if r := recover(); r != nil {
			limit, ok := r.(errStepLimit)
			if !ok {
				panic(r)
			}
			result, steps, err = 0, tracer.Steps(), limit
		}
	}()

	callArgs := make([]interface{}, len(args))
	for i, a := range args {
		callArgs[i] = a
	}
	out, err := runtime.CallWith(b.mod, b.entry, []runtime.CallOption{runtime.WithTracer(tracer)}, callArgs...)
	if err != nil {
		return 0, tracer.Steps(), err
	}
	if err := tracer.Flush(); err != nil {
		return 0, tracer.Steps(), fmt.Errorf("write trace: %w", err)
	}
	switch v := out.(type) {
	case int64:
		result = v
	case bool:
		if v {
			result = 1
		}
	default:
		return 0, tracer.Steps(), fmt.Errorf("%s returned no value", b.entry)
	}
	return result, tracer.Steps(), nil
}
