// Package obfuscate implements the toggleable obfuscation pass pipeline for
// minivm. Each pass transforms the IR and records ground-truth metadata (labels)
// that the ML side trains on.
package obfuscate

import (
	"encoding/json"
	"os"
)

// InstrLabel holds per-instruction ground-truth metadata.
type InstrLabel struct {
	UID            int               `json:"uid"`
	ByteOffset     int               `json:"byte_offset"`
	Length         int               `json:"length"`
	PhysicalOpcode int               `json:"physical_opcode"`
	SemanticOp     string            `json:"semantic_op"`
	Operands       []int             `json:"operands"`
	Imm            *int64            `json:"imm"`
	Origin         string            `json:"origin"` // "orig" | "junk" | "noise" | "opaque" | "flatten" | "encode" | "subst" | "transpose"
	OriginUID      *int              `json:"origin_uid"`
	IsDummy        bool              `json:"is_dummy"`
	DummyGroup     *int              `json:"dummy_group"`
	DummyKind      *string           `json:"dummy_kind"` // "net_zero" | "dead_store" | "dead_block" | "spill_fill"
	OpaqueID       *int              `json:"opaque_id"`
	SubstID        *int              `json:"subst_id,omitempty"`
	EncodedImm     *EncodedImmediate `json:"encoded_immediate"`
	SrcBlock       *int              `json:"src_block"`
	ObsBlock       int               `json:"obs_block"`
}

// EncodedImmediate records information about a constant that was encoded.
type EncodedImmediate struct {
	Scheme   string `json:"scheme"` // "split_add" | "affine" | "xor"
	Original int64  `json:"original"`
	SpanUIDs []int  `json:"span_uids"`
}

// DummyGroup describes a group of dummy instructions inserted by the junk,
// noise, or bogus pass.
type DummyGroup struct {
	ID   int    `json:"id"`
	Kind string `json:"kind"` // "net_zero" | "dead_store" | "dead_block" | "spill_fill" | "bogus_loop"
	UIDs []int  `json:"uids"`
}

// SubstGroup describes a group of instructions that replaced an original
// instruction via the instruction substitution pass.
type SubstGroup struct {
	ID          int    `json:"id"`
	Scheme      string `json:"scheme"`
	OriginalOp  string `json:"original_op"`
	OriginalUID int    `json:"original_uid"`
	SpanUIDs    []int  `json:"span_uids"`
}

// OpaquePredicate describes an opaque predicate inserted by the opaque pass.
type OpaquePredicate struct {
	ID            int    `json:"id"`
	Family        string `json:"family"`
	ReadsLocal    int    `json:"reads_local"`
	GuardUIDs     []int  `json:"guard_uids"`
	BranchUID     int    `json:"branch_uid"`
	DeadEdgeTaken bool   `json:"dead_edge_taken_when"`
	DeadBlockUIDs []int  `json:"dead_block_uids"`
	GuardsBlock   int    `json:"guards_block"`
}

// CFGBlock represents a basic block in the control flow graph.
type CFGBlock struct {
	BlockID   int    `json:"block_id"`
	Role      string `json:"role,omitempty"`      // "dispatcher" | "body" (for observed CFG)
	SrcBlock  *int   `json:"src_block,omitempty"` // original block (for observed CFG body blocks)
	StateID   *int   `json:"state_id,omitempty"`  // dispatcher state ID
	InstrUIDs []int  `json:"instr_uids"`
	Succ      []int  `json:"succ"`
}

// IRTrueEntry is one instruction in the unobfuscated IR snapshot (ir_true).
// It is captured before any obfuscation pass runs and serves as the ground-truth
// target for T1 (trace -> IR recovery).
type IRTrueEntry struct {
	UID      int    `json:"uid"`
	Op       string `json:"op"`
	Operands []int  `json:"operands"`
	Imm      *int64 `json:"imm,omitempty"`
}

// FunctionLabels holds all labels for a single function.
type FunctionLabels struct {
	Name          string            `json:"name"`
	FuncID        int               `json:"func_id"`
	Offset        int               `json:"offset"`
	Length        int               `json:"length"`
	Params        int               `json:"params"`
	Locals        int               `json:"locals"`
	Returns       int               `json:"returns"`
	IRTrue        []IRTrueEntry     `json:"ir_true"`
	ScratchLocals []int             `json:"scratch_locals"`
	NoiseLocals   []int             `json:"noise_locals,omitempty"`
	BogusLocals   []int             `json:"bogus_locals,omitempty"`
	StateLocal    *int              `json:"state_local"`
	Shuffled        bool              `json:"shuffled"`
	SlotPermutation []int             `json:"slot_permutation,omitempty"` // maps original slot → shuffled slot
	PaddingSlots    []int             `json:"padding_slots,omitempty"`    // indices of never-accessed padding slots
	Transposed       bool  `json:"transposed"`
	BlockPermutation []int `json:"block_permutation,omitempty"` // maps original block index -> new position
	Flattened       bool              `json:"flattened"`
	CFGTrue       []CFGBlock        `json:"cfg_true"`
	CFGObserved   []CFGBlock        `json:"cfg_observed"`
	OpaquePreds   []OpaquePredicate `json:"opaque_predicates"`
	DummyGroups   []DummyGroup      `json:"dummy_groups"`
	Substitutions []SubstGroup      `json:"substitutions,omitempty"`
	Instructions  []InstrLabel      `json:"instructions"`
}

// Labels holds the complete ground-truth metadata for a build.
type Labels struct {
	Schema            string                 `json:"schema"`
	ISAHash           string                 `json:"isa_hash"`
	BuildSeed         int64                  `json:"build_seed"`
	Tier              string                 `json:"tier"`
	Config            string                 `json:"config"`
	Passes            []string               `json:"passes"`
	PassParams        map[string]interface{} `json:"pass_params"`
	OpcodePermutation map[string]string      `json:"opcode_permutation"`
	Functions         []*FunctionLabels      `json:"functions"`

	// Internal state not serialized — used during pass execution.
	nextUID int
}

// NewLabels creates a new Labels instance ready for use.
func NewLabels(seed int64, isaHash string) *Labels {
	return &Labels{
		Schema:            "minivm-labels/1",
		ISAHash:           isaHash,
		BuildSeed:         seed,
		Tier:              "T1",
		Config:            "plain",
		Passes:            []string{},
		PassParams:        make(map[string]interface{}),
		OpcodePermutation: make(map[string]string),
		Functions:         nil,
		nextUID:           1_000_000,
	}
}

// AllocUID returns the next available fresh UID and advances the counter.
func (l *Labels) AllocUID() int {
	uid := l.nextUID
	l.nextUID++
	return uid
}

// AllocUIDs returns n consecutive fresh UIDs.
func (l *Labels) AllocUIDs(n int) []int {
	uids := make([]int, n)
	for i := range uids {
		uids[i] = l.nextUID
		l.nextUID++
	}
	return uids
}

// GetFunctionLabels returns the FunctionLabels for the given function name,
// creating it if it doesn't exist.
func (l *Labels) GetFunctionLabels(name string, funcID int) *FunctionLabels {
	for _, fl := range l.Functions {
		if fl.Name == name {
			return fl
		}
	}
	fl := &FunctionLabels{
		Name:   name,
		FuncID: funcID,
	}
	l.Functions = append(l.Functions, fl)
	return fl
}

// WriteJSON writes the labels to a JSON file.
func (l *Labels) WriteJSON(path string) error {
	data, err := json.MarshalIndent(l, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0644)
}

// intPtr returns a pointer to an int value.
func intPtr(v int) *int {
	return &v
}

// int64Ptr returns a pointer to an int64 value.
func int64Ptr(v int64) *int64 {
	return &v
}

// strPtr returns a pointer to a string value.
func strPtr(v string) *string {
	return &v
}
