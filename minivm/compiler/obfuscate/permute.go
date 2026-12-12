package obfuscate

import (
	"fmt"
	"math/rand"
	"sort"

	"minivm/ir"
	"minivm/isa"
)

// PermutePass creates a per-build random permutation of the opcode space.
// Each semantic operation gets one or more random physical byte values.
// Hot operations can get 2-3 different physical bytes (handler duplication).
type PermutePass struct {
	// ByteRangeLo is the lowest physical byte value. Default: 0x10.
	ByteRangeLo byte
	// ByteRangeHi is the highest physical byte value. Default: 0xFF.
	ByteRangeHi byte
	// NumDuplicatedOps is how many of the most frequent ops get aliases.
	// Default: 6.
	NumDuplicatedOps int
	// AliasesMin is the minimum physical bytes per duplicated op. Default: 2.
	AliasesMin int
	// AliasesMax is the maximum physical bytes per duplicated op. Default: 3.
	AliasesMax int
	// ContextSensitive enables context-dependent alias selection.
	// When true, the alias chosen for a duplicated op depends on the
	// preceding instruction's semantic op, creating statistical bigram
	// patterns that the ML model must learn to ignore. Default: false.
	ContextSensitive bool
}

// NewPermutePass returns a PermutePass with default parameters.
func NewPermutePass() *PermutePass {
	return &PermutePass{
		ByteRangeLo:      0x10,
		ByteRangeHi:      0xFF,
		NumDuplicatedOps: 6,
		AliasesMin:       2,
		AliasesMax:       3,
	}
}

func (p *PermutePass) Name() string { return "permute" }

// opFreq tracks the frequency of a semantic op across all functions.
type opFreq struct {
	op    isa.Op
	count int
}

func (p *PermutePass) Apply(fns []*ir.FunctionIR, rng *rand.Rand, labels *Labels) error {
	lo := p.ByteRangeLo
	hi := p.ByteRangeHi
	numDup := p.NumDuplicatedOps
	aliasMin := p.AliasesMin
	aliasMax := p.AliasesMax

	if lo == 0 {
		lo = 0x10
	}
	if hi == 0 {
		hi = 0xFF
	}
	if numDup <= 0 {
		numDup = 6
	}
	if aliasMin <= 0 {
		aliasMin = 2
	}
	if aliasMax <= 0 {
		aliasMax = 3
	}

	labels.PassParams["permute"] = map[string]interface{}{
		"byte_range":        []int{int(lo), int(hi)},
		"dup_ops":           numDup,
		"dup_aliases":       []int{aliasMin, aliasMax},
		"context_sensitive": p.ContextSensitive,
	}

	// Count op frequencies across all functions.
	freqs := make(map[isa.Op]int)
	for _, fn := range fns {
		for _, instr := range fn.Instrs {
			freqs[instr.Op]++
		}
	}

	// Collect used ops and sort by frequency (descending).
	var usedOps []opFreq
	for op, count := range freqs {
		usedOps = append(usedOps, opFreq{op, count})
	}
	sort.Slice(usedOps, func(i, j int) bool {
		if usedOps[i].count != usedOps[j].count {
			return usedOps[i].count > usedOps[j].count
		}
		return usedOps[i].op < usedOps[j].op // deterministic tie-break
	})

	// Determine which ops get duplicated (the most frequent ones).
	dupOps := make(map[isa.Op]bool)
	for i := 0; i < numDup && i < len(usedOps); i++ {
		dupOps[usedOps[i].op] = true
	}

	// Build the available byte pool.
	byteRange := int(hi) - int(lo) + 1
	availableBytes := make([]byte, byteRange)
	for i := range availableBytes {
		availableBytes[i] = byte(int(lo) + i)
	}
	// Shuffle the available bytes.
	rng.Shuffle(len(availableBytes), func(i, j int) {
		availableBytes[i], availableBytes[j] = availableBytes[j], availableBytes[i]
	})

	// Compute total bytes needed: 1 per non-duplicated op + aliases per duplicated op.
	totalNeeded := 0
	dupAliasCount := make(map[isa.Op]int) // how many aliases each dup op gets
	for _, of := range usedOps {
		if dupOps[of.op] {
			n := aliasMin + rng.Intn(aliasMax-aliasMin+1) // [aliasMin, aliasMax]
			dupAliasCount[of.op] = n
			totalNeeded += n
		} else {
			totalNeeded++
		}
	}

	if totalNeeded > byteRange {
		return fmt.Errorf("permute: need %d distinct bytes but range [0x%02X, 0x%02X] has only %d",
			totalNeeded, lo, hi, byteRange)
	}

	// Assign bytes: iterate used ops in deterministic order (sorted by Op value).
	sortedUsed := make([]isa.Op, len(usedOps))
	for i, of := range usedOps {
		sortedUsed[i] = of.op
	}
	sort.Slice(sortedUsed, func(i, j int) bool {
		return sortedUsed[i] < sortedUsed[j]
	})

	byteIdx := 0
	// opToBytes maps semantic op -> list of physical bytes assigned.
	opToBytes := make(map[isa.Op][]byte)
	for _, op := range sortedUsed {
		if dupOps[op] {
			n := dupAliasCount[op]
			bytes := make([]byte, n)
			for i := 0; i < n; i++ {
				bytes[i] = availableBytes[byteIdx]
				byteIdx++
			}
			opToBytes[op] = bytes
		} else {
			opToBytes[op] = []byte{availableBytes[byteIdx]}
			byteIdx++
		}
	}

	// Build the 256-entry decode table.
	var decodeTable [256]byte
	for i := range decodeTable {
		decodeTable[i] = 0xFF // invalid
	}
	for op, bytes := range opToBytes {
		for _, b := range bytes {
			decodeTable[b] = byte(op)
		}
	}

	// Record the opcode permutation in labels.
	labels.OpcodePermutation = make(map[string]string)
	for op, bytes := range opToBytes {
		info := isa.Lookup(op)
		for _, b := range bytes {
			labels.OpcodePermutation[fmt.Sprintf("%d", b)] = info.Mnemonic
		}
	}

	// Rewrite each instruction's physical opcode. For duplicated ops, pick
	// one of the aliases uniformly at random per instruction site — or, in
	// context-sensitive mode, choose deterministically based on the
	// preceding instruction's semantic op.
	for _, fn := range fns {
		for i := range fn.Instrs {
			op := fn.Instrs[i].Op
			bytes, ok := opToBytes[op]
			if !ok {
				continue
			}
			var chosen byte
			if p.ContextSensitive && i > 0 && len(bytes) > 1 {
				prevOp := fn.Instrs[i-1].Op
				// Deterministic per (prevOp, build) but varies across builds
				// via the byte pool's random ordering.
				contextIdx := (int(prevOp) * 31) % len(bytes)
				chosen = bytes[contextIdx]
			} else {
				chosen = bytes[rng.Intn(len(bytes))]
			}
			// Store the physical byte in the instruction's comment for now.
			// The actual encoding happens at assembly time; here we record
			// which byte to use.
			fn.Instrs[i].Comment += fmt.Sprintf("|phys:0x%02X", chosen)
		}
	}

	return nil
}

// BuildDecodeTable constructs the decode table from the labels' opcode permutation.
// This is used by the assembler to emit the module header.
func BuildDecodeTable(perm map[string]string) [256]byte {
	var table [256]byte
	for i := range table {
		table[i] = 0xFF
	}
	for byteStr, mnemonic := range perm {
		var b int
		fmt.Sscanf(byteStr, "%d", &b)
		// Find the Op for this mnemonic.
		for i := 0; i < isa.NumOps; i++ {
			if isa.Table[i].Mnemonic == mnemonic {
				table[b] = byte(isa.Table[i].Op)
				break
			}
		}
	}
	return table
}
