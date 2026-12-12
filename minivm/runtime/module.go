package runtime

import (
	"encoding/binary"
	"fmt"
	"sync"

	"minivm/isa"
)

// FuncMeta describes one function inside a loaded module.
type FuncMeta struct {
	Name     string
	FuncID   int
	Offset   int // absolute byte offset in Module.Bytecode
	Length   int // byte length of the function's code
	Params   int
	Locals   int
	Returns  int
	ConstOff int // start index into Module.Consts
	ConstLen int // number of constants owned by this function
}

// Module is a loaded bytecode module ready for execution.
type Module struct {
	Name      string
	Bytecode  []byte
	Consts    []Value
	Decode    [256]byte
	Funcs     map[string]FuncMeta
	funcsByID []FuncMeta
}

// FuncByID returns the FuncMeta for a numeric function ID.
func (m *Module) FuncByID(id int) (FuncMeta, bool) {
	if id < 0 || id >= len(m.funcsByID) {
		return FuncMeta{}, false
	}
	return m.funcsByID[id], true
}

// Module blob magic and version constants.
var moduleMagic = [4]byte{'M', 'V', '1', 0x00}

const moduleVersion = 1

// RegisterModule parses a serialized module blob and returns a ready Module.
//
// Blob format (all multi-byte integers are big-endian):
//
//	magic        4 bytes  'M' 'V' '1' 0x00
//	version      U8       = 1
//	flags        U8       bit0 = encrypted (ignored for now)
//	isa_hash     4 bytes
//	decode       256 bytes
//	n_funcs      U16
//	funcs[n_funcs]:
//	    name_len U8, name bytes (UTF-8)
//	    offset   U32, length U32
//	    params   U8, locals U16, returns U8
//	    const_off U16, const_len U16
//	n_consts     U16
//	consts[n_consts]:
//	    kind     U8  (0=int, 1=bool)
//	    value    8 bytes  int64
//	code_len     U32
//	code         code_len bytes
func RegisterModule(blob []byte) (*Module, error) {
	if len(blob) < 4+1+1+4+256+2 {
		return nil, fmt.Errorf("module blob too short (%d bytes)", len(blob))
	}
	pos := 0

	// Magic.
	var magic [4]byte
	copy(magic[:], blob[pos:pos+4])
	pos += 4
	if magic != moduleMagic {
		return nil, fmt.Errorf("bad magic: %v", magic)
	}

	// Version.
	version := blob[pos]
	pos++
	if version != moduleVersion {
		return nil, fmt.Errorf("unsupported module version %d", version)
	}

	// Flags (ignored for now).
	_ = blob[pos] // flags
	pos++

	// ISA hash.
	isaHash := fmt.Sprintf("%x", blob[pos:pos+4])
	pos += 4
	expectedHash := isa.Hash()
	if isaHash != expectedHash {
		return nil, fmt.Errorf("ISA hash mismatch: blob=%s expected=%s", isaHash, expectedHash)
	}

	// Decode table.
	if pos+256 > len(blob) {
		return nil, fmt.Errorf("blob truncated in decode table")
	}
	var decode [256]byte
	copy(decode[:], blob[pos:pos+256])
	pos += 256

	// Function table.
	if pos+2 > len(blob) {
		return nil, fmt.Errorf("blob truncated before n_funcs")
	}
	nFuncs := int(binary.BigEndian.Uint16(blob[pos : pos+2]))
	pos += 2

	funcs := make(map[string]FuncMeta, nFuncs)
	funcsByID := make([]FuncMeta, nFuncs)

	for i := 0; i < nFuncs; i++ {
		if pos+1 > len(blob) {
			return nil, fmt.Errorf("blob truncated at func %d name_len", i)
		}
		nameLen := int(blob[pos])
		pos++
		if pos+nameLen > len(blob) {
			return nil, fmt.Errorf("blob truncated at func %d name", i)
		}
		name := string(blob[pos : pos+nameLen])
		pos += nameLen

		if pos+4+4+1+2+1+2+2 > len(blob) {
			return nil, fmt.Errorf("blob truncated at func %d metadata", i)
		}
		offset := int(binary.BigEndian.Uint32(blob[pos : pos+4]))
		pos += 4
		length := int(binary.BigEndian.Uint32(blob[pos : pos+4]))
		pos += 4
		params := int(blob[pos])
		pos++
		locals := int(binary.BigEndian.Uint16(blob[pos : pos+2]))
		pos += 2
		returns := int(blob[pos])
		pos++
		constOff := int(binary.BigEndian.Uint16(blob[pos : pos+2]))
		pos += 2
		constLen := int(binary.BigEndian.Uint16(blob[pos : pos+2]))
		pos += 2

		fm := FuncMeta{
			Name:     name,
			FuncID:   i,
			Offset:   offset,
			Length:   length,
			Params:   params,
			Locals:   locals,
			Returns:  returns,
			ConstOff: constOff,
			ConstLen: constLen,
		}
		funcs[name] = fm
		funcsByID[i] = fm
	}

	// Constant pool.
	if pos+2 > len(blob) {
		return nil, fmt.Errorf("blob truncated before n_consts")
	}
	nConsts := int(binary.BigEndian.Uint16(blob[pos : pos+2]))
	pos += 2

	consts := make([]Value, nConsts)
	for i := 0; i < nConsts; i++ {
		if pos+1+8 > len(blob) {
			return nil, fmt.Errorf("blob truncated at const %d", i)
		}
		kind := blob[pos]
		pos++
		val := int64(binary.BigEndian.Uint64(blob[pos : pos+8]))
		pos += 8

		switch kind {
		case 0: // int
			consts[i] = IntVal(val)
		case 1: // bool
			consts[i] = BoolVal(val != 0)
		default:
			return nil, fmt.Errorf("unknown const kind %d at index %d", kind, i)
		}
	}

	// Code section.
	if pos+4 > len(blob) {
		return nil, fmt.Errorf("blob truncated before code_len")
	}
	codeLen := int(binary.BigEndian.Uint32(blob[pos : pos+4]))
	pos += 4
	if pos+codeLen > len(blob) {
		return nil, fmt.Errorf("blob truncated in code section: need %d bytes, have %d", codeLen, len(blob)-pos)
	}
	code := make([]byte, codeLen)
	copy(code, blob[pos:pos+codeLen])

	return &Module{
		Bytecode:  code,
		Consts:    consts,
		Decode:    decode,
		Funcs:     funcs,
		funcsByID: funcsByID,
	}, nil
}

// ── Global module registry ──────────────────────────────────────────

var (
	registryMu sync.RWMutex
	registry   = map[string]*Module{}
)

// RegisterModuleGlobal parses a blob and stores the resulting Module under the
// given name in the global registry. It returns the module or an error.
func RegisterModuleGlobal(name string, blob []byte) (*Module, error) {
	mod, err := RegisterModule(blob)
	if err != nil {
		return nil, err
	}
	mod.Name = name
	registryMu.Lock()
	registry[name] = mod
	registryMu.Unlock()
	return mod, nil
}

// LookupModule retrieves a module from the global registry by name.
func LookupModule(name string) *Module {
	registryMu.RLock()
	defer registryMu.RUnlock()
	return registry[name]
}

// ClearRegistry removes all modules from the global registry (for testing).
func ClearRegistry() {
	registryMu.Lock()
	registry = map[string]*Module{}
	registryMu.Unlock()
}
