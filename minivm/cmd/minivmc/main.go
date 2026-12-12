// Command minivmc compiles Go source files containing //mini:protect annotated
// functions into minivm bytecode. It can optionally dump IR, disassembly, and
// generate stub files for build-tag-based replacement.
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"minivm/compiler/pipeline"
	"minivm/compiler/stubgen"
	"minivm/disasm"
)

func main() {
	seed := flag.Int64("seed", 0, "random seed for obfuscation")
	obf := flag.String("obf", "", "comma-separated obfuscation pass names")
	dumpIR := flag.Bool("dump-ir", false, "print IR before assembly")
	dumpBytecode := flag.Bool("dump-bytecode", false, "print raw bytecode hex")
	disasmFlag := flag.Bool("disasm", false, "print disassembled output")
	pkg := flag.String("pkg", "", "package name for compilation")
	outputDir := flag.String("output-dir", ".", "output directory for generated stubs")
	flag.Parse()

	files := flag.Args()
	if len(files) == 0 {
		fmt.Fprintln(os.Stderr, "usage: minivmc [flags] <file.go> [file.go ...]")
		flag.PrintDefaults()
		os.Exit(1)
	}

	pkgName := *pkg
	if pkgName == "" {
		pkgName = "main"
	}

	var passes []string
	if *obf != "" {
		passes = strings.Split(*obf, ",")
	}

	opts := pipeline.Options{
		Seed:    *seed,
		Passes:  passes,
		DumpIR:  *dumpIR,
		DumpAsm: *disasmFlag,
	}

	result, err := pipeline.CompileFiles(files, pkgName, opts)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}

	fmt.Fprintf(os.Stderr, "compiled %d function(s), %d bytes bytecode\n",
		len(result.Functions), len(result.Module.Blob))

	// Dump IR if requested.
	if *dumpIR {
		for _, cf := range result.Functions {
			fmt.Printf("; --- IR for %s ---\n", cf.Name)
			for i, instr := range cf.IR.Instrs {
				comment := ""
				if instr.Comment != "" {
					comment = "  ; " + instr.Comment
				}
				fmt.Printf("  %04d: [uid=%d] %v %v%s\n", i, instr.UID, instr.Op, instr.Operands, comment)
			}
			fmt.Println()
		}
	}

	// Dump bytecode hex if requested.
	if *dumpBytecode {
		blob := result.Module.Blob
		for i := 0; i < len(blob); i += 16 {
			end := i + 16
			if end > len(blob) {
				end = len(blob)
			}
			fmt.Printf("%04x: ", i)
			for j := i; j < end; j++ {
				fmt.Printf("%02x ", blob[j])
			}
			fmt.Println()
		}
	}

	// Disassemble if requested.
	if *disasmFlag {
		text, err := disasm.Disassemble(result.Module.Blob)
		if err != nil {
			fmt.Fprintf(os.Stderr, "disassembly error: %v\n", err)
			os.Exit(1)
		}
		fmt.Println(text)
	}

	// Generate stub file.
	fset := result.Functions[0].IR // we need the decl for stub generation
	_ = fset                       // stub generation requires the AST declarations

	var stubFuncs []stubgen.StubFunc
	for _, cf := range result.Functions {
		// We need to extract param/return info. Since we have the IR but not the
		// AST declaration at this point, we build stub info from the IR metadata
		// and the function assembly info.
		//
		// For a full implementation, the pipeline would also pass through the
		// ProtectedFunction list. For now, we use what we have from the assembler.
		sf := stubgen.StubFunc{
			Name:      cf.Name,
			HasReturn: true, // conservative default
		}
		stubFuncs = append(stubFuncs, sf)
	}

	params := stubgen.Params{
		PackageName: pkgName,
		ModuleName:  "minivm",
		Blob:        result.Module.Blob,
		Functions:   stubFuncs,
	}

	stubCode, err := stubgen.Generate(params)
	if err != nil {
		fmt.Fprintf(os.Stderr, "stub generation error: %v\n", err)
		os.Exit(1)
	}

	// Determine output filename.
	baseName := filepath.Base(files[0])
	ext := filepath.Ext(baseName)
	stubName := strings.TrimSuffix(baseName, ext) + "_mini_protected.go"
	outPath := filepath.Join(*outputDir, stubName)

	if err := os.WriteFile(outPath, stubCode, 0644); err != nil {
		fmt.Fprintf(os.Stderr, "write stub: %v\n", err)
		os.Exit(1)
	}

	fmt.Fprintf(os.Stderr, "wrote stub: %s\n", outPath)
}
