// Package stubgen generates Go source files that embed compiled minivm bytecode
// and provide wrapper functions that invoke the VM runtime. The generated files
// use the "miniprotect" build tag so the original source is replaced at build
// time.
package stubgen

import (
	"bytes"
	"fmt"
	"go/ast"
	"go/format"
	"go/printer"
	"go/token"
	"text/template"
)

// Params contains everything needed to generate a stub file.
type Params struct {
	PackageName string
	ModuleName  string
	Blob        []byte
	Functions   []StubFunc
}

// StubFunc describes one protected function's wrapper signature.
type StubFunc struct {
	Name       string // original function name
	Params     string // e.g. "a int, b int"
	ArgNames   string // e.g. "a, b"
	ReturnType string // e.g. "int" or "" for void
	HasReturn  bool
}

var stubTemplate = template.Must(template.New("stub").Parse(`//go:build miniprotect

package {{.PackageName}}

import "minivm/runtime"

var _miniModule *runtime.Module

func init() {
	mod, err := runtime.RegisterModule([]byte{ {{- range $i, $b := .Blob}}{{if $i}}, {{end}}{{printf "0x%02X" $b}}{{- end}} })
	if err != nil {
		panic("minivm: failed to register module: " + err.Error())
	}
	_miniModule = mod
}
{{range .Functions}}
func {{.Name}}({{.Params}}){{if .HasReturn}} {{.ReturnType}}{{end}} {
{{- if .HasReturn}}
	result, err := runtime.Call(_miniModule, "{{.Name}}"{{if ne .ArgNames ""}}, {{.ArgNames}}{{end}})
	if err != nil {
		panic("minivm: call {{.Name}} failed: " + err.Error())
	}
	return result.({{.ReturnType}})
{{- else}}
	_, err := runtime.Call(_miniModule, "{{.Name}}"{{if ne .ArgNames ""}}, {{.ArgNames}}{{end}})
	if err != nil {
		panic("minivm: call {{.Name}} failed: " + err.Error())
	}
{{- end}}
}
{{end}}
`))

// Generate produces a formatted Go source file containing the embedded bytecode
// module and wrapper functions for each protected function.
func Generate(params Params) ([]byte, error) {
	var buf bytes.Buffer
	if err := stubTemplate.Execute(&buf, params); err != nil {
		return nil, fmt.Errorf("template execute: %w", err)
	}

	// Format the output for canonical Go style.
	formatted, err := format.Source(buf.Bytes())
	if err != nil {
		// Return unformatted if go/format fails (useful for debugging).
		return buf.Bytes(), fmt.Errorf("go/format: %w (returning unformatted)", err)
	}
	return formatted, nil
}

// BuildStubFunc extracts parameter and return type information from an AST
// function declaration and returns a StubFunc suitable for code generation.
func BuildStubFunc(name string, decl *ast.FuncDecl, fset *token.FileSet) (StubFunc, error) {
	sf := StubFunc{Name: name}

	// Extract parameters.
	if decl.Type.Params != nil {
		var paramParts []string
		var argNames []string
		for _, field := range decl.Type.Params.List {
			typeStr, err := exprToString(fset, field.Type)
			if err != nil {
				return sf, fmt.Errorf("format param type for %s: %w", name, err)
			}
			for _, ident := range field.Names {
				paramParts = append(paramParts, ident.Name+" "+typeStr)
				argNames = append(argNames, ident.Name)
			}
		}
		sf.Params = joinStrings(paramParts, ", ")
		sf.ArgNames = joinStrings(argNames, ", ")
	}

	// Extract return type.
	if decl.Type.Results != nil && len(decl.Type.Results.List) > 0 {
		// We only support single return values in minivm.
		if len(decl.Type.Results.List) > 1 {
			return sf, fmt.Errorf("function %s: multiple return values not supported", name)
		}
		field := decl.Type.Results.List[0]
		typeStr, err := exprToString(fset, field.Type)
		if err != nil {
			return sf, fmt.Errorf("format return type for %s: %w", name, err)
		}
		sf.ReturnType = typeStr
		sf.HasReturn = true
	}

	return sf, nil
}

// exprToString renders an AST expression as a string using go/printer.
func exprToString(fset *token.FileSet, expr ast.Expr) (string, error) {
	var buf bytes.Buffer
	if err := printer.Fprint(&buf, fset, expr); err != nil {
		return "", err
	}
	return buf.String(), nil
}

// joinStrings joins string slices with a separator.
func joinStrings(parts []string, sep string) string {
	if len(parts) == 0 {
		return ""
	}
	var buf bytes.Buffer
	for i, p := range parts {
		if i > 0 {
			buf.WriteString(sep)
		}
		buf.WriteString(p)
	}
	return buf.String()
}
