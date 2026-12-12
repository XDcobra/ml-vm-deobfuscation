package lowering

import (
	"fmt"
	"go/ast"
	"go/token"
)

// PositionedError carries source-location context for compile errors.
type PositionedError struct {
	File    string
	Line    int
	Column  int
	Message string
	Hint    string
	Cause   error
}

func (e *PositionedError) Error() string {
	loc := fmt.Sprintf("%s:%d:%d", e.File, e.Line, e.Column)
	msg := fmt.Sprintf("%s: %s", loc, e.Message)
	if e.Hint != "" {
		msg += " (" + e.Hint + ")"
	}
	if e.Cause != nil {
		msg += ": " + e.Cause.Error()
	}
	return msg
}

func (e *PositionedError) Unwrap() error {
	return e.Cause
}

// errorAt creates a positioned error from an AST node's location.
func errorAt(fset *token.FileSet, node ast.Node, format string, args ...any) error {
	if fset == nil || node == nil {
		return fmt.Errorf(format, args...)
	}
	pos := fset.Position(node.Pos())
	return &PositionedError{
		File:    pos.Filename,
		Line:    pos.Line,
		Column:  pos.Column,
		Message: fmt.Sprintf(format, args...),
	}
}

// errorAtWithHint creates a positioned error with an additional hint string.
func errorAtWithHint(fset *token.FileSet, node ast.Node, hint string, format string, args ...any) error {
	if fset == nil || node == nil {
		return fmt.Errorf(format, args...)
	}
	pos := fset.Position(node.Pos())
	return &PositionedError{
		File:    pos.Filename,
		Line:    pos.Line,
		Column:  pos.Column,
		Message: fmt.Sprintf(format, args...),
		Hint:    hint,
	}
}
