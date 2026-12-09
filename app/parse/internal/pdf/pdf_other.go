// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build !(linux && cgo)

// Package pdf extracts the text of a PDF page by page. On this system there is no PDF reader yet.
package pdf

import (
	"errors"
	"time"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

// Parse always fails: PDF is built for Linux with cgo only so far.
func Parse([]byte, time.Time) (*doc.Result, error) {
	return nil, errors.New("PDF is not supported on this system yet")
}

// RenderPage always fails with ErrRenderUnsupported: PDF rendering requires native PDFium (Linux with cgo).
func RenderPage([]byte, int, int, time.Time) (*doc.RenderedPage, error) {
	return nil, ErrRenderUnsupported
}
