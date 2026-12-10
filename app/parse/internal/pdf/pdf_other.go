// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build !((linux || darwin || windows) && cgo)

// Package pdf extracts the text of a PDF page by page. Without cgo and PDFium, PDF parsing is disabled.
package pdf

import (
	"errors"
	"time"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

// Parse always fails when built without cgo and native PDFium.
func Parse([]byte, time.Time) (*doc.Result, error) {
	return nil, errors.New("PDF is not supported in this build")
}

// RenderPage always fails with ErrRenderUnsupported: PDF rendering requires native PDFium with cgo.
func RenderPage([]byte, int, int, time.Time) (*doc.RenderedPage, error) {
	return nil, ErrRenderUnsupported
}
