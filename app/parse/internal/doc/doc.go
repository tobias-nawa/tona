// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package doc holds what tona-parse writes: the result, its limits and the budget that enforces them.
package doc

import (
	"errors"
	"strings"
)

// Limits of one run. They are small on purpose: a document that needs more is cut and says so.
const (
	// MaxInput is the largest file tona-parse reads (the Sources upload cap of tona-app).
	MaxInput = 50 << 20
	// MaxText is the most text bytes one result carries; JSON adds escapes, so the read cap of the client
	// is never reached by a valid result.
	MaxText = 12 << 20
	// MaxPageImageBytes caps one rendered or extracted scanned PDF page image (raw bytes before base64).
	MaxPageImageBytes = 2 << 20
	// MaxImageBytes caps total raw scanned-page image bytes across one PDF result (base64 stays within the 16 MiB client cap).
	MaxImageBytes = 6 << 20
	// MaxCells is the most spreadsheet cells (empty padding included) one result carries.
	MaxCells = 1_000_000
	// MaxWords is the most positioned words across all PDF pages in one result.
	MaxWords = 250_000
	// MaxCellBytes cuts one cell or one page; a longer text is shortened and the result is marked truncated.
	MaxCellBytes = 32 << 10
	// MaxXMLDepth is the deepest element nesting accepted.
	MaxXMLDepth = 256
	// MinRenderDim is the smallest pixel cap accepted for PDF page rendering.
	MinRenderDim = 64
	// MaxRenderDim caps the longest rendered edge in pixels for full-page viewing.
	MaxRenderDim = 1600
	// DefaultRenderDim is the longest rendered edge when the caller omits max-dim.
	DefaultRenderDim = 1600
)

// Result is the one JSON document tona-parse writes. Every string in it is untrusted data.
type Result struct {
	Kind      string   `json:"kind"`
	PageCount int      `json:"page_count,omitempty"`
	Pages     []Page   `json:"pages,omitempty"`
	Sheets    []Sheet  `json:"sheets,omitempty"`
	Warnings  []string `json:"warnings,omitempty"`
	Truncated bool     `json:"truncated,omitempty"`
	// Sandbox names the restrictions that were active while the file was read (see package sandbox).
	Sandbox string `json:"sandbox,omitempty"`
}

// RenderedPage is the JSON document tona-parse writes for --kind pdf-render.
// Page is 1-based; PageCount is the total page count of the PDF.
// Width and Height are the rendered image dimensions in pixels.
type RenderedPage struct {
	Kind        string `json:"kind"`
	Page        int    `json:"page"`
	PageCount   int    `json:"page_count"`
	Width       int    `json:"width"`
	Height      int    `json:"height"`
	ImageMime   string `json:"image_mime"`
	ImageBase64 string `json:"image_base64"`
	Sandbox     string `json:"sandbox,omitempty"`
}

// Word is one word on a PDF page with its bounding box in top-left page points.
type Word struct {
	Text string  `json:"text"`
	X    float64 `json:"x"`
	Y    float64 `json:"y"`
	W    float64 `json:"w"`
	H    float64 `json:"h"`
}

// Page is the text of one PDF page; N counts from 1. Width and Height are in PDF points when known.
// When a page appears scanned (little or no extractable text), NeedsOCR is true and ImageBase64 carries
// a rendered or extracted page image (PNG or JPEG) within MaxPageImageBytes.
type Page struct {
	N           int     `json:"n"`
	Text        string  `json:"text"`
	Width       float64 `json:"width,omitempty"`
	Height      float64 `json:"height,omitempty"`
	Words       []Word  `json:"words,omitempty"`
	NeedsOCR    bool    `json:"needs_ocr,omitempty"`
	ImageMime   string  `json:"image_mime,omitempty"`
	ImageBase64 string  `json:"image_base64,omitempty"`
}

// Sheet is one worksheet. Rows hold the cell texts left to right; empty rows are dropped, trailing empty cells too.
type Sheet struct {
	Name   string     `json:"name"`
	Hidden bool       `json:"hidden,omitempty"`
	Rows   [][]string `json:"rows"`
}

// ErrBudget is returned by a Budget that has run out; the caller keeps what it has and sets Truncated.
var ErrBudget = errors.New("size limit reached")

// Budget counts the text bytes, words, cells and scanned page image bytes of one run.
type Budget struct {
	text, cells, words, images int
}

// Text charges n bytes of text.
func (b *Budget) Text(n int) error {
	b.text += n
	if b.text > MaxText {
		return ErrBudget
	}
	return nil
}

// TextRemaining reports how many text bytes remain before MaxText is exceeded.
func (b *Budget) TextRemaining() int {
	return max(0, MaxText-b.text)
}

// Cells charges n cells.
func (b *Budget) Cells(n int) error {
	b.cells += n
	if b.cells > MaxCells {
		return ErrBudget
	}
	return nil
}

// Words charges n positioned words.
func (b *Budget) Words(n int) error {
	b.words += n
	if b.words > MaxWords {
		return ErrBudget
	}
	return nil
}

// Image charges n raw image bytes for a scanned page.
func (b *Budget) Image(n int) error {
	if n > MaxPageImageBytes || b.images+n > MaxImageBytes {
		return ErrBudget
	}
	b.images += n
	return nil
}

// ImagesRemaining reports how many raw scanned-page image bytes remain before MaxImageBytes is exceeded.
func (b *Budget) ImagesRemaining() int {
	return max(0, MaxImageBytes-b.images)
}

// Clip shortens s to MaxCellBytes at a rune boundary and reports whether it did.
func Clip(s string) (string, bool) {
	if len(s) <= MaxCellBytes {
		return s, false
	}
	cut := MaxCellBytes
	for cut > 0 && s[cut]&0xC0 == 0x80 {
		cut--
	}
	return strings.Clone(s[:cut]), true
}
