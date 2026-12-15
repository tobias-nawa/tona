// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package doc holds what tona-parse writes: the result, its limits and the budget that enforces them.
package doc

import (
	"errors"
	"math"
	"strconv"
	"strings"
	"unicode/utf8"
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
	// MaxWordTextBytes caps one positioned PDF word in UTF-8 bytes.
	MaxWordTextBytes = 512
	// MaxCellBytes cuts one cell or one page; a longer text is shortened and the result is marked truncated.
	MaxCellBytes = 32 << 10
	// MaxPageWordBytes caps total positioned word text bytes extracted from one PDF page.
	MaxPageWordBytes = MaxCellBytes
	// MaxWordBytes caps serialized JSON bytes of all positioned words across one PDF result so
	// MaxText (12 MiB) plus word JSON stays safely below the 16 MiB client output cap.
	MaxWordBytes = 2 << 20
	// MinWordJSONBytes is the smallest serialized JSON footprint of one Word array entry:
	// `{"text":"a","x":0,"y":0,"w":0,"h":0},` (37 bytes).
	MinWordJSONBytes = 37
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

// Budget counts the text bytes, words, word JSON bytes, cells and scanned page image bytes of one run.
type Budget struct {
	text, cells, words, wordBytes, images int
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

// Words charges count positioned words and bytes of serialized word JSON.
func (b *Budget) Words(count, bytes int) error {
	if count < 0 || bytes < 0 || count > MaxWords-b.words || bytes > MaxWordBytes-b.wordBytes {
		return ErrBudget
	}
	b.words += count
	b.wordBytes += bytes
	return nil
}

// WordsRemaining reports how many positioned words remain before MaxWords is exceeded.
func (b *Budget) WordsRemaining() int {
	return max(0, MaxWords-b.words)
}

// WordBytesRemaining reports how many serialized word JSON bytes remain before MaxWordBytes is exceeded.
func (b *Budget) WordBytesRemaining() int {
	return max(0, MaxWordBytes-b.wordBytes)
}

// WordJSONBytes returns an upper bound on the JSON-encoded size of w in a JSON array,
// including its trailing comma separator and HTML/control string escapes.
func WordJSONBytes(w Word) int {
	// `{"text":"","x":,"y":,"w":,"h":},` is 32 bytes of fixed framing.
	const framing = 32
	return framing + jsonEscapedLen(w.Text) +
		jsonFloatLen(w.X) + jsonFloatLen(w.Y) + jsonFloatLen(w.W) + jsonFloatLen(w.H)
}

func jsonEscapedLen(s string) int {
	n := 0
	for i := 0; i < len(s); {
		if b := s[i]; b < utf8.RuneSelf {
			n += jsonASCIIByteLen(b)
			i++
			continue
		}
		r, size := utf8.DecodeRuneInString(s[i:])
		switch {
		case r == utf8.RuneError && size == 1:
			n += 3
		case r == '\u2028' || r == '\u2029':
			n += 6
		default:
			n += size
		}
		i += size
	}
	return n
}

func jsonASCIIByteLen(b byte) int {
	switch b {
	case '"', '\\', '\n', '\r', '\t':
		return 2
	case '<', '>', '&':
		return 6
	default:
		if b < 0x20 {
			return 6
		}
		return 1
	}
}

func jsonFloatLen(v float64) int {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 4
	}
	var buf [32]byte
	abs := math.Abs(v)
	fmtByte := byte('f')
	if abs != 0 && (abs < 1e-6 || abs >= 1e21) {
		fmtByte = 'e'
	}
	return len(strconv.AppendFloat(buf[:0], v, fmtByte, -1, 64))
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
