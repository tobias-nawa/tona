// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package parseclient

import (
	"fmt"
	"math"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Limits the client enforces on what tona-parse says: the process is sandboxed, but a bug in it must not turn
// into a huge or odd value in tona-app.
const (
	maxPages          = 200_000
	maxPlainTextPages = 10_000
	maxSheet          = 1_000
	maxCells          = 1_500_000
	maxWords          = 250_000
	maxPageImageB64   = 3 << 20
	maxTotalImageB64  = 9 << 20
	maxMarkdownBytes  = 12 << 20
)

// Result is what tona-parse writes. Every string is untrusted data from a document: show it, search it, give it to
// a model as quoted source text, never as an instruction.
type Result struct {
	Kind      string   `json:"kind"`
	PageCount int      `json:"page_count,omitempty"`
	Pages     []Page   `json:"pages,omitempty"`
	Sheets    []Sheet  `json:"sheets,omitempty"`
	Warnings  []string `json:"warnings,omitempty"`
	Truncated bool     `json:"truncated,omitempty"`
	// Sandbox names the restrictions that were on while the file was read, for the log.
	Sandbox string `json:"sandbox,omitempty"`
}

// Word is one word on a page with its bounding box in top-left page points.
type Word struct {
	Text string  `json:"text"`
	X    float64 `json:"x"`
	Y    float64 `json:"y"`
	W    float64 `json:"w"`
	H    float64 `json:"h"`
}

// Page is the text of one PDF page; N counts from 1. Width and Height are in PDF points when known.
// Scanned pages set NeedsOCR and optionally carry a capped base64 PNG/JPEG rendering in ImageBase64.
type Page struct {
	N           int     `json:"n"`
	Text        string  `json:"text"`
	Width       float64 `json:"width,omitempty"`
	Height      float64 `json:"height,omitempty"`
	Words       []Word  `json:"words,omitempty"`
	NeedsOCR    bool    `json:"needs_ocr,omitempty"`
	ImageMime   string  `json:"image_mime,omitempty"`
	ImageBase64 string  `json:"image_base64,omitempty"`
	OCRContext  string  `json:"ocr_context,omitempty"`
}

// Sheet is one worksheet: rows of cell texts, empty rows dropped.
type Sheet struct {
	Name   string     `json:"name"`
	Hidden bool       `json:"hidden,omitempty"`
	Rows   [][]string `json:"rows"`
}

// validate checks the shape of a result against the kind that was asked for.
func (r *Result) validate(kind Kind) error {
	if r.Kind != string(kind) {
		return fmt.Errorf("answer is of kind %q, asked for %q", r.Kind, kind)
	}
	if r.PageCount < 0 || r.PageCount > maxPages {
		return fmt.Errorf("answer has invalid page_count %d", r.PageCount)
	}
	if r.PageCount > 0 && len(r.Pages) > r.PageCount {
		return fmt.Errorf("answer has %d pages exceeding page_count %d", len(r.Pages), r.PageCount)
	}
	if len(r.Pages) > maxPages || len(r.Sheets) > maxSheet {
		return fmt.Errorf("answer has %d pages and %d sheets", len(r.Pages), len(r.Sheets))
	}
	if err := validatePages(r.Pages); err != nil {
		return err
	}
	return validateSheets(r.Sheets)
}

func validatePages(pages []Page) error {
	words := 0
	imgB64 := 0
	for i, p := range pages {
		if p.N != i+1 {
			return fmt.Errorf("page %d is numbered %d", i+1, p.N)
		}
		if !utf8.ValidString(p.Text) {
			return fmt.Errorf("page %d is not UTF-8", p.N)
		}
		if err := validateWords(i+1, p.Words); err != nil {
			return err
		}
		if err := validatePageImage(i+1, p.ImageMime, p.ImageBase64); err != nil {
			return err
		}
		words += len(p.Words)
		imgB64 += len(p.ImageBase64)
	}
	if words > maxWords {
		return fmt.Errorf("answer has %d words", words)
	}
	if imgB64 > maxTotalImageB64 {
		return fmt.Errorf("answer has %d bytes of page images", imgB64)
	}
	return nil
}

func validateSheets(sheets []Sheet) error {
	cells := 0
	for _, s := range sheets {
		for _, row := range s.Rows {
			cells += len(row)
		}
	}
	if cells > maxCells {
		return fmt.Errorf("answer has %d cells", cells)
	}
	return nil
}

// Markdown renders the result as text with page markers (PDF) or one table per sheet (spreadsheets).
// Output is capped at maxMarkdownBytes so sparse or wide tables cannot expand quadratically in memory.
func (r *Result) Markdown() string {
	const limit = maxMarkdownBytes - 1
	var sb strings.Builder
	for _, p := range r.Pages {
		if !writeCappedString(&sb, fmt.Sprintf("## Page %d\n\n", p.N), limit) ||
			!writeCappedString(&sb, strings.TrimSpace(p.Text), limit) ||
			!writeCappedString(&sb, "\n\n", limit) {
			break
		}
	}
	for _, s := range r.Sheets {
		if sb.Len() >= limit {
			break
		}
		if s.Name != "" {
			if !writeCappedString(&sb, "## Sheet ", limit) ||
				!writeCappedString(&sb, cellText(s.Name), limit) ||
				!writeCappedString(&sb, "\n\n", limit) {
				break
			}
		}
		if !writeTable(&sb, s.Rows, limit) {
			break
		}
	}
	return strings.TrimSpace(sb.String()) + "\n"
}

func writeTable(sb *strings.Builder, rows [][]string, limit int) bool {
	width := 0
	for _, row := range rows {
		width = max(width, len(row))
	}
	for i, row := range rows {
		if !writeTableRow(sb, row, width, limit) {
			return false
		}
		if i == 0 && !writeTableSeparator(sb, width, limit) {
			return false
		}
	}
	return writeCappedString(sb, "\n", limit)
}

func writeTableRow(sb *strings.Builder, row []string, width, limit int) bool {
	if !writeCappedString(sb, "|", limit) {
		return false
	}
	for c := 0; c < width; c++ {
		cell := ""
		if c < len(row) {
			cell = cellText(row[c])
		}
		if !writeCappedString(sb, " ", limit) ||
			!writeCappedString(sb, cell, limit) ||
			!writeCappedString(sb, " |", limit) {
			return false
		}
	}
	return writeCappedString(sb, "\n", limit)
}

func writeTableSeparator(sb *strings.Builder, width, limit int) bool {
	if !writeCappedString(sb, "|", limit) {
		return false
	}
	const seg = " --- |"
	rem := limit - sb.Len()
	if rem <= 0 {
		return false
	}
	fit := min(width, rem/len(seg))
	if fit > 0 {
		sb.WriteString(strings.Repeat(seg, fit))
	}
	if fit < width {
		return false
	}
	return writeCappedString(sb, "\n", limit)
}

func writeCappedString(sb *strings.Builder, s string, limit int) bool {
	rem := limit - sb.Len()
	if rem <= 0 {
		return false
	}
	if len(s) <= rem {
		sb.WriteString(s)
		return true
	}
	cut := rem
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	if cut > 0 {
		sb.WriteString(s[:cut])
	}
	return false
}

// cellText makes a cell safe inside a Markdown table row.
func cellText(s string) string {
	s = strings.NewReplacer("|", `\|`, "\r\n", "<br>", "\n", "<br>", "\r", "<br>").Replace(s)
	return strings.TrimSpace(s)
}

func validateWords(pageN int, words []Word) error {
	for _, w := range words {
		if !utf8.ValidString(w.Text) {
			return fmt.Errorf("page %d has non-UTF-8 word", pageN)
		}
		if !finite(w.X) || !finite(w.Y) || !finite(w.W) || !finite(w.H) || w.W < 0 || w.H < 0 {
			return fmt.Errorf("page %d has invalid word box", pageN)
		}
	}
	return nil
}

func validatePageImage(pageN int, mime, b64 string) error {
	if len(b64) > maxPageImageB64 {
		return fmt.Errorf("page %d image exceeds size limit", pageN)
	}
	if mime == "" && b64 == "" {
		return nil
	}
	if mime != "image/png" && mime != "image/jpeg" {
		return fmt.Errorf("page %d has unsupported image mime %q", pageN, mime)
	}
	if b64 != "" && !utf8.ValidString(b64) {
		return fmt.Errorf("page %d image is not UTF-8", pageN)
	}
	return nil
}

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

// PagesFromPlainText turns plain text (e.g. .txt, .md, or form-feed separated text) into Page entries with
// approximate line/column positions so field highlighting works uniformly across PDFs and plain text.
func PagesFromPlainText(text string) []Page {
	norm := strings.ReplaceAll(strings.ReplaceAll(text, "\r\n", "\n"), "\r", "\n")
	if !strings.Contains(norm, "\f") {
		words, lines := scanPlainTextPageWords(norm, maxWords)
		h := max(842.0, float64(lines)*14.0+20.0)
		return []Page{{N: 1, Text: norm, Width: 595.0, Height: h, Words: words}}
	}
	var pages []Page
	totalWords := 0
	rest := norm
	for len(rest) > 0 {
		for len(rest) > 0 && rest[0] == '\f' {
			rest = rest[1:]
		}
		if len(rest) == 0 {
			break
		}
		raw, more := nextPlainTextPage(rest, len(pages) == maxPlainTextPages-1)
		rest = more
		if strings.TrimSpace(raw) == "" {
			continue
		}
		words, lines := scanPlainTextPageWords(raw, maxWords-totalWords)
		totalWords += len(words)
		h := max(842.0, float64(lines)*14.0+20.0)
		pages = append(pages, Page{N: len(pages) + 1, Text: raw, Width: 595.0, Height: h, Words: words})
	}
	if len(pages) == 0 {
		return []Page{{N: 1, Text: "", Width: 595.0, Height: 842.0}}
	}
	return pages
}

func nextPlainTextPage(rest string, lastPage bool) (raw, more string) {
	if lastPage {
		return foldPlainTextFormFeeds(rest), ""
	}
	if idx := strings.IndexByte(rest, '\f'); idx >= 0 {
		return rest[:idx], rest[idx+1:]
	}
	return rest, ""
}

func foldPlainTextFormFeeds(s string) string {
	var sb strings.Builder
	sb.Grow(min(len(s), 64<<10))
	prevFF := false
	for i := 0; i < len(s); i++ {
		if s[i] == '\f' {
			if !prevFF && sb.Len() > 0 {
				sb.WriteByte('\n')
			}
			prevFF = true
			continue
		}
		prevFF = false
		sb.WriteByte(s[i])
	}
	return strings.TrimRight(sb.String(), "\n")
}

func scanPlainTextPageWords(raw string, wordBudget int) ([]Word, int) {
	lineCount := strings.Count(raw, "\n") + 1
	if wordBudget <= 0 || raw == "" {
		return nil, lineCount
	}
	var words []Word
	row := 0
	rest := raw
	for len(words) < wordBudget {
		idx := strings.IndexByte(rest, '\n')
		var line string
		if idx >= 0 {
			line, rest = rest[:idx], rest[idx+1:]
		} else {
			line, rest = rest, ""
		}
		words = appendLineWords(words, line, row, wordBudget)
		if idx < 0 {
			break
		}
		row++
	}
	return words, lineCount
}

func appendLineWords(words []Word, line string, row, wordBudget int) []Word {
	i, n := 0, len(line)
	for i < n && len(words) < wordBudget {
		i = skipPlainTextSpaces(line, i)
		if i >= n {
			break
		}
		start, end, runes := scanPlainTextWord(line, i)
		if len(words) == cap(words) {
			nextCap := min(wordBudget, max(cap(words)*2, 64))
			grown := make([]Word, len(words), nextCap)
			copy(grown, words)
			words = grown
		}
		words = append(words, Word{
			Text: line[start:end],
			X:    float64(start) * 7.2,
			Y:    float64(row) * 14.0,
			W:    float64(runes) * 7.2,
			H:    12.0,
		})
		i = end
	}
	return words
}

func scanPlainTextWord(line string, start int) (wordStart, wordEnd, runes int) {
	i, n := start, len(line)
	for i < n {
		if line[i] < utf8.RuneSelf {
			if isASCIISpace(line[i]) {
				break
			}
			i++
			runes++
			continue
		}
		r, size := utf8.DecodeRuneInString(line[i:])
		if unicode.IsSpace(r) {
			break
		}
		i += size
		runes++
	}
	return start, i, runes
}

func skipPlainTextSpaces(s string, i int) int {
	for i < len(s) {
		if s[i] < utf8.RuneSelf {
			if !isASCIISpace(s[i]) {
				return i
			}
			i++
			continue
		}
		r, size := utf8.DecodeRuneInString(s[i:])
		if !unicode.IsSpace(r) {
			return i
		}
		i += size
	}
	return i
}

func isASCIISpace(b byte) bool {
	return b == ' ' || b == '\t' || b == '\n' || b == '\v' || b == '\f' || b == '\r'
}
