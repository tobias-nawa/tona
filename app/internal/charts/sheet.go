// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package charts reads spreadsheets (.xlsx, .csv, .tsv), computes chart values deterministically with exact
// rational arithmetic, and renders clean SVG and PNG charts using only the Go standard library.
package charts

import (
	"bytes"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/extract"
)

const (
	maxSheets        = 64
	maxRows          = 50000
	maxCols          = 128
	maxSharedStrings = 200000
	maxCellRunes     = 2000
	maxWorkbookCells = 250_000
	maxWorkbookBytes = 16 << 20
	maxMarkdownBytes = 4 << 20
)

type workbookBudget struct {
	cells int
	bytes int
}

func (b *workbookBudget) remaining() (int, int) {
	if b == nil {
		return maxWorkbookCells, maxWorkbookBytes
	}
	return max(0, maxWorkbookCells-b.cells), max(0, maxWorkbookBytes-b.bytes)
}

func (b *workbookBudget) exhausted() bool {
	return b != nil && (b.cells >= maxWorkbookCells || b.bytes >= maxWorkbookBytes)
}

func (b *workbookBudget) tryAdd(cells, nbytes int) bool {
	if b == nil {
		return true
	}
	if cells < 0 || nbytes < 0 || b.cells+cells > maxWorkbookCells || b.bytes+nbytes > maxWorkbookBytes {
		return false
	}
	b.cells += cells
	b.bytes += nbytes
	return true
}

// Workbook holds every parsed worksheet of a spreadsheet file.
type Workbook struct {
	File   string
	Sheets []Sheet
}

// Sheet is one worksheet: header row plus data rows.
type Sheet struct {
	Name    string
	Headers []string
	Rows    [][]string
}

// IsSpreadsheet reports whether filename has a supported spreadsheet extension.
func IsSpreadsheet(filename string) bool {
	switch strings.ToLower(filepath.Ext(filename)) {
	case ".xlsx", ".xlsm", ".ods", ".csv", ".tsv":
		return true
	default:
		return false
	}
}

// ParseWorkbook parses an .xlsx, .xlsm, .ods, .csv, or .tsv file into worksheets using only the Go standard library.
func ParseWorkbook(filename string, data []byte) (*Workbook, error) {
	if len(data) == 0 {
		return nil, errors.New("spreadsheet is empty")
	}
	base := filepath.Base(strings.TrimSpace(filename))
	ext := strings.ToLower(filepath.Ext(base))
	budget := &workbookBudget{}
	switch ext {
	case ".csv", ".tsv":
		rows, err := parseCSV(data, ext == ".tsv", budget)
		if err != nil {
			return nil, err
		}
		name := strings.TrimSuffix(base, filepath.Ext(base))
		if name == "" {
			name = "Sheet1"
		}
		return &Workbook{File: base, Sheets: []Sheet{sheetFromRows(name, rows, budget)}}, nil
	case ".xlsx", ".xlsm":
		sheets, err := parseXLSX(data, budget)
		if err != nil {
			return nil, err
		}
		return &Workbook{File: base, Sheets: sheets}, nil
	case ".ods":
		sheets, err := parseODS(data, budget)
		if err != nil {
			return nil, err
		}
		return &Workbook{File: base, Sheets: sheets}, nil
	default:
		return nil, fmt.Errorf("unsupported spreadsheet format %q", ext)
	}
}

func parseODS(data []byte, budget *workbookBudget) ([]Sheet, error) {
	rawSheets, err := extract.ExtractODSSheets(data)
	if err != nil {
		return nil, err
	}
	sheets := make([]Sheet, 0, min(len(rawSheets), maxSheets))
	for _, rs := range rawSheets {
		if len(sheets) >= maxSheets || budget.exhausted() {
			break
		}
		sh := sheetFromRows(rs.Name, rs.Rows, budget)
		if len(rs.Rows) > 0 && len(sh.Headers) == 0 && len(sheets) > 0 {
			break
		}
		sheets = append(sheets, sh)
	}
	return sheets, nil
}

// SheetByName finds a worksheet by name (case-insensitive); an empty name returns the first sheet.
func (w *Workbook) SheetByName(name string) (*Sheet, error) {
	if w == nil || len(w.Sheets) == 0 {
		return nil, errors.New("workbook has no sheets")
	}
	want := strings.TrimSpace(name)
	if want == "" {
		return &w.Sheets[0], nil
	}
	for i := range w.Sheets {
		if strings.EqualFold(strings.TrimSpace(w.Sheets[i].Name), want) {
			return &w.Sheets[i], nil
		}
	}
	names := make([]string, len(w.Sheets))
	for i, s := range w.Sheets {
		names[i] = s.Name
	}
	return nil, fmt.Errorf("sheet %q not found; available sheets: %s", want, strings.Join(names, ", "))
}

// Summary returns a compact schema and sample preview of every sheet for model context.
func (w *Workbook) Summary(maxSample int) string {
	if w == nil || len(w.Sheets) == 0 {
		return "Empty workbook."
	}
	if maxSample <= 0 {
		maxSample = 3
	}
	var sb strings.Builder
	for _, s := range w.Sheets {
		fmt.Fprintf(&sb, "Sheet %q (%d rows): columns [%s]\n", s.Name, len(s.Rows), strings.Join(s.Headers, ", "))
		limit := min(len(s.Rows), maxSample)
		for i := 0; i < limit; i++ {
			fmt.Fprintf(&sb, "  row %d: %s\n", i+1, strings.Join(s.Rows[i], " | "))
		}
	}
	return strings.TrimSpace(sb.String())
}

// Markdown renders each sheet as a Markdown table, capped to maxDataRows per sheet for Sources display and search.
func (w *Workbook) Markdown(maxDataRows int) string {
	if w == nil || len(w.Sheets) == 0 {
		return ""
	}
	if maxDataRows <= 0 {
		maxDataRows = 500
	}
	// Reserve one byte for the trailing newline so output never exceeds maxMarkdownBytes.
	b := &boundedBuilder{limit: maxMarkdownBytes - 1}
	for _, s := range w.Sheets {
		if b.full() {
			break
		}
		if len(s.Headers) == 0 {
			continue
		}
		if !b.write("## Sheet " + mdCell(s.Name) + "\n\n") {
			break
		}
		if !writeMDTable(b, s.Headers, s.Rows, maxDataRows) {
			break
		}
	}
	return strings.TrimSpace(b.sb.String()) + "\n"
}

type boundedBuilder struct {
	sb    strings.Builder
	limit int
}

func (b *boundedBuilder) full() bool {
	return b.sb.Len() >= b.limit
}

func (b *boundedBuilder) write(s string) bool {
	rem := b.limit - b.sb.Len()
	if rem <= 0 {
		return false
	}
	if len(s) <= rem {
		b.sb.WriteString(s)
		return true
	}
	cut := clipUTF8Index(s, rem)
	if cut > 0 {
		b.sb.WriteString(s[:cut])
	}
	return false
}

func clipUTF8Index(s string, limit int) int {
	if limit <= 0 {
		return 0
	}
	if len(s) <= limit {
		return len(s)
	}
	cut := limit
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return cut
}

func writeMDTable(b *boundedBuilder, headers []string, rows [][]string, limit int) bool {
	if !b.write("|") {
		return false
	}
	for _, h := range headers {
		if !b.write(" " + mdCell(h) + " |") {
			return false
		}
	}
	if !b.write("\n|" + strings.Repeat(" --- |", len(headers)) + "\n") {
		return false
	}
	n := min(len(rows), limit)
	for i := 0; i < n; i++ {
		if !writeMDRow(b, headers, rows[i]) {
			return false
		}
	}
	if len(rows) > n {
		if !b.write(fmt.Sprintf("\n_%d more rows in original file._\n", len(rows)-n)) {
			return false
		}
	}
	return b.write("\n")
}

func writeMDRow(b *boundedBuilder, headers, row []string) bool {
	if !b.write("|") {
		return false
	}
	for c := 0; c < len(headers); c++ {
		val := ""
		if c < len(row) {
			val = mdCell(row[c])
		}
		if !b.write(" " + val + " |") {
			return false
		}
	}
	return b.write("\n")
}

func mdCell(s string) string {
	s = strings.ToValidUTF8(s, "")
	return strings.TrimSpace(strings.NewReplacer("|", `\|`, "\r\n", " ", "\n", " ", "\r", " ").Replace(s))
}

func sheetFromRows(name string, rows [][]string, budget *workbookBudget) Sheet {
	if len(rows) == 0 || budget.exhausted() {
		return Sheet{Name: name}
	}
	width := sheetWidth(rows)
	if width == 0 {
		return Sheet{Name: name}
	}
	headers, hdrBytes := buildHeaders(rows[0], width)
	if !budget.tryAdd(width, hdrBytes) {
		return Sheet{Name: name}
	}
	dataRows := make([][]string, 0, min(max(0, len(rows)-1), maxRows))
	for _, r := range rows[1:] {
		if len(dataRows) >= maxRows {
			break
		}
		padded, rowBytes := padRow(r, width)
		if !budget.tryAdd(width, rowBytes) {
			break
		}
		dataRows = append(dataRows, padded)
	}
	return Sheet{Name: name, Headers: headers, Rows: dataRows}
}

func sheetWidth(rows [][]string) int {
	width := 0
	for _, r := range rows {
		if len(r) > width {
			width = len(r)
		}
		if width >= maxCols {
			return maxCols
		}
	}
	return width
}

func buildHeaders(row []string, width int) ([]string, int) {
	headers := make([]string, width)
	totalBytes := 0
	for i := 0; i < width; i++ {
		if i < len(row) {
			if h := trimCell(row[i]); h != "" {
				headers[i] = h
				totalBytes += len(h)
				continue
			}
		}
		headers[i] = fmt.Sprintf("Column %d", i+1)
		totalBytes += len(headers[i])
	}
	return headers, totalBytes
}

func padRow(row []string, width int) ([]string, int) {
	padded := make([]string, width)
	totalBytes := 0
	limit := min(width, len(row))
	for i := 0; i < limit; i++ {
		cell := trimCell(row[i])
		padded[i] = cell
		totalBytes += len(cell)
	}
	return padded, totalBytes
}

func rowStringBytes(row []string) int {
	total := 0
	for _, cell := range row {
		total += len(cell)
	}
	return total
}

func parseCSV(data []byte, forceTab bool, budget *workbookBudget) ([][]string, error) {
	clean := []byte(extract.DecodeTextBytes(data))
	sep := ','
	if forceTab {
		sep = '\t'
	} else {
		sep = detectDelimiter(clean)
	}
	r := csv.NewReader(bytes.NewReader(clean))
	r.Comma = sep
	r.FieldsPerRecord = -1
	r.LazyQuotes = true
	remCells, remBytes := budget.remaining()
	var out [][]string
	maxWidth, usedBytes := 0, 0
	for {
		rec, err := r.Read()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("read csv: %w", err)
		}
		if emptyRow(rec) {
			continue
		}
		rec, rowBytes := trimCSVRow(rec)
		nextWidth := max(maxWidth, len(rec))
		if (len(out)+1)*nextWidth > remCells || usedBytes+rowBytes > remBytes {
			break
		}
		out = append(out, rec)
		maxWidth = nextWidth
		usedBytes += rowBytes
		if len(out) >= maxRows {
			break
		}
	}
	return out, nil
}

func trimCSVRow(rec []string) ([]string, int) {
	if len(rec) > maxCols {
		rec = rec[:maxCols]
	}
	rowBytes := 0
	for i, c := range rec {
		trimmed := trimCell(c)
		rec[i] = trimmed
		rowBytes += len(trimmed)
	}
	return rec, rowBytes
}

func detectDelimiter(data []byte) rune {
	line := string(data)
	if idx := strings.IndexAny(line, "\r\n"); idx >= 0 {
		line = line[:idx]
	}
	var commas, semis, tabs int
	inQuote := false
	for _, r := range line {
		switch {
		case r == '"':
			inQuote = !inQuote
		case !inQuote && r == ',':
			commas++
		case !inQuote && r == ';':
			semis++
		case !inQuote && r == '\t':
			tabs++
		}
	}
	if tabs > commas && tabs > semis {
		return '\t'
	}
	if semis > commas {
		return ';'
	}
	return ','
}

func trimCell(s string) string {
	s = strings.TrimSpace(strings.ToValidUTF8(s, ""))
	if r := []rune(s); len(r) > maxCellRunes {
		return string(r[:maxCellRunes])
	}
	return s
}

func emptyRow(rec []string) bool {
	for _, c := range rec {
		if strings.TrimSpace(c) != "" {
			return false
		}
	}
	return true
}
