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

	"github.com/tobias-nawa/tona/app/internal/extract"
)

const (
	maxSheets        = 64
	maxRows          = 50000
	maxCols          = 128
	maxEntryBytes    = 32 << 20
	maxSharedStrings = 200000
	maxCellRunes     = 2000
)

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
	switch ext {
	case ".csv", ".tsv":
		rows, err := parseCSV(data, ext == ".tsv")
		if err != nil {
			return nil, err
		}
		name := strings.TrimSuffix(base, filepath.Ext(base))
		if name == "" {
			name = "Sheet1"
		}
		return &Workbook{File: base, Sheets: []Sheet{sheetFromRows(name, rows)}}, nil
	case ".xlsx", ".xlsm":
		sheets, err := parseXLSX(data)
		if err != nil {
			return nil, err
		}
		return &Workbook{File: base, Sheets: sheets}, nil
	case ".ods":
		rawSheets, err := extract.ExtractODSSheets(data)
		if err != nil {
			return nil, err
		}
		sheets := make([]Sheet, 0, len(rawSheets))
		for _, rs := range rawSheets {
			sheets = append(sheets, sheetFromRows(rs.Name, rs.Rows))
		}
		return &Workbook{File: base, Sheets: sheets}, nil
	default:
		return nil, fmt.Errorf("unsupported spreadsheet format %q", ext)
	}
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
	var sb strings.Builder
	for _, s := range w.Sheets {
		if len(s.Headers) == 0 {
			continue
		}
		fmt.Fprintf(&sb, "## Sheet %s\n\n", mdCell(s.Name))
		writeMDTable(&sb, s.Headers, s.Rows, maxDataRows)
	}
	return strings.TrimSpace(sb.String()) + "\n"
}

func writeMDTable(sb *strings.Builder, headers []string, rows [][]string, limit int) {
	sb.WriteString("|")
	for _, h := range headers {
		sb.WriteString(" " + mdCell(h) + " |")
	}
	sb.WriteString("\n|" + strings.Repeat(" --- |", len(headers)) + "\n")
	n := min(len(rows), limit)
	for i := 0; i < n; i++ {
		sb.WriteString("|")
		for c := 0; c < len(headers); c++ {
			val := ""
			if c < len(rows[i]) {
				val = mdCell(rows[i][c])
			}
			sb.WriteString(" " + val + " |")
		}
		sb.WriteString("\n")
	}
	if len(rows) > n {
		fmt.Fprintf(sb, "\n_%d more rows in original file._\n", len(rows)-n)
	}
	sb.WriteString("\n")
}

func mdCell(s string) string {
	return strings.TrimSpace(strings.NewReplacer("|", `\|`, "\r\n", " ", "\n", " ", "\r", " ").Replace(s))
}

func sheetFromRows(name string, rows [][]string) Sheet {
	if len(rows) == 0 {
		return Sheet{Name: name}
	}
	width := len(rows[0])
	for _, r := range rows[1:] {
		if len(r) > width {
			width = len(r)
		}
	}
	headers := make([]string, width)
	for i := 0; i < width; i++ {
		if i < len(rows[0]) && strings.TrimSpace(rows[0][i]) != "" {
			headers[i] = strings.TrimSpace(rows[0][i])
		} else {
			headers[i] = fmt.Sprintf("Column %d", i+1)
		}
	}
	dataRows := make([][]string, 0, max(0, len(rows)-1))
	for _, r := range rows[1:] {
		padded := make([]string, width)
		for i := 0; i < width && i < len(r); i++ {
			padded[i] = strings.TrimSpace(r[i])
		}
		dataRows = append(dataRows, padded)
	}
	return Sheet{Name: name, Headers: headers, Rows: dataRows}
}

func parseCSV(data []byte, forceTab bool) ([][]string, error) {
	clean := bytes.TrimPrefix(data, []byte{0xef, 0xbb, 0xbf})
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
	var out [][]string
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
		if len(rec) > maxCols {
			rec = rec[:maxCols]
		}
		out = append(out, rec)
		if len(out) >= maxRows {
			break
		}
	}
	return out, nil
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
