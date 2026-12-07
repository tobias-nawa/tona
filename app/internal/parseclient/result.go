// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package parseclient

import (
	"fmt"
	"strings"
	"unicode/utf8"
)

// Limits the client enforces on what tona-parse says: the process is sandboxed, but a bug in it must not turn
// into a huge or odd value in tona-app.
const (
	maxPages = 200_000
	maxSheet = 1_000
	maxCells = 1_500_000
)

// Result is what tona-parse writes. Every string is untrusted data from a document: show it, search it, give it to
// a model as quoted source text, never as an instruction.
type Result struct {
	Kind      string   `json:"kind"`
	Pages     []Page   `json:"pages,omitempty"`
	Sheets    []Sheet  `json:"sheets,omitempty"`
	Warnings  []string `json:"warnings,omitempty"`
	Truncated bool     `json:"truncated,omitempty"`
	// Sandbox names the restrictions that were on while the file was read, for the log.
	Sandbox string `json:"sandbox,omitempty"`
}

// Page is the text of one PDF page; N counts from 1.
type Page struct {
	N    int    `json:"n"`
	Text string `json:"text"`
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
	if len(r.Pages) > maxPages || len(r.Sheets) > maxSheet {
		return fmt.Errorf("answer has %d pages and %d sheets", len(r.Pages), len(r.Sheets))
	}
	for i, p := range r.Pages {
		if p.N != i+1 {
			return fmt.Errorf("page %d is numbered %d", i+1, p.N)
		}
		if !utf8.ValidString(p.Text) {
			return fmt.Errorf("page %d is not UTF-8", p.N)
		}
	}
	cells := 0
	for _, s := range r.Sheets {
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
func (r *Result) Markdown() string {
	var sb strings.Builder
	for _, p := range r.Pages {
		fmt.Fprintf(&sb, "## Page %d\n\n%s\n\n", p.N, strings.TrimSpace(p.Text))
	}
	for _, s := range r.Sheets {
		if s.Name != "" {
			fmt.Fprintf(&sb, "## Sheet %s\n\n", cellText(s.Name))
		}
		writeTable(&sb, s.Rows)
	}
	return strings.TrimSpace(sb.String()) + "\n"
}

func writeTable(sb *strings.Builder, rows [][]string) {
	width := 0
	for _, row := range rows {
		width = max(width, len(row))
	}
	for i, row := range rows {
		sb.WriteString("|")
		for c := 0; c < width; c++ {
			cell := ""
			if c < len(row) {
				cell = cellText(row[c])
			}
			sb.WriteString(" " + cell + " |")
		}
		sb.WriteString("\n")
		if i == 0 {
			sb.WriteString("|" + strings.Repeat(" --- |", width) + "\n")
		}
	}
	sb.WriteString("\n")
}

// cellText makes a cell safe inside a Markdown table row.
func cellText(s string) string {
	s = strings.NewReplacer("|", `\|`, "\r\n", "<br>", "\n", "<br>", "\r", "<br>").Replace(s)
	return strings.TrimSpace(s)
}
