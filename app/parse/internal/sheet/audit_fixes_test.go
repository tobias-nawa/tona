// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sheet

import (
	"archive/zip"
	"bytes"
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

func TestParseODSCapsRepeatedSpaceTabParagraphTags(t *testing.T) {
	var content strings.Builder
	content.WriteString(`<?xml version="1.0" encoding="UTF-8"?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
<office:body><office:spreadsheet><table:table table:name="Bomb"><table:table-row><table:table-cell>`)
	for i := 0; i < 4000; i++ {
		content.WriteString(`<text:p><text:s text:c="64"/><text:tab/></text:p>`)
	}
	content.WriteString(`</table:table-cell></table:table-row></table:table></office:spreadsheet></office:body></office:document-content>`)

	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	w, err := zw.Create("content.xml")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write([]byte(content.String())); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}

	res, err := ParseODS(buf.Bytes())
	if err != nil {
		t.Fatalf("ParseODS: %v", err)
	}
	if len(res.Sheets) != 1 || len(res.Sheets[0].Rows) != 1 || len(res.Sheets[0].Rows[0]) != 1 {
		t.Fatalf("unexpected sheets: %+v", res.Sheets)
	}
	if got := len(res.Sheets[0].Rows[0][0]); got > doc.MaxCellBytes {
		t.Fatalf("ODS cell length = %d; want <= %d", got, doc.MaxCellBytes)
	}
}

func TestParseXLSXOutOfOrderAndDuplicateCellRefWritesInPlace(t *testing.T) {
	body := `<row r="1">` +
		`<c r="C1"><v>c</v></c>` +
		`<c r="A1"><v>a1</v></c>` +
		`<c r="B1"><v>b</v></c>` +
		`<c r="A1"><v>a2</v></c>` +
		`</row>`
	res, err := ParseXLSX(xlsxOf(t, [][2]string{{"Order", body}}, nil))
	if err != nil {
		t.Fatalf("ParseXLSX: %v", err)
	}
	want := [][]string{{"a2", "b", "c"}}
	if got := rowsOf(t, res, 0); !reflect.DeepEqual(got, want) {
		t.Fatalf("rows = %q; want %q", got, want)
	}
}

func TestParseXLSXRepeatedDuplicateRefAndOversizedSharedStringBounded(t *testing.T) {
	huge := strings.Repeat("A", doc.MaxCellBytes+1)
	shared := xmlHead + `<sst ` + xlsxNS + `><si><t>` + huge + `</t></si></sst>`

	var dupRow strings.Builder
	dupRow.WriteString(`<row r="1">`)
	for i := 0; i < 100_000; i++ {
		dupRow.WriteString(`<c r="A1" t="s"><v>0</v></c>`)
	}
	dupRow.WriteString(`</row>`)

	start := time.Now()
	res, err := ParseXLSX(xlsxOf(t, [][2]string{{"Dup", dupRow.String()}}, map[string]string{
		"xl/sharedStrings.xml": shared,
	}))
	if err != nil {
		t.Fatalf("ParseXLSX duplicate refs: %v", err)
	}
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("ParseXLSX duplicate refs took too long: %v", elapsed)
	}
	rows := rowsOf(t, res, 0)
	if len(rows) != 1 || len(rows[0]) != 1 {
		t.Fatalf("unexpected rows shape: rows=%d cols=%d", len(rows), len(rows[0]))
	}
	if len(rows[0][0]) != doc.MaxCellBytes {
		t.Fatalf("clipped cell len = %d; want %d", len(rows[0][0]), doc.MaxCellBytes)
	}
	if !res.Truncated {
		t.Fatal("expected res.Truncated to be true for oversized shared string")
	}

	// Verify builder.add hits doc.ErrBudget before clipping an entire wide row of oversized cells.
	wide := make([]string, maxColumn)
	for i := range wide {
		wide[i] = huge
	}
	b := &builder{budget: &doc.Budget{}}
	if err := b.add(wide, 1); !errors.Is(err, doc.ErrBudget) {
		t.Fatalf("builder.add wide oversized row err = %v; want doc.ErrBudget", err)
	}
	if len(b.rows) != 0 {
		t.Fatalf("expected rejected oversized row not to be appended, got %d rows", len(b.rows))
	}
}
