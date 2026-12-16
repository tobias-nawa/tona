// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package charts

import (
	"archive/zip"
	"bytes"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/extract"
)

func TestChartsXLSXRejectsZipBombAndExcessiveEntries(t *testing.T) {
	var bombBuf bytes.Buffer
	zw := zip.NewWriter(&bombBuf)
	writeZipEntry(t, zw, "xl/worksheets/sheet1.xml",
		`<worksheet><sheetData><row><c r="A1" t="inlineStr"><is><t>`+
			strings.Repeat("A", 12<<20)+`</t></is></c></row></sheetData></worksheet>`)
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := ParseWorkbook("bomb.xlsx", bombBuf.Bytes()); !errors.Is(err, extract.ErrZipBomb) {
		t.Fatalf("expected ErrZipBomb for high-ratio xlsx, got %v", err)
	}

	var manyBuf bytes.Buffer
	zwMany := zip.NewWriter(&manyBuf)
	for i := 0; i < 10001; i++ {
		if _, err := zwMany.Create(fmt.Sprintf("e/%d", i)); err != nil {
			t.Fatal(err)
		}
	}
	if err := zwMany.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := ParseWorkbook("many.xlsx", manyBuf.Bytes()); !errors.Is(err, extract.ErrZipBomb) {
		t.Fatalf("expected ErrZipBomb for excessive entries, got %v", err)
	}
}

func TestChartsXLSXRejectsDeeplyNestedXML(t *testing.T) {
	const depth = 1000
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	writeZipEntry(t, zw, "xl/worksheets/sheet1.xml",
		`<worksheet><sheetData><row>`+
			strings.Repeat("<a>", depth)+"x"+strings.Repeat("</a>", depth)+
			`</row></sheetData></worksheet>`)
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := ParseWorkbook("deep.xlsx", buf.Bytes()); !errors.Is(err, extract.ErrXMLDepth) {
		t.Fatalf("expected ErrXMLDepth for 1000-level XML, got %v", err)
	}
}

func TestChartsXLSXClipsUTF8OnBoundary(t *testing.T) {
	var small strings.Builder
	writeCapped(&small, []byte("😀"), 3)
	if small.Len() != 0 {
		t.Fatalf("single multi-byte rune exceeding remaining budget wrote %d bytes; want 0", small.Len())
	}

	euroPrefix := strings.Repeat("a", maxXLSXCellBytes-1)
	emojiPrefix := strings.Repeat("b", maxXLSXCellBytes-2)
	cases := []struct {
		name  string
		input string
		want  string
	}{
		{name: "3-byte euro", input: euroPrefix + "€tail", want: euroPrefix},
		{name: "4-byte emoji", input: emojiPrefix + "😀tail", want: emojiPrefix},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var sb strings.Builder
			writeCapped(&sb, []byte(tc.input), maxXLSXCellBytes)
			out := sb.String()
			if len(out) > maxXLSXCellBytes || !utf8.ValidString(out) || strings.ContainsRune(out, '\uFFFD') {
				t.Fatalf("writeCapped invalid UTF-8 len=%d valid=%v", len(out), utf8.ValidString(out))
			}
			if out != tc.want {
				t.Fatalf("writeCapped len=%d; want %d", len(out), len(tc.want))
			}
		})
	}

	// Verify multi-chunk CharData stops when the next multi-byte rune does not fit.
	var streamed strings.Builder
	streamPrefix := strings.Repeat("c", maxXLSXCellBytes-2)
	writeCapped(&streamed, []byte(streamPrefix), maxXLSXCellBytes)
	writeCapped(&streamed, []byte("€"), maxXLSXCellBytes)
	if out := streamed.String(); !utf8.ValidString(out) || strings.ContainsRune(out, '\uFFFD') || out != streamPrefix {
		t.Fatalf("streamed writeCapped len=%d valid=%v; want %d", len(out), utf8.ValidString(out), len(streamPrefix))
	}
}

func TestChartsXLSXBoundsPerRowCellsAndDuplicateRefs(t *testing.T) {
	var sheetXML strings.Builder
	sheetXML.WriteString(`<worksheet><sheetData><row>`)
	sheetXML.WriteString(`<c r="A1"><v>first</v></c><c r="B1"><v>second</v></c><c><v>third</v></c>`)
	for i := 0; i < 100_000; i++ {
		sheetXML.WriteString(`<c/>`)
	}
	for i := 0; i < 10_000; i++ {
		sheetXML.WriteString(`<c r="A1"><v>final</v></c>`)
	}
	sheetXML.WriteString(`</row></sheetData></worksheet>`)

	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	writeZipEntry(t, zw, "xl/worksheets/sheet1.xml", sheetXML.String())
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}

	start := time.Now()
	wb, err := ParseWorkbook("wide.xlsx", buf.Bytes())
	if err != nil {
		t.Fatalf("ParseWorkbook failed: %v", err)
	}
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("ParseWorkbook took too long: %v", elapsed)
	}
	if len(wb.Sheets) != 1 {
		t.Fatalf("got %d sheets, want 1", len(wb.Sheets))
	}
	hdr := wb.Sheets[0].Headers
	if len(hdr) > maxCols {
		t.Fatalf("len(Headers) = %d; want <= %d", len(hdr), maxCols)
	}
	if len(hdr) < 3 || hdr[0] != "final" || hdr[1] != "second" || hdr[2] != "third" {
		t.Fatalf("unexpected headers prefix: %q", hdr[:min(len(hdr), 5)])
	}
}

func TestParseWorkbookDeduplicatesSheetTargetsAndCapsPaddedCells(t *testing.T) {
	var wbSheets strings.Builder
	for i := 1; i <= 50; i++ {
		fmt.Fprintf(&wbSheets, `<sheet name="Dup%d" sheetId="%d" r:id="rId1"/>`, i, i)
	}
	var sheetXML strings.Builder
	sheetXML.WriteString(`<worksheet><sheetData><row r="1"><c r="DX1"><v>wide</v></c></row>`)
	for i := 2; i <= 10_001; i++ {
		fmt.Fprintf(&sheetXML, `<row r="%d"><c r="A%d"><v>v</v></c></row>`, i, i)
	}
	sheetXML.WriteString(`</sheetData></worksheet>`)

	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	writeZipEntry(t, zw, "xl/workbook.xml",
		`<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" `+
			`xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">`+
			`<sheets>`+wbSheets.String()+`</sheets></workbook>`)
	writeZipEntry(t, zw, "xl/_rels/workbook.xml.rels",
		`<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">`+
			`<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>`)
	writeZipEntry(t, zw, "xl/worksheets/sheet1.xml", sheetXML.String())
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}

	wb, err := ParseWorkbook("dup-wide.xlsx", buf.Bytes())
	if err != nil {
		t.Fatalf("ParseWorkbook failed: %v", err)
	}
	if len(wb.Sheets) != 1 {
		t.Fatalf("got %d sheets, want 1 after target deduplication", len(wb.Sheets))
	}
	sh := wb.Sheets[0]
	if len(sh.Headers) != maxCols {
		t.Fatalf("got width %d, want %d", len(sh.Headers), maxCols)
	}
	totalPadded := len(sh.Headers) + len(sh.Rows)*len(sh.Headers)
	if totalPadded > maxWorkbookCells {
		t.Fatalf("total padded cells = %d; want <= %d", totalPadded, maxWorkbookCells)
	}
	if len(sh.Rows) == 0 || len(sh.Rows) >= 10_000 {
		t.Fatalf("unexpected capped row count: %d", len(sh.Rows))
	}
}

func TestWorkbookMarkdownBoundedOnSharedStringAmplification(t *testing.T) {
	sharedText := strings.Repeat("€", maxCellRunes)
	rowCells := strings.Repeat(`<c t="s"><v>0</v></c>`, maxCols)
	var sheetXML strings.Builder
	sheetXML.WriteString(`<worksheet><sheetData>`)
	for r := 0; r < 500; r++ {
		sheetXML.WriteString(`<row>`)
		sheetXML.WriteString(rowCells)
		sheetXML.WriteString(`</row>`)
	}
	sheetXML.WriteString(`</sheetData></worksheet>`)

	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	writeZipEntry(t, zw, "xl/sharedStrings.xml", `<sst><si><t>`+sharedText+`</t></si></sst>`)
	writeZipEntry(t, zw, "xl/worksheets/sheet1.xml", sheetXML.String())
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}

	start := time.Now()
	wb, err := ParseWorkbook("amp.xlsx", buf.Bytes())
	if err != nil {
		t.Fatalf("ParseWorkbook failed: %v", err)
	}
	md := wb.Markdown(500)
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("ParseWorkbook + Markdown took too long: %v", elapsed)
	}
	if len(md) == 0 || len(md) > maxMarkdownBytes {
		t.Fatalf("Markdown length = %d; want in (0, %d]", len(md), maxMarkdownBytes)
	}
	if !utf8.ValidString(md) || strings.ContainsRune(md, '\uFFFD') {
		t.Fatalf("Markdown output is not valid UTF-8 (len=%d)", len(md))
	}
}

func TestExcelDateAndDecimalRejectNonFiniteFloats(t *testing.T) {
	for _, raw := range []string{"NaN", "+NaN", "-NaN", "Inf", "+Inf", "-Inf", " NaN "} {
		want := strings.TrimSpace(raw)
		if got := excelDate(raw, false); got != want {
			t.Errorf("excelDate(%q, false) = %q, want %q", raw, got, want)
		}
		if got := excelDate(raw, true); got != want {
			t.Errorf("excelDate(%q, true) = %q, want %q", raw, got, want)
		}
		if _, ok := normalizeDecimal(want); ok {
			t.Errorf("normalizeDecimal(%q) succeeded, want false", want)
		}
	}
	if got := excelDate("45000", false); got != "2023-03-15" {
		t.Errorf("excelDate(45000, false) = %q, want 2023-03-15", got)
	}
}
