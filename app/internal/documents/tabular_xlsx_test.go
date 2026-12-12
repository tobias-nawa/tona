// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"archive/zip"
	"bytes"
	"errors"
	"fmt"
	"io"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/extract"
)

func buildXLSXZipEntries(t *testing.T, parts map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for name, body := range parts {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(w, body); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestParseTabularXLSXRejectsZipBombAndExcessiveEntries(t *testing.T) {
	bomb := buildXLSXZipEntries(t, map[string]string{
		"xl/worksheets/sheet1.xml": `<worksheet><sheetData><row><c t="inlineStr"><is><t>` +
			strings.Repeat("A", 12<<20) + `</t></is></c></row></sheetData></worksheet>`,
	})
	if _, err := ParseTabularXLSX(bomb); !errors.Is(err, extract.ErrZipBomb) {
		t.Fatalf("expected ErrZipBomb for high-ratio xlsx, got %v", err)
	}

	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for i := 0; i < 10001; i++ {
		if _, err := zw.Create(fmt.Sprintf("e/%d", i)); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := ParseTabularXLSX(buf.Bytes()); !errors.Is(err, extract.ErrZipBomb) {
		t.Fatalf("expected ErrZipBomb for excessive entries, got %v", err)
	}
}

func TestParseTabularXLSXRejectsDeeplyNestedXML(t *testing.T) {
	const depth = 1000
	deep := `<worksheet><sheetData><row>` +
		strings.Repeat("<a>", depth) + "x" + strings.Repeat("</a>", depth) +
		`</row></sheetData></worksheet>`
	raw := buildXLSXZipEntries(t, map[string]string{
		"xl/worksheets/sheet1.xml": deep,
	})
	if _, err := ParseTabularXLSX(raw); !errors.Is(err, extract.ErrXMLDepth) {
		t.Fatalf("expected ErrXMLDepth for 1000-level XML, got %v", err)
	}
}

func TestParseTabularXLSXClipsUTF8OnBoundary(t *testing.T) {
	var small strings.Builder
	writeCapped(&small, []byte("€"), 2)
	if small.Len() != 0 {
		t.Fatalf("single multi-byte rune exceeding remaining budget wrote %d bytes; want 0", small.Len())
	}

	euroPrefix := strings.Repeat("a", maxXLSXCellBytes-1)
	emojiPrefix := strings.Repeat("b", maxXLSXCellBytes-2)
	raw := buildXLSXZipEntries(t, map[string]string{
		"xl/sharedStrings.xml": `<sst><si><t>` + emojiPrefix + `😀tail</t></si></sst>`,
		"xl/worksheets/sheet1.xml": `<worksheet><sheetData><row>` +
			`<c r="A1" t="inlineStr"><is><t>` + euroPrefix + `€tail</t></is></c>` +
			`<c r="B1" t="s"><v>0</v></c>` +
			`</row></sheetData></worksheet>`,
	})
	rows, err := ParseTabularXLSX(raw)
	if err != nil {
		t.Fatalf("ParseTabularXLSX failed: %v", err)
	}
	if len(rows) != 1 || len(rows[0]) != 2 {
		t.Fatalf("unexpected rows shape: %d", len(rows))
	}
	for i, want := range []string{euroPrefix, emojiPrefix} {
		out := rows[0][i]
		if len(out) > maxXLSXCellBytes || !utf8.ValidString(out) || strings.ContainsRune(out, '\uFFFD') {
			t.Fatalf("col %d invalid UTF-8 len=%d valid=%v", i, len(out), utf8.ValidString(out))
		}
		if out != want {
			t.Fatalf("col %d len=%d; want %d", i, len(out), len(want))
		}
	}
}

func TestParseTabularXLSXBoundsPerRowCellsAndDuplicateRefs(t *testing.T) {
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

	raw := buildXLSXZipEntries(t, map[string]string{
		"xl/worksheets/sheet1.xml": sheetXML.String(),
	})
	start := time.Now()
	rows, err := ParseTabularXLSX(raw)
	if err != nil {
		t.Fatalf("ParseTabularXLSX failed: %v", err)
	}
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("ParseTabularXLSX took too long: %v", elapsed)
	}
	if len(rows) != 1 || len(rows[0]) > maxTabularCols {
		t.Fatalf("unexpected row dimensions: rows=%d cols=%d", len(rows), len(rows[0]))
	}
	if len(rows[0]) < 3 || rows[0][0] != "final" || rows[0][1] != "second" || rows[0][2] != "third" {
		t.Fatalf("unexpected row prefix: %q", rows[0][:min(len(rows[0]), 5)])
	}
}

func TestParseTabularXLSXCapsSharedStringExpansion(t *testing.T) {
	// Place multi-byte runes across both the 128-byte and 512-byte clipping boundaries.
	big := strings.Repeat("a", maxTabularFieldBytes-1) + "€" +
		strings.Repeat("b", maxTabularServiceBytes-maxTabularFieldBytes-3) + "€" +
		strings.Repeat("c", maxXLSXCellBytes-maxTabularServiceBytes-2)
	if len(big) != maxXLSXCellBytes {
		t.Fatalf("shared string len = %d; want %d", len(big), maxXLSXCellBytes)
	}

	var sheetXML strings.Builder
	sheetXML.WriteString(`<worksheet><sheetData>`)
	sheetXML.WriteString(`<row><c t="inlineStr"><is><t>Service</t></is></c><c t="inlineStr"><is><t>Region</t></is></c>` +
		`<c t="inlineStr"><is><t>CostType</t></is></c><c t="inlineStr"><is><t>Unit</t></is></c>` +
		`<c t="inlineStr"><is><t>Sender</t></is></c><c t="inlineStr"><is><t>Amount</t></is></c></row>`)
	const rowXML = `<row><c t="s"><v>0</v></c><c t="s"><v>0</v></c><c t="s"><v>0</v></c><c t="s"><v>0</v></c><c t="s"><v>0</v></c><c><v>12.50</v></c></row>`
	for i := 0; i < 5000; i++ {
		sheetXML.WriteString(rowXML)
	}
	sheetXML.WriteString(`</sheetData></worksheet>`)

	raw := buildXLSXZipEntries(t, map[string]string{
		"xl/sharedStrings.xml":     `<sst><si><t>` + big + `</t></si></sst>`,
		"xl/worksheets/sheet1.xml": sheetXML.String(),
	})

	start := time.Now()
	rows, err := ParseTabularXLSX(raw)
	if err != nil {
		t.Fatalf("ParseTabularXLSX failed: %v", err)
	}
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("ParseTabularXLSX took too long: %v", elapsed)
	}
	totalRowBytes := assertValidBoundedRows(t, rows)
	if totalRowBytes == 0 || totalRowBytes > maxTabularTextBytes {
		t.Fatalf("total resolved row bytes = %d; want in (0, %d]", totalRowBytes, maxTabularTextBytes)
	}
	if len(rows) < 2 || len(rows) >= 5000 {
		t.Fatalf("expected capped row count in [2, 5000), got %d", len(rows))
	}

	bill, err := MapRowsToLineItems(rows, "amp-bill.xlsx")
	if err != nil {
		t.Fatalf("MapRowsToLineItems failed: %v", err)
	}
	assertValidBoundedBill(t, bill)

	// Directly verify MapRowsToLineItems enforces maxTabularTextBytes even on large in-memory slices.
	manyRows := make([][]string, 0, 15001)
	manyRows = append(manyRows, []string{"Service", "Region", "CostType", "Unit", "Sender", "Amount"})
	row := []string{big, big, big, big, big, "10.00"}
	for i := 0; i < 15000; i++ {
		manyRows = append(manyRows, row)
	}
	bigBill, err := MapRowsToLineItems(manyRows, "big.xlsx")
	if err != nil {
		t.Fatalf("MapRowsToLineItems(manyRows) failed: %v", err)
	}
	assertValidBoundedBill(t, bigBill)
	if len(bigBill.Items) >= 15000 {
		t.Fatalf("expected MapRowsToLineItems to cap items before 15000, got %d", len(bigBill.Items))
	}
}

func assertValidBoundedRows(t *testing.T, rows [][]string) int {
	t.Helper()
	total := 0
	for r, rec := range rows {
		for c, cell := range rec {
			if !utf8.ValidString(cell) || strings.ContainsRune(cell, '\uFFFD') {
				t.Fatalf("row %d col %d invalid UTF-8", r, c)
			}
			total += len(cell)
		}
	}
	return total
}

func assertValidBoundedBill(t *testing.T, bill TabularBill) {
	t.Helper()
	if len(bill.Items) == 0 {
		t.Fatal("expected at least one mapped line item")
	}
	if len(bill.Sender) > maxTabularFieldBytes || !utf8.ValidString(bill.Sender) || strings.ContainsRune(bill.Sender, '\uFFFD') {
		t.Fatalf("invalid Sender: len=%d valid=%v", len(bill.Sender), utf8.ValidString(bill.Sender))
	}
	total := len(bill.Sender)
	for _, it := range bill.Items {
		if len(it.Service) > maxTabularServiceBytes || !utf8.ValidString(it.Service) || strings.ContainsRune(it.Service, '\uFFFD') {
			t.Fatalf("invalid Service len=%d valid=%v", len(it.Service), utf8.ValidString(it.Service))
		}
		for _, field := range []string{it.Region, it.CostType, it.Unit} {
			if len(field) > maxTabularFieldBytes || !utf8.ValidString(field) || strings.ContainsRune(field, '\uFFFD') {
				t.Fatalf("invalid field len=%d valid=%v", len(field), utf8.ValidString(field))
			}
		}
		total += len(it.Service) + len(it.Region) + len(it.CostType) + len(it.Unit) + len(it.Currency)
	}
	if total > maxTabularTextBytes {
		t.Fatalf("total mapped bill text bytes = %d; want <= %d", total, maxTabularTextBytes)
	}
}
