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
