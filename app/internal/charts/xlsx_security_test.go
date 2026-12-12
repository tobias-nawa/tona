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
