// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"context"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

func buildODSRepeatBomb(t *testing.T, cellText string) []byte {
	t.Helper()
	xmlDoc := `<?xml version="1.0" encoding="UTF-8"?>` +
		`<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" ` +
		`xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" ` +
		`xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">` +
		`<office:body><office:spreadsheet><table:table table:name="Bomb">` +
		`<table:table-row table:number-rows-repeated="50000">` +
		`<table:table-cell office:value-type="string" table:number-columns-repeated="256">` +
		`<text:p>` + cellText + `</text:p></table:table-cell>` +
		`</table:table-row></table:table></office:spreadsheet></office:body></office:document-content>`
	return buildTestZip(t, map[string]string{"content.xml": xmlDoc})
}

func TestExtractODSRepeatBombBoundedByCellsAndBytes(t *testing.T) {
	cases := []struct {
		name string
		cell string
	}{
		{name: "cell-cap", cell: "x"},
		{name: "byte-cap", cell: strings.Repeat("B", 1024)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			raw := buildODSRepeatBomb(t, tc.cell)
			start := time.Now()
			sheets, err := ExtractODSSheets(raw)
			if err != nil {
				t.Fatalf("ExtractODSSheets failed: %v", err)
			}
			if elapsed := time.Since(start); elapsed > 2*time.Second {
				t.Fatalf("ExtractODSSheets took too long: %v", elapsed)
			}
			var totalCells, totalBytes int
			for _, sh := range sheets {
				for _, row := range sh.Rows {
					totalCells += len(row)
					for _, c := range row {
						totalBytes += len(c)
					}
				}
			}
			if totalCells == 0 || totalCells > maxODSTotalCells {
				t.Fatalf("totalCells = %d, want in (0, %d]", totalCells, maxODSTotalCells)
			}
			if totalBytes == 0 || totalBytes > maxODSTotalBytes {
				t.Fatalf("totalBytes = %d, want in (0, %d]", totalBytes, maxODSTotalBytes)
			}
			res, err := Extract(context.Background(), "bomb.ods", raw)
			if err != nil {
				t.Fatalf("Extract failed: %v", err)
			}
			if len(res.Pages) != 1 || len(res.Pages[0].Text) == 0 || len(res.Pages[0].Text) > maxExtractedText {
				t.Fatalf("unexpected ODS extracted output len=%d", len(res.Pages[0].Text))
			}
		})
	}
}

func TestExtractODSClipsCellUTF8OnBoundary(t *testing.T) {
	var small strings.Builder
	writeCappedUTF8(&small, []byte("€"), 2)
	if small.Len() != 0 {
		t.Fatalf("single multi-byte rune exceeding remaining budget wrote %d bytes; want 0", small.Len())
	}

	euroPrefix := strings.Repeat("a", maxODSCellBytes-1)
	emojiPrefix := strings.Repeat("b", maxODSCellBytes-2)
	xmlDoc := `<?xml version="1.0" encoding="UTF-8"?>` +
		`<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" ` +
		`xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" ` +
		`xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">` +
		`<office:body><office:spreadsheet><table:table table:name="UTF8">` +
		`<table:table-row>` +
		`<table:table-cell office:value-type="string"><text:p>` + euroPrefix + `€tail</text:p></table:table-cell>` +
		`<table:table-cell office:value-type="string"><text:p>` + emojiPrefix + `😀tail</text:p></table:table-cell>` +
		`<table:table-cell office:value-type="string"><text:p>` + strings.Repeat("c", maxODSCellBytes-2) + `<text:span>€</text:span></text:p></table:table-cell>` +
		`</table:table-row></table:table></office:spreadsheet></office:body></office:document-content>`
	raw := buildTestZip(t, map[string]string{"content.xml": xmlDoc})
	sheets, err := ExtractODSSheets(raw)
	if err != nil {
		t.Fatalf("ExtractODSSheets failed: %v", err)
	}
	if len(sheets) != 1 || len(sheets[0].Rows) != 1 || len(sheets[0].Rows[0]) != 3 {
		t.Fatalf("unexpected ODS shape: %+v", sheets)
	}
	wants := []string{euroPrefix, emojiPrefix, strings.Repeat("c", maxODSCellBytes-2)}
	for i, want := range wants {
		out := sheets[0].Rows[0][i]
		if len(out) > maxODSCellBytes || !utf8.ValidString(out) || strings.ContainsRune(out, '\uFFFD') {
			t.Fatalf("cell %d invalid UTF-8 len=%d valid=%v", i, len(out), utf8.ValidString(out))
		}
		if out != want {
			t.Fatalf("cell %d len=%d; want %d", i, len(out), len(want))
		}
	}
}
