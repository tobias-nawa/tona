// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"context"
	"strings"
	"testing"
	"time"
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
