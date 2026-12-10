// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sheet

import (
	"archive/zip"
	"bytes"
	"strings"
	"testing"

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
