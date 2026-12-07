// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sheet

import (
	"archive/zip"
	"bytes"
	"fmt"
	"io"
	"strings"
	"testing"
)

// zipOf builds a zip in memory from name/content pairs.
func zipOf(t testing.TB, parts map[string]string) []byte {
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

const (
	xlsxNS  = `xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"`
	relsNS  = `xmlns="http://schemas.openxmlformats.org/package/2006/relationships"`
	odsNS   = `xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"`
	xmlHead = `<?xml version="1.0" encoding="UTF-8"?>`
)

// xlsxOf builds a workbook with the given sheets (name to sheet XML body) and optional extra parts.
func xlsxOf(t testing.TB, sheets [][2]string, extra map[string]string) []byte {
	t.Helper()
	var wb, rels strings.Builder
	parts := map[string]string{}
	for i, s := range sheets {
		fmt.Fprintf(&wb, `<sheet name=%q sheetId="%d" r:id="rId%d"/>`, s[0], i+1, i+1)
		fmt.Fprintf(&rels, `<Relationship Id="rId%d" Target="worksheets/sheet%d.xml"/>`, i+1, i+1)
		parts[fmt.Sprintf("xl/worksheets/sheet%d.xml", i+1)] = xmlHead + `<worksheet ` + xlsxNS + `><sheetData>` + s[1] + `</sheetData></worksheet>`
	}
	parts["xl/workbook.xml"] = xmlHead + `<workbook ` + xlsxNS + `><sheets>` + wb.String() + `</sheets></workbook>`
	parts["xl/_rels/workbook.xml.rels"] = xmlHead + `<Relationships ` + relsNS + `>` + rels.String() + `</Relationships>`
	for k, v := range extra {
		parts[k] = v
	}
	return zipOf(t, parts)
}

// odsOf builds a spreadsheet with one content.xml body.
func odsOf(t testing.TB, body string) []byte {
	t.Helper()
	return zipOf(t, map[string]string{
		"content.xml": xmlHead + `<office:document-content ` + odsNS + `><office:body><office:spreadsheet>` + body +
			`</office:spreadsheet></office:body></office:document-content>`,
	})
}
