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
