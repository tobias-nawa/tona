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
