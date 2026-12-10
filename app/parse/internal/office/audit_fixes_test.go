// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package office

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

func TestOpenArchiveClampsForgedCompressedSize64(t *testing.T) {
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	w, err := zw.Create("word/document.xml")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write(bytes.Repeat([]byte("A"), bombFloor+1<<20)); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	raw := buf.Bytes()
	cd := bytes.Index(raw, []byte{0x50, 0x4b, 0x01, 0x02})
	if cd < 0 || cd+24 > len(raw) {
		t.Fatal("central directory header not found")
	}
	binary.LittleEndian.PutUint32(raw[cd+20:cd+24], 0x7FFFFFFF)
	if _, err := openArchive(raw); err == nil {
		t.Fatal("expected zip bomb error even with forged huge CompressedSize64")
	}
}

func TestCollectXMLTextCapsSingleParagraphBuffer(t *testing.T) {
	huge := `<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>` +
		strings.Repeat("x", doc.MaxCellBytes*4) +
		`</w:t></w:r></w:p></w:body></w:document>`
	got, err := collectXMLText([]byte(huge), "p", "t")
	if err != nil {
		t.Fatalf("collectXMLText: %v", err)
	}
	if len(got) > doc.MaxCellBytes {
		t.Fatalf("single paragraph length = %d; want <= %d", len(got), doc.MaxCellBytes)
	}
}
