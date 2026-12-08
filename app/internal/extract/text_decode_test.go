// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"strings"
	"testing"
	"unicode/utf16"
)

func encodeUTF16(s string, order binary.ByteOrder) []byte {
	var buf bytes.Buffer
	if order == binary.LittleEndian {
		buf.Write([]byte{0xFF, 0xFE})
	} else {
		buf.Write([]byte{0xFE, 0xFF})
	}
	for _, u := range utf16.Encode([]rune(s)) {
		_ = binary.Write(&buf, order, u)
	}
	return buf.Bytes()
}

func TestDecodeTextBytes(t *testing.T) {
	if got := DecodeTextBytes(nil); got != "" {
		t.Fatalf("empty: got %q", got)
	}
	utf8Sample := "Hello world \u00e4\u00f6\u00fc\u00df \u20ac"
	if got := DecodeTextBytes([]byte(utf8Sample)); got != utf8Sample {
		t.Errorf("utf8: got %q", got)
	}
	bomWant := "\u00dcberweisung 42 \u20ac"
	bomUTF8 := append([]byte{0xEF, 0xBB, 0xBF}, []byte(bomWant)...)
	if got := DecodeTextBytes(bomUTF8); got != bomWant {
		t.Errorf("utf8 bom: got %q", got)
	}
	sample := "Gr\u00f6\u00dfe: 148,50 \u20ac\nLine 2"
	if got := DecodeTextBytes(encodeUTF16(sample, binary.LittleEndian)); got != sample {
		t.Errorf("utf16le: got %q, want %q", got, sample)
	}
	if got := DecodeTextBytes(encodeUTF16(sample, binary.BigEndian)); got != sample {
		t.Errorf("utf16be: got %q, want %q", got, sample)
	}
	// Windows-1252 bytes: 0xE4 (a-umlaut), 0xF6 (o-umlaut), 0xFC (u-umlaut), 0xDF (eszett), 0x80 (Euro).
	win1252 := []byte{'G', 'r', 0xF6, 0xDF, 'e', ':', ' ', 0xE4, 0xFC, ' ', 0x80}
	wantWin := "Gr\u00f6\u00dfe: \u00e4\u00fc \u20ac"
	if got := DecodeTextBytes(win1252); got != wantWin {
		t.Errorf("win1252: got %q, want %q", got, wantWin)
	}
}

func TestTextSniffingFallback(t *testing.T) {
	ctx := context.Background()
	ps1Want := "Gr\u00f6\u00dfe"
	cases := []struct {
		name string
		body []byte
		want string
	}{
		{"app.rb", []byte("def greet(name)\n  puts \"Hello #{name}\"\nend\n"), "def greet"},
		{"Makefile", []byte("build:\n\tgo build ./...\n"), "go build"},
		{"Dockerfile", []byte("FROM scratch\nCOPY app /app\n"), "FROM scratch"},
		{"notes.tex", []byte("\\section{Intro}\nHello world.\n"), "Intro"},
		{"script.ps1", encodeUTF16("Write-Host '"+ps1Want+"'\n", binary.LittleEndian), ps1Want},
	}
	for _, tc := range cases {
		if got := CategoryOfBytes(tc.name, tc.body); got != CategoryStructured {
			t.Errorf("%s: category %q, want structured", tc.name, got)
		}
		res, err := Extract(ctx, tc.name, tc.body)
		if err != nil {
			t.Fatalf("%s: Extract failed: %v", tc.name, err)
		}
		if !strings.Contains(res.Markdown(), tc.want) {
			t.Errorf("%s: extracted %q missing %q", tc.name, res.Markdown(), tc.want)
		}
	}

	// Binary payloads with unknown extensions must be rejected.
	elf := []byte{0x7F, 'E', 'L', 'F', 0x02, 0x01, 0x01, 0x00, 0x00, 0x00}
	if LooksLikeText(elf) {
		t.Error("ELF binary sniffed as text")
	}
	if _, err := Extract(ctx, "program.bin", elf); !errors.Is(err, ErrUnsupported) {
		t.Errorf("ELF binary error = %v, want ErrUnsupported", err)
	}
	ctrl := bytes.Repeat([]byte{0x01, 0x02, 0x03, 'a'}, 30)
	if LooksLikeText(ctrl) {
		t.Error("high-control binary sniffed as text")
	}
}

func TestArchiveSafeFilingNeverExtracts(t *testing.T) {
	ctx := context.Background()
	// Build a real ZIP with an inner secret file to prove Extract never opens or reads inside it.
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	w, err := zw.Create("secret.txt")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = w.Write([]byte("TOP_SECRET_INNER_PAYLOAD"))
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}

	for _, name := range []string{"backup.zip", "logs.tar", "release.tar.gz", "pkg.tgz", "dump.gz", "a.bz2", "b.xz", "c.7z", "d.rar"} {
		if got := CategoryOf(name); got != CategoryArchive {
			t.Errorf("%s: category = %q, want archive", name, got)
		}
		res, err := Extract(ctx, name, buf.Bytes())
		if err != nil {
			t.Fatalf("%s: Extract error: %v", name, err)
		}
		if res.Category != CategoryArchive {
			t.Errorf("%s: result category = %q, want archive", name, res.Category)
		}
		md := res.Markdown()
		if !strings.Contains(md, "Cannot open archives directly") {
			t.Errorf("%s: missing ArchiveNotice in %q", name, md)
		}
		if strings.Contains(md, "TOP_SECRET_INNER_PAYLOAD") {
			t.Errorf("%s: archive inner content leaked!", name)
		}
	}
}

func TestExtractXMLWin1252(t *testing.T) {
	xmlData := append(
		[]byte(`<?xml version="1.0" encoding="ISO-8859-1"?><note><title>M`),
		0xFC, 'n', 'c', 'h', 'e', 'n', ' ', 0x80,
	)
	xmlData = append(xmlData, []byte(`</title></note>`)...)
	res, err := Extract(context.Background(), "legacy.xml", xmlData)
	if err != nil {
		t.Fatalf("Extract legacy XML: %v", err)
	}
	wantCity := "M\u00fcnchen \u20ac"
	if !strings.Contains(res.Markdown(), wantCity) {
		t.Errorf("XML Win-1252 text = %q, want %q", res.Markdown(), wantCity)
	}
}
