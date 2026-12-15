// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
)

// oversizedLowRatioPayload builds a > maxEntryUncompressed (32 MiB) payload whose compressed size
// stays below zipBombRatio (200:1) so OpenSafeZip accepts the archive and ReadPart triggers ErrZipBomb.
func oversizedLowRatioPayload() []byte {
	const noiseLen = 256 << 10
	const totalLen = maxEntryUncompressed + (64 << 10)
	buf := make([]byte, totalLen)
	state := uint32(0x12345678)
	for i := range noiseLen {
		state = state*1664525 + 1013904223
		buf[i] = byte(state >> 24)
	}
	for i := noiseLen; i < totalLen; i++ {
		buf[i] = 'B'
	}
	return buf
}

func buildRuntimeBombZip(t *testing.T, parts map[string]string, bombEntry string, payload []byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for name, body := range parts {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(body)); err != nil {
			t.Fatal(err)
		}
	}
	w, err := zw.Create(bombEntry)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write(payload); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func buildCorruptCRCZip(t *testing.T, name string, payload []byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	w, err := zw.Create(name)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write(payload); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	raw := buf.Bytes()
	if lh := bytes.Index(raw, []byte{0x50, 0x4b, 0x03, 0x04}); lh >= 0 {
		raw[lh+14] ^= 0xFF
	}
	if cd := bytes.Index(raw, []byte{0x50, 0x4b, 0x01, 0x02}); cd >= 0 {
		raw[cd+16] ^= 0xFF
	}
	return raw
}

func TestSafeArchiveChargesTotalReadOnFailedReads(t *testing.T) {
	const payloadSize = 2 << 20
	payload := make([]byte, payloadSize)
	for i := range payload {
		payload[i] = byte((i*29 + i/199) & 0xFF)
	}
	a, err := OpenSafeZip(buildCorruptCRCZip(t, "bad.xml", payload))
	if err != nil {
		t.Fatalf("OpenSafeZip failed: %v", err)
	}
	if _, err := a.ReadPart("bad.xml"); err == nil {
		t.Fatal("expected CRC error on corrupt entry")
	}
	if a.totalRead < payloadSize {
		t.Fatalf("totalRead after failed 2 MiB read = %d, want >= %d", a.totalRead, payloadSize)
	}
	var lastErr error
	for range 40 {
		_, lastErr = a.ReadPart("bad.xml")
		if errors.Is(lastErr, ErrZipBomb) {
			break
		}
	}
	if !errors.Is(lastErr, ErrZipBomb) {
		t.Fatalf("expected repeated failed reads to hit ErrZipBomb, lastErr=%v totalRead=%d", lastErr, a.totalRead)
	}

	small, err := OpenSafeZip(buildCorruptCRCZip(t, "tiny.xml", []byte("ab")))
	if err != nil {
		t.Fatalf("OpenSafeZip small failed: %v", err)
	}
	if _, err := small.ReadPart("tiny.xml"); err == nil {
		t.Fatal("expected CRC error on tiny corrupt entry")
	}
	if small.totalRead < minPartReadCharge {
		t.Fatalf("totalRead after tiny failed read = %d, want >= %d", small.totalRead, minPartReadCharge)
	}
}

func TestExtractPropagatesOptionalPartZipBombs(t *testing.T) {
	slideXML := `<?xml version="1.0"?><p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Slide</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>`
	relXML := `<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide1.xml"/></Relationships>`
	bombPayload := oversizedLowRatioPayload()

	t.Run("pptx_notes_target_bomb", func(t *testing.T) {
		raw := buildRuntimeBombZip(t, map[string]string{
			"ppt/slides/slide1.xml":            slideXML,
			"ppt/slides/_rels/slide1.xml.rels": relXML,
		}, "ppt/notesSlides/notesSlide1.xml", bombPayload)
		if _, err := Extract(context.Background(), "deck.pptx", raw); !errors.Is(err, ErrZipBomb) {
			t.Fatalf("Extract pptx notes bomb err = %v, want ErrZipBomb", err)
		}
	})

	t.Run("pptx_rels_bomb", func(t *testing.T) {
		raw := buildRuntimeBombZip(t, map[string]string{
			"ppt/slides/slide1.xml": slideXML,
		}, "ppt/slides/_rels/slide1.xml.rels", bombPayload)
		if _, err := Extract(context.Background(), "deck.pptx", raw); !errors.Is(err, ErrZipBomb) {
			t.Fatalf("Extract pptx rels bomb err = %v, want ErrZipBomb", err)
		}
	})

	t.Run("pptx_fallback_notes_bomb", func(t *testing.T) {
		raw := buildRuntimeBombZip(t, map[string]string{
			"ppt/slides/slide1.xml": slideXML,
		}, "ppt/notesSlides/notesSlide1.xml", bombPayload)
		if _, err := Extract(context.Background(), "deck.pptx", raw); !errors.Is(err, ErrZipBomb) {
			t.Fatalf("Extract pptx fallback notes bomb err = %v, want ErrZipBomb", err)
		}
	})

	t.Run("pptx_caps_relationships_per_slide", func(t *testing.T) {
		var rels strings.Builder
		rels.WriteString(`<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">`)
		for i := range maxSlideRels + 50 {
			fmt.Fprintf(&rels, `<Relationship Id="r%d" Type="http://example.com/other" Target="other%d.xml"/>`, i, i)
		}
		rels.WriteString(`<Relationship Id="rNotes" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/lateNotes.xml"/></Relationships>`)
		if got := findNotesTarget([]byte(rels.String())); got != "" {
			t.Fatalf("findNotesTarget returned %q past maxSlideRels, want empty", got)
		}
	})

	t.Run("docx_footnotes_bomb", func(t *testing.T) {
		raw := buildRuntimeBombZip(t, map[string]string{
			"word/document.xml": `<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>`,
		}, "word/footnotes.xml", bombPayload)
		if _, err := Extract(context.Background(), "doc.docx", raw); !errors.Is(err, ErrZipBomb) {
			t.Fatalf("Extract docx footnotes bomb err = %v, want ErrZipBomb", err)
		}
	})

	t.Run("epub_encryption_bomb", func(t *testing.T) {
		raw := buildRuntimeBombZip(t, map[string]string{
			"META-INF/container.xml": `<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>`,
			"OEBPS/content.opf":      `<package><manifest><item id="c1" href="ch1.xhtml"/></manifest><spine><itemref idref="c1"/></spine></package>`,
			"OEBPS/ch1.xhtml":        `<p>Chapter</p>`,
		}, "META-INF/encryption.xml", bombPayload)
		if _, err := Extract(context.Background(), "book.epub", raw); !errors.Is(err, ErrZipBomb) {
			t.Fatalf("Extract epub encryption bomb err = %v, want ErrZipBomb", err)
		}
	})

	t.Run("odt_manifest_bomb", func(t *testing.T) {
		raw := buildRuntimeBombZip(t, map[string]string{
			"content.xml": `<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:text><text:p>Hello</text:p></office:text></office:body></office:document-content>`,
		}, "META-INF/manifest.xml", bombPayload)
		if _, err := Extract(context.Background(), "doc.odt", raw); !errors.Is(err, ErrZipBomb) {
			t.Fatalf("Extract odt manifest bomb err = %v, want ErrZipBomb", err)
		}
	})
}
