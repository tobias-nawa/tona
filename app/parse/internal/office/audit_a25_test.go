// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package office

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

// oversizedLowRatioPayload builds a > maxPart (32 MiB) payload whose compressed size stays below
// bombRatio (200:1) so openArchive accepts the archive and the runtime maxPart check in a.read fires.
func oversizedLowRatioPayload() []byte {
	const noiseLen = 256 << 10
	const totalLen = maxPart + (64 << 10)
	buf := make([]byte, totalLen)
	state := uint32(0x12345678)
	for i := range noiseLen {
		state = state*1664525 + 1013904223
		buf[i] = byte(state >> 24)
	}
	for i := noiseLen; i < totalLen; i++ {
		buf[i] = 'A'
	}
	return buf
}

func makeRuntimeBombZip(t *testing.T, parts map[string]string, bombEntry string, payload []byte) []byte {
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

func makeCorruptCRCZip(t *testing.T, name string, payload []byte) []byte {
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
	// Flip CRC32 in local header (+14) and central directory (+16) so Read streams all bytes then fails.
	if lh := bytes.Index(raw, []byte{0x50, 0x4b, 0x03, 0x04}); lh >= 0 {
		raw[lh+14] ^= 0xFF
	}
	if cd := bytes.Index(raw, []byte{0x50, 0x4b, 0x01, 0x02}); cd >= 0 {
		raw[cd+16] ^= 0xFF
	}
	return raw
}

func TestArchiveChargesTotalReadOnFailedReads(t *testing.T) {
	// Varied payload below bombFloor so CRC failure triggers after streaming the full entry.
	const payloadSize = 2 << 20
	payload := make([]byte, payloadSize)
	for i := range payload {
		payload[i] = byte((i*31 + i/257) & 0xFF)
	}
	raw := makeCorruptCRCZip(t, "bad.xml", payload)
	a, err := openArchive(raw)
	if err != nil {
		t.Fatalf("openArchive failed: %v", err)
	}
	if _, err := a.read("bad.xml"); err == nil {
		t.Fatal("expected CRC error on corrupt zip entry")
	}
	if a.totalRead < payloadSize {
		t.Fatalf("totalRead after failed 2 MiB read = %d, want >= %d", a.totalRead, payloadSize)
	}

	// Repeated failed reads must hit maxTotal and return errBomb instead of looping without bound.
	var lastErr error
	for range 40 {
		_, lastErr = a.read("bad.xml")
		if errors.Is(lastErr, errBomb) {
			break
		}
	}
	if !errors.Is(lastErr, errBomb) {
		t.Fatalf("expected repeated failed reads to hit errBomb, lastErr=%v totalRead=%d", lastErr, a.totalRead)
	}

	// Small failing read must still charge minPartReadCharge.
	smallRaw := makeCorruptCRCZip(t, "tiny.xml", []byte("hi"))
	aSmall, err := openArchive(smallRaw)
	if err != nil {
		t.Fatalf("openArchive small failed: %v", err)
	}
	if _, err := aSmall.read("tiny.xml"); err == nil {
		t.Fatal("expected CRC error on tiny corrupt entry")
	}
	if aSmall.totalRead < minPartReadCharge {
		t.Fatalf("totalRead after tiny failed read = %d, want >= %d", aSmall.totalRead, minPartReadCharge)
	}
}

func TestParsePPTXPropagatesNotesBombsAndCapsRels(t *testing.T) {
	slideXML := `<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:p><a:r><a:t>Slide 1</a:t></a:r></a:p></p:sld>`
	relXML := `<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide1.xml"/></Relationships>`
	bombPayload := oversizedLowRatioPayload()

	t.Run("notes_target_bomb", func(t *testing.T) {
		raw := makeRuntimeBombZip(t, map[string]string{
			"ppt/slides/slide1.xml":            slideXML,
			"ppt/slides/_rels/slide1.xml.rels": relXML,
		}, "ppt/notesSlides/notesSlide1.xml", bombPayload)
		if _, err := ParsePPTX(raw); !errors.Is(err, errBomb) {
			t.Fatalf("ParsePPTX with notes bomb err = %v, want errBomb", err)
		}
	})

	t.Run("rels_part_bomb", func(t *testing.T) {
		raw := makeRuntimeBombZip(t, map[string]string{
			"ppt/slides/slide1.xml": slideXML,
		}, "ppt/slides/_rels/slide1.xml.rels", bombPayload)
		if _, err := ParsePPTX(raw); !errors.Is(err, errBomb) {
			t.Fatalf("ParsePPTX with rels bomb err = %v, want errBomb", err)
		}
	})

	t.Run("fallback_notes_bomb", func(t *testing.T) {
		raw := makeRuntimeBombZip(t, map[string]string{
			"ppt/slides/slide1.xml": slideXML,
		}, "ppt/notesSlides/notesSlide1.xml", bombPayload)
		if _, err := ParsePPTX(raw); !errors.Is(err, errBomb) {
			t.Fatalf("ParsePPTX with fallback notes bomb err = %v, want errBomb", err)
		}
	})

	t.Run("caps_relationships_per_slide", func(t *testing.T) {
		var rels strings.Builder
		rels.WriteString(`<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">`)
		for i := range maxSlideRels + 50 {
			fmt.Fprintf(&rels, `<Relationship Id="r%d" Type="http://example.com/other" Target="other%d.xml"/>`, i, i)
		}
		rels.WriteString(`<Relationship Id="rNotes" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/lateNotes.xml"/></Relationships>`)
		raw := makeZip(t, map[string]string{
			"ppt/slides/slide1.xml":            slideXML,
			"ppt/slides/_rels/slide1.xml.rels": rels.String(),
			"ppt/notesSlides/lateNotes.xml":    slideXML,
		})
		res, err := ParsePPTX(raw)
		if err != nil {
			t.Fatalf("ParsePPTX failed: %v", err)
		}
		if len(res.Pages) != 1 || strings.Contains(res.Pages[0].Text, "Speaker Notes:") {
			t.Fatalf("expected notes past maxSlideRels to be skipped, got %q", res.Pages[0].Text)
		}
	})
}

func TestParseOfficePropagatesRuntimeBombInsteadOfMissing(t *testing.T) {
	bombPayload := oversizedLowRatioPayload()

	t.Run("docx_document_bomb", func(t *testing.T) {
		raw := makeRuntimeBombZip(t, nil, "word/document.xml", bombPayload)
		_, err := ParseDOCX(raw)
		if !errors.Is(err, errBomb) {
			t.Fatalf("ParseDOCX document bomb err = %v, want errBomb", err)
		}
		if strings.Contains(err.Error(), "missing") {
			t.Fatalf("ParseDOCX masked errBomb as missing: %v", err)
		}
	})

	t.Run("docx_missing_document", func(t *testing.T) {
		raw := makeZip(t, map[string]string{"other.xml": "<a/>"})
		_, err := ParseDOCX(raw)
		if err == nil || !strings.Contains(err.Error(), "missing") || errors.Is(err, errBomb) {
			t.Fatalf("ParseDOCX missing doc err = %v, want missing error", err)
		}
	})

	t.Run("docx_footnotes_bomb", func(t *testing.T) {
		raw := makeRuntimeBombZip(t, map[string]string{
			"word/document.xml": `<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>OK</w:t></w:r></w:p></w:body></w:document>`,
		}, "word/footnotes.xml", bombPayload)
		if _, err := ParseDOCX(raw); !errors.Is(err, errBomb) {
			t.Fatalf("ParseDOCX footnotes bomb err = %v, want errBomb", err)
		}
	})

	t.Run("epub_container_bomb", func(t *testing.T) {
		raw := makeRuntimeBombZip(t, nil, "META-INF/container.xml", bombPayload)
		_, err := ParseEPUB(raw)
		if !errors.Is(err, errBomb) {
			t.Fatalf("ParseEPUB container bomb err = %v, want errBomb", err)
		}
		if strings.Contains(err.Error(), "missing") {
			t.Fatalf("ParseEPUB masked errBomb as missing: %v", err)
		}
	})

	t.Run("epub_missing_container", func(t *testing.T) {
		raw := makeZip(t, map[string]string{"other.xml": "<a/>"})
		_, err := ParseEPUB(raw)
		if err == nil || !strings.Contains(err.Error(), "missing") || errors.Is(err, errBomb) {
			t.Fatalf("ParseEPUB missing container err = %v, want missing error", err)
		}
	})

	t.Run("epub_encryption_bomb", func(t *testing.T) {
		raw := makeRuntimeBombZip(t, map[string]string{
			"META-INF/container.xml": `<container><rootfiles><rootfile full-path="content.opf"/></rootfiles></container>`,
			"content.opf":            `<package><manifest><item id="c1" href="ch1.xhtml"/></manifest><spine><itemref idref="c1"/></spine></package>`,
			"ch1.xhtml":              `<p>Hello</p>`,
		}, "META-INF/encryption.xml", bombPayload)
		if _, err := ParseEPUB(raw); !errors.Is(err, errBomb) {
			t.Fatalf("ParseEPUB encryption.xml bomb err = %v, want errBomb", err)
		}
	})

	t.Run("odt_manifest_bomb", func(t *testing.T) {
		raw := makeRuntimeBombZip(t, map[string]string{
			"content.xml": `<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:text><text:p>OK</text:p></office:text></office:body></office:document-content>`,
		}, "META-INF/manifest.xml", bombPayload)
		if _, err := ParseODT(raw); !errors.Is(err, errBomb) {
			t.Fatalf("ParseODT manifest.xml bomb err = %v, want errBomb", err)
		}
	})
}

func TestSinglePageResultCapsJSONExpandedText(t *testing.T) {
	// 4 MiB of control bytes expand 6x to 24 MiB in JSON; singlePageResult must truncate below 16 MiB.
	rawText := strings.Repeat("\x01", 4<<20)
	res := singlePageResult("docx", rawText)
	if !res.Truncated {
		t.Fatal("expected singlePageResult to set Truncated=true on JSON-expanded text")
	}
	encoded, err := json.Marshal(res)
	if err != nil {
		t.Fatalf("json.Marshal failed: %v", err)
	}
	const clientMaxOutput = 16 << 20
	if len(encoded) >= clientMaxOutput {
		t.Fatalf("encoded JSON = %d bytes, want < %d", len(encoded), clientMaxOutput)
	}
	if len(res.Pages) == 0 {
		t.Fatal("expected at least one page before truncation")
	}
	if len(res.Pages[0].Text) > doc.MaxCellBytes {
		t.Fatalf("page 1 length = %d, want <= %d", len(res.Pages[0].Text), doc.MaxCellBytes)
	}
}
