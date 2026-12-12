// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package office

import (
	"archive/zip"
	"bytes"
	"io"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

func makeZip(t *testing.T, parts map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for k, v := range parts {
		w, err := zw.Create(k)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(w, v); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestParseOfficeFormats(t *testing.T) {
	docx := makeZip(t, map[string]string{
		"word/document.xml": `<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Contract Renewal</w:t></w:r></w:p></w:body></w:document>`,
	})
	res, err := ParseDOCX(docx)
	if err != nil || len(res.Pages) != 1 || !strings.Contains(res.Pages[0].Text, "Contract Renewal") {
		t.Fatalf("ParseDOCX failed: %v %+v", err, res)
	}

	pptx := makeZip(t, map[string]string{
		"ppt/slides/slide1.xml":           `<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:p><a:r><a:t>Hello Deck</a:t></a:r></a:p></p:sld>`,
		"ppt/notesSlides/notesSlide1.xml": `<p:notes xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:p><a:r><a:t>Speaker hint</a:t></a:r></a:p></p:notes>`,
	})
	pRes, err := ParsePPTX(pptx)
	if err != nil || len(pRes.Pages) != 1 || !strings.Contains(pRes.Pages[0].Text, "Speaker hint") {
		t.Fatalf("ParsePPTX failed: %v %+v", err, pRes)
	}

	odt := makeZip(t, map[string]string{
		"content.xml": `<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:text><text:p>LibreOffice Note</text:p></office:text></office:body></office:document-content>`,
	})
	oRes, err := ParseODT(odt)
	if err != nil || !strings.Contains(oRes.Pages[0].Text, "LibreOffice Note") {
		t.Fatalf("ParseODT failed: %v %+v", err, oRes)
	}

	odp := makeZip(t, map[string]string{
		"content.xml": `<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:presentation><draw:page><text:p>Slide One</text:p></draw:page></office:presentation></office:body></office:document-content>`,
	})
	odpRes, err := ParseODP(odp)
	if err != nil || len(odpRes.Pages) != 1 || !strings.Contains(odpRes.Pages[0].Text, "Slide One") {
		t.Fatalf("ParseODP failed: %v %+v", err, odpRes)
	}
}

func TestParseRTFEPUBAndBomb(t *testing.T) {
	rtfRes, err := ParseRTF([]byte(`{\rtf1{\fonttbl{\f0 Arial;}}Hello RTF\par Line two}`))
	if err != nil || !strings.Contains(rtfRes.Pages[0].Text, "Hello RTF") || strings.Contains(rtfRes.Pages[0].Text, "Arial") {
		t.Fatalf("ParseRTF failed: %v %+v", err, rtfRes)
	}

	epub := makeZip(t, map[string]string{
		"META-INF/container.xml": `<container><rootfiles><rootfile full-path="content.opf"/></rootfiles></container>`,
		"content.opf":            `<package><manifest><item id="c1" href="ch1.xhtml"/></manifest><spine><itemref idref="c1"/></spine></package>`,
		"ch1.xhtml":              `<html><body><p>Book chapter</p></body></html>`,
	})
	eRes, err := ParseEPUB(epub)
	if err != nil || !strings.Contains(eRes.Pages[0].Text, "Book chapter") {
		t.Fatalf("ParseEPUB failed: %v %+v", err, eRes)
	}

	bomb := makeZip(t, map[string]string{
		"word/document.xml": `<doc>` + strings.Repeat("Z", 12<<20) + `</doc>`,
	})
	if _, err := ParseDOCX(bomb); err == nil || !strings.Contains(err.Error(), "inflates too much") {
		t.Fatalf("expected bomb refusal, got %v", err)
	}
}

func TestParseDOCXPreservesFullTextOver32KiB(t *testing.T) {
	var body strings.Builder
	body.WriteString(`<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>`)
	// ~64 KiB of distinct paragraphs.
	for i := 0; i < 1024; i++ {
		body.WriteString(`<w:p><w:r><w:t>`)
		body.WriteString(strings.Repeat("word ", 12))
		body.WriteString(`TAILMARK</w:t></w:r></w:p>`)
	}
	body.WriteString(`<w:p><w:r><w:t>FINAL_SENTINEL_64K</w:t></w:r></w:p></w:body></w:document>`)
	docx := makeZip(t, map[string]string{"word/document.xml": body.String()})
	res, err := ParseDOCX(docx)
	if err != nil {
		t.Fatal(err)
	}
	if res.Truncated {
		t.Fatalf("64 KiB DOCX should not be truncated: pages=%d", len(res.Pages))
	}
	if len(res.Pages) < 2 {
		t.Fatalf("expected 64 KiB DOCX to split across multiple pages, got %d", len(res.Pages))
	}
	var total strings.Builder
	for i, p := range res.Pages {
		if p.N != i+1 {
			t.Fatalf("page %d numbered %d", i+1, p.N)
		}
		total.WriteString(p.Text)
		total.WriteByte('\n')
	}
	full := total.String()
	if len(full) < 60<<10 || !strings.Contains(full, "FINAL_SENTINEL_64K") {
		t.Fatalf("64 KiB DOCX text truncated: len=%d", len(full))
	}
}

func TestWriteBoundedBuilderClipsUTF8OnBoundary(t *testing.T) {
	var small strings.Builder
	writeBoundedBuilder(&small, []byte("😀"), 3)
	if small.Len() != 0 {
		t.Fatalf("single multi-byte rune exceeding remaining budget wrote %d bytes; want 0", small.Len())
	}

	euroPrefix := strings.Repeat("a", doc.MaxCellBytes-1)
	emojiPrefix := strings.Repeat("b", doc.MaxCellBytes-2)
	docx := makeZip(t, map[string]string{
		"word/document.xml": `<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>` +
			`<w:p><w:r><w:t>` + euroPrefix + `€tail</w:t></w:r></w:p>` +
			`<w:p><w:r><w:t>` + emojiPrefix + `😀tail</w:t></w:r></w:p>` +
			`</w:body></w:document>`,
	})
	res, err := ParseDOCX(docx)
	if err != nil {
		t.Fatalf("ParseDOCX failed: %v", err)
	}
	if len(res.Pages) < 2 {
		t.Fatalf("expected at least 2 pages, got %d", len(res.Pages))
	}
	for i, p := range res.Pages {
		if len(p.Text) > doc.MaxCellBytes || !utf8.ValidString(p.Text) || strings.ContainsRune(p.Text, '\uFFFD') {
			t.Fatalf("page %d invalid UTF-8 len=%d valid=%v", i+1, len(p.Text), utf8.ValidString(p.Text))
		}
	}
	if res.Pages[0].Text != euroPrefix {
		t.Fatalf("page 1 len=%d; want %d", len(res.Pages[0].Text), len(euroPrefix))
	}
	if res.Pages[1].Text != emojiPrefix {
		t.Fatalf("page 2 len=%d; want %d", len(res.Pages[1].Text), len(emojiPrefix))
	}
}

func TestParseRTFEscapedBracesAndBackslash(t *testing.T) {
	input := `{\rtf1 {\*\ignored \{ nested} Path C:\\* and \{braces\}\~ok\_dash}`
	res, err := ParseRTF([]byte(input))
	if err != nil {
		t.Fatalf("ParseRTF failed: %v", err)
	}
	if len(res.Pages) != 1 {
		t.Fatalf("ParseRTF pages = %d, want 1", len(res.Pages))
	}
	got := res.Pages[0].Text
	want := `Path C:\* and {braces} ok-dash`
	if !strings.Contains(got, `Path C:\* and {braces}`) || got != want {
		t.Fatalf("ParseRTF text = %q, want %q", got, want)
	}
	if strings.Contains(got, "ignored") || strings.Contains(got, "nested") {
		t.Fatalf("ParseRTF leaked skipped destination: %q", got)
	}
}

func TestParseODPCapsEmptySlides(t *testing.T) {
	var xmlBody strings.Builder
	xmlBody.WriteString(`<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"><office:body><office:presentation>`)
	xmlBody.WriteString(strings.Repeat(`<draw:page/>`, maxODPSlides+500))
	xmlBody.WriteString(`</office:presentation></office:body></office:document-content>`)
	odp := makeZip(t, map[string]string{"content.xml": xmlBody.String()})

	res, err := ParseODP(odp)
	if err != nil {
		t.Fatalf("ParseODP failed: %v", err)
	}
	if len(res.Pages) != maxODPSlides {
		t.Fatalf("ParseODP returned %d pages, want %d", len(res.Pages), maxODPSlides)
	}
	if !res.Truncated {
		t.Fatal("ParseODP expected Truncated=true when exceeding maxODPSlides")
	}
}
