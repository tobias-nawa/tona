// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"archive/zip"
	"bytes"
	"context"
	"fmt"
	"runtime"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

const (
	auditWordNS = `xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"`
	auditPPTXNS = `xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" ` +
		`xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"`
	auditODFNS = `xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" ` +
		`xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" ` +
		`xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" ` +
		`xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"`
)

func buildStoredZipParts(t *testing.T, parts map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for name, body := range parts {
		hdr := &zip.FileHeader{Name: name, Method: zip.Store}
		w, err := zw.CreateHeader(hdr)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(body)); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func assertValidPagesBounded(t *testing.T, res *Result, maxBytes int) int {
	t.Helper()
	if len(res.Pages) == 0 {
		t.Fatal("expected at least 1 page")
	}
	if len(res.Pages) > maxExtractedPages {
		t.Fatalf("got %d pages, want <= %d", len(res.Pages), maxExtractedPages)
	}
	total := 0
	for _, p := range res.Pages {
		if !utf8.ValidString(p.Text) {
			t.Fatalf("page %d contains invalid UTF-8", p.N)
		}
		total += len(p.Text)
	}
	if total > maxBytes {
		t.Fatalf("total page bytes = %d, want <= %d", total, maxBytes)
	}
	return total
}

func assertBoundedExtract(t *testing.T, filename string, raw []byte, maxBytes int, maxAlloc uint64) *Result {
	t.Helper()
	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	res, err := Extract(context.Background(), filename, raw)
	took := time.Since(start)
	runtime.ReadMemStats(&after)

	if err != nil {
		t.Fatalf("Extract %s: %v", filename, err)
	}
	assertValidPagesBounded(t, res, maxBytes)
	if took > 10*time.Second {
		t.Fatalf("%s took %v, want < 10s", filename, took)
	}
	if maxAlloc > 0 {
		if alloc := after.TotalAlloc - before.TotalAlloc; alloc > maxAlloc {
			t.Fatalf("%s allocated %d bytes, want < %d", filename, alloc, maxAlloc)
		}
	}
	return res
}

func TestExtractDOCXNestedTableNoAmplification(t *testing.T) {
	const (
		depth   = 248
		payload = 64 << 10
	)
	bodyText := strings.Repeat("A", payload)

	t.Run("nested_tc", func(t *testing.T) {
		docXML := `<?xml version="1.0" encoding="UTF-8"?><w:document ` + auditWordNS + `><w:body><w:tbl><w:tr>` +
			strings.Repeat(`<w:tc>`, depth) +
			`<w:p><w:r><w:t>` + bodyText + `</w:t></w:r></w:p>` +
			strings.Repeat(`</w:tc>`, depth) +
			`</w:tr></w:tbl></w:body></w:document>`
		raw := buildStoredZipParts(t, map[string]string{"word/document.xml": docXML})
		assertBoundedExtract(t, "nested-tc.docx", raw, payload*2, 32<<20)
	})

	t.Run("nested_tr", func(t *testing.T) {
		docXML := `<?xml version="1.0" encoding="UTF-8"?><w:document ` + auditWordNS + `><w:body><w:tbl>` +
			strings.Repeat(`<w:tr>`, depth) +
			`<w:tc><w:p><w:r><w:t>` + bodyText + `</w:t></w:r></w:p></w:tc>` +
			strings.Repeat(`</w:tr>`, depth) +
			`</w:tbl></w:body></w:document>`
		raw := buildStoredZipParts(t, map[string]string{"word/document.xml": docXML})
		assertBoundedExtract(t, "nested-tr.docx", raw, payload*2, 32<<20)
	})
}

func TestExtractDOCXNestedFootnoteNoAmplification(t *testing.T) {
	const (
		depth   = 248
		payload = 64 << 10
	)
	docXML := `<?xml version="1.0" encoding="UTF-8"?><w:document ` + auditWordNS + `><w:body>` +
		`<w:p><w:r><w:t>Body text</w:t></w:r></w:p></w:body></w:document>`
	fnXML := `<?xml version="1.0" encoding="UTF-8"?><w:footnotes ` + auditWordNS + `>` +
		strings.Repeat(`<w:footnote w:id="1">`, depth) +
		`<w:p><w:r><w:t>` + strings.Repeat("F", payload) + `</w:t></w:r></w:p>` +
		strings.Repeat(`</w:footnote>`, depth) +
		`</w:footnotes>`
	raw := buildStoredZipParts(t, map[string]string{
		"word/document.xml":  docXML,
		"word/footnotes.xml": fnXML,
	})
	assertBoundedExtract(t, "nested-fn.docx", raw, payload*2, 32<<20)
}

func TestExtractPPTXNestedTableNoAmplification(t *testing.T) {
	const (
		depth   = 248
		payload = 64 << 10
	)
	bodyText := strings.Repeat("B", payload)

	t.Run("nested_tc", func(t *testing.T) {
		slideXML := `<?xml version="1.0" encoding="UTF-8"?><p:sld ` + auditPPTXNS + `><a:tbl><a:tr>` +
			strings.Repeat(`<a:tc>`, depth) +
			`<a:p><a:r><a:t>` + bodyText + `</a:t></a:r></a:p>` +
			strings.Repeat(`</a:tc>`, depth) +
			`</a:tr></a:tbl></p:sld>`
		raw := buildStoredZipParts(t, map[string]string{"ppt/slides/slide1.xml": slideXML})
		assertBoundedExtract(t, "nested-tc.pptx", raw, payload*2, 32<<20)
	})

	t.Run("nested_tr", func(t *testing.T) {
		slideXML := `<?xml version="1.0" encoding="UTF-8"?><p:sld ` + auditPPTXNS + `><a:tbl>` +
			strings.Repeat(`<a:tr>`, depth) +
			`<a:tc><a:p><a:r><a:t>` + bodyText + `</a:t></a:r></a:p></a:tc>` +
			strings.Repeat(`</a:tr>`, depth) +
			`</a:tbl></p:sld>`
		raw := buildStoredZipParts(t, map[string]string{"ppt/slides/slide1.xml": slideXML})
		assertBoundedExtract(t, "nested-tr.pptx", raw, payload*2, 32<<20)
	})
}

func TestExtractDOCXCapsPageBreakBombs(t *testing.T) {
	cases := []struct {
		name string
		item string
	}{
		{"br_page_bomb", `<w:p><w:r><w:t>x</w:t><w:br w:type="page"/></w:r></w:p>`},
		{"last_rendered_page_break_bomb", `<w:p><w:r><w:t>y</w:t></w:r></w:p><w:p><w:r><w:lastRenderedPageBreak/></w:r></w:p>`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var xmlDoc strings.Builder
			xmlDoc.WriteString(`<?xml version="1.0" encoding="UTF-8"?><w:document ` + auditWordNS + `><w:body>`)
			for range maxExtractedPages + 2000 {
				xmlDoc.WriteString(tc.item)
			}
			xmlDoc.WriteString(`</w:body></w:document>`)
			raw := buildStoredZipParts(t, map[string]string{"word/document.xml": xmlDoc.String()})
			res := assertBoundedExtract(t, tc.name+".docx", raw, maxExtractedText, 0)
			if len(res.Pages) != maxExtractedPages {
				t.Fatalf("got %d pages, want %d", len(res.Pages), maxExtractedPages)
			}
		})
	}
}

func TestExtractDOCXCapsCrossPageAndFootnoteBytes(t *testing.T) {
	chunk := strings.Repeat("Z", 1<<20)
	var xmlDoc strings.Builder
	xmlDoc.WriteString(`<?xml version="1.0" encoding="UTF-8"?><w:document ` + auditWordNS + `><w:body>`)
	for range 10 {
		xmlDoc.WriteString(`<w:p><w:r><w:t>`)
		xmlDoc.WriteString(chunk)
		xmlDoc.WriteString(`</w:t><w:br w:type="page"/></w:r></w:p>`)
	}
	xmlDoc.WriteString(`</w:body></w:document>`)
	fnXML := `<?xml version="1.0" encoding="UTF-8"?><w:footnotes ` + auditWordNS + `>` +
		`<w:footnote w:id="1"><w:p><w:r><w:t>` + strings.Repeat("F", 1<<20) + `</w:t></w:r></w:p></w:footnote>` +
		`</w:footnotes>`
	raw := buildStoredZipParts(t, map[string]string{
		"word/document.xml":  xmlDoc.String(),
		"word/footnotes.xml": fnXML,
	})
	res := assertBoundedExtract(t, "big-pages.docx", raw, maxExtractedText, 0)
	if len(res.Pages[0].Text) == 0 {
		t.Fatal("expected non-empty extracted text")
	}
}

func TestExtractPPTXMultiSlideCumulativeByteCap(t *testing.T) {
	slideBody := strings.Repeat("S", 1<<20)
	noteBody := strings.Repeat("N", 256<<10)
	parts := map[string]string{}
	for i := 1; i <= 12; i++ {
		parts[fmt.Sprintf("ppt/slides/slide%d.xml", i)] = `<?xml version="1.0" encoding="UTF-8"?><p:sld ` + auditPPTXNS + `>` +
			`<a:p><a:r><a:t>` + slideBody + `</a:t></a:r></a:p></p:sld>`
		parts[fmt.Sprintf("ppt/notesSlides/notesSlide%d.xml", i)] = `<?xml version="1.0" encoding="UTF-8"?><p:notes ` + auditPPTXNS + `>` +
			`<a:p><a:r><a:t>` + noteBody + `</a:t></a:r></a:p></p:notes>`
	}
	raw := buildStoredZipParts(t, parts)
	res := assertBoundedExtract(t, "big-deck.pptx", raw, maxExtractedText, 0)
	if len(res.Pages) >= 12 {
		t.Fatalf("expected early stop before all 12 slides, got %d slides", len(res.Pages))
	}
}

func TestResultMarkdownCapsOutputBytes(t *testing.T) {
	chunk := strings.Repeat("M", 1<<20)
	pages := make([]Page, 12)
	for i := range pages {
		pages[i] = Page{N: i + 1, Text: chunk}
	}
	res := &Result{Category: CategoryOffice, Pages: pages}

	start := time.Now()
	md := res.Markdown()
	took := time.Since(start)

	if len(md) == 0 || len(md) > maxExtractedText {
		t.Fatalf("Markdown len = %d, want in (0, %d]", len(md), maxExtractedText)
	}
	if !utf8.ValidString(md) {
		t.Fatal("Markdown returned invalid UTF-8")
	}
	if took > 10*time.Second {
		t.Fatalf("Result.Markdown took %v, want < 10s", took)
	}
}

func TestExtractODFNestedRowAndODPSlideCap(t *testing.T) {
	const payload = 64 << 10
	odtXML := `<?xml version="1.0" encoding="UTF-8"?><office:document-content ` + auditODFNS + `>` +
		`<office:body><office:text><table:table>` +
		strings.Repeat(`<table:table-row>`, 248) +
		`<table:table-cell><text:p>` + strings.Repeat("T", payload) + `</text:p></table:table-cell>` +
		strings.Repeat(`</table:table-row>`, 248) +
		`</table:table></office:text></office:body></office:document-content>`
	assertBoundedExtract(t, "nested-row.odt", buildStoredZipParts(t, map[string]string{"content.xml": odtXML}), payload*2, 32<<20)

	var odpXML strings.Builder
	odpXML.WriteString(`<?xml version="1.0" encoding="UTF-8"?><office:document-content ` + auditODFNS + `><office:body><office:presentation>`)
	for range maxExtractedPages + 500 {
		odpXML.WriteString(`<draw:page draw:name="S"><text:p>x</text:p></draw:page>`)
	}
	odpXML.WriteString(`</office:presentation></office:body></office:document-content>`)
	odpRes := assertBoundedExtract(t, "slides-bomb.odp", buildStoredZipParts(t, map[string]string{"content.xml": odpXML.String()}), maxExtractedText, 0)
	if len(odpRes.Pages) != maxExtractedPages {
		t.Fatalf("ODP slides = %d, want %d", len(odpRes.Pages), maxExtractedPages)
	}
}
