// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"io"
	"strings"
	"testing"
	"unicode/utf8"
)

func buildTestZip(t *testing.T, parts map[string]string) []byte {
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

func TestExtractDOCXHeadingsTablesAndFootnotes(t *testing.T) {
	docXML := `<?xml version="1.0" encoding="UTF-8"?>` +
		`<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>` +
		`<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Quarterly Report</w:t></w:r></w:p>` +
		`<w:p><w:r><w:t>Revenue grew steadily.</w:t></w:r><w:r><w:footnoteReference w:id="1"/></w:r></w:p>` +
		`<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Region</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Amount</w:t></w:r></w:p></w:tc></w:tr>` +
		`<w:tr><w:tc><w:p><w:r><w:t>EU</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>120.00</w:t></w:r></w:p></w:tc></w:tr></w:tbl>` +
		`<w:p><w:r><w:br w:type="page"/></w:r></w:p>` +
		`<w:p><w:r><w:t>Second page summary</w:t></w:r></w:p>` +
		`</w:body></w:document>`
	fnXML := `<?xml version="1.0" encoding="UTF-8"?>` +
		`<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">` +
		`<w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:t>---</w:t></w:r></w:p></w:footnote>` +
		`<w:footnote w:id="1"><w:p><w:r><w:t>Audited figures.</w:t></w:r></w:p></w:footnote>` +
		`</w:footnotes>`
	raw := buildTestZip(t, map[string]string{"word/document.xml": docXML, "word/footnotes.xml": fnXML})
	res, err := Extract(context.Background(), "report.docx", raw)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Pages) != 2 {
		t.Fatalf("expected 2 pages, got %d", len(res.Pages))
	}
	p1 := res.Pages[0].Text
	if !strings.Contains(p1, "# Quarterly Report") || !strings.Contains(p1, "| Region | Amount |") || !strings.Contains(p1, "[1]") {
		t.Fatalf("unexpected page 1:\n%s", p1)
	}
	p2 := res.Pages[1].Text
	if !strings.Contains(p2, "Second page summary") || !strings.Contains(p2, "Audited figures.") {
		t.Fatalf("unexpected page 2:\n%s", p2)
	}
}

func TestExtractPPTXOrderAndSpeakerNotes(t *testing.T) {
	slide := func(txt string) string {
		return `<?xml version="1.0"?><p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>` + txt + `</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>`
	}
	raw := buildTestZip(t, map[string]string{
		"ppt/slides/slide10.xml":           slide("Closing Slide"),
		"ppt/slides/slide2.xml":            slide("Middle Slide"),
		"ppt/slides/slide1.xml":            slide("Opening Slide"),
		"ppt/slides/_rels/slide1.xml.rels": `<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide1.xml"/></Relationships>`,
		"ppt/notesSlides/notesSlide1.xml":  slide("Remember to pause for questions."),
	})
	res, err := Extract(context.Background(), "deck.pptx", raw)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Pages) != 3 {
		t.Fatalf("expected 3 slides, got %d", len(res.Pages))
	}
	if !strings.Contains(res.Pages[0].Text, "Opening Slide") || !strings.Contains(res.Pages[0].Text, "Remember to pause") {
		t.Fatalf("slide 1 mismatch: %s", res.Pages[0].Text)
	}
	if !strings.Contains(res.Pages[1].Text, "Middle Slide") || !strings.Contains(res.Pages[2].Text, "Closing Slide") {
		t.Fatalf("slides out of numeric order: %+v", res.Pages)
	}
}

func TestExtractODTODSODP(t *testing.T) {
	odtXML := `<?xml version="1.0"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"><office:body><office:text><text:h text:outline-level="2">Lease Terms</text:h><text:p>Monthly rent is 950 EUR.</text:p><table:table><table:table-row><table:table-cell><text:p>Item</text:p></table:table-cell><table:table-cell><text:p>Price</text:p></table:table-cell></table:table-row><table:table-row><table:table-cell><text:p>Parking</text:p></table:table-cell><table:table-cell><text:p>50</text:p></table:table-cell></table:table-row></table:table></office:text></office:body></office:document-content>`
	res, err := Extract(context.Background(), "lease.odt", buildTestZip(t, map[string]string{"content.xml": odtXML}))
	if err != nil || !strings.Contains(res.Pages[0].Text, "## Lease Terms") || !strings.Contains(res.Pages[0].Text, "| Parking | 50 |") {
		t.Fatalf("odt failed: err=%v res=%+v", err, res)
	}

	odsXML := `<?xml version="1.0"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:spreadsheet><table:table table:name="Costs"><table:table-row><table:table-cell office:value-type="string"><text:p>Service</text:p></table:table-cell><table:table-cell office:value-type="string"><text:p>Amount</text:p></table:table-cell></table:table-row><table:table-row><table:table-cell office:value-type="string"><text:p>Compute</text:p></table:table-cell><table:table-cell office:value-type="float" office:value="42.50"><text:p>42.50</text:p></table:table-cell></table:table-row></table:table></office:spreadsheet></office:body></office:document-content>`
	sheets, err := ExtractODSSheets(buildTestZip(t, map[string]string{"content.xml": odsXML}))
	if err != nil || len(sheets) != 1 || len(sheets[0].Rows) != 2 || sheets[0].Rows[1][1] != "42.50" {
		t.Fatalf("ods sheets failed: err=%v sheets=%+v", err, sheets)
	}

	odpXML := `<?xml version="1.0"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:presentation><draw:page draw:name="Intro"><draw:frame><draw:text-box><text:p>Roadmap 2026</text:p></draw:text-box></draw:frame><presentation:notes><draw:frame><draw:text-box><text:p>Mention Q2 target.</text:p></draw:text-box></draw:frame></presentation:notes></draw:page></office:presentation></office:body></office:document-content>`
	odpRes, err := Extract(context.Background(), "talk.odp", buildTestZip(t, map[string]string{"content.xml": odpXML}))
	if err != nil || len(odpRes.Pages) != 1 || !strings.Contains(odpRes.Pages[0].Text, "Roadmap 2026") || !strings.Contains(odpRes.Pages[0].Text, "Mention Q2 target.") {
		t.Fatalf("odp failed: err=%v res=%+v", err, odpRes)
	}
}

func TestExtractRTFUnicodeAndHex(t *testing.T) {
	rtf := `{\rtf1\ansi\uc1{\fonttbl{\f0 Arial;}}{\*\generator SecretTool;}Price: 49\'80\par Caf\u233? and \u-10179?\u-8680?\page Next page}`
	res, err := Extract(context.Background(), "memo.rtf", []byte(rtf))
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Pages) != 2 {
		t.Fatalf("expected 2 pages, got %d (%+v)", len(res.Pages), res.Pages)
	}
	p1 := res.Pages[0].Text
	if strings.Contains(p1, "Arial") || strings.Contains(p1, "SecretTool") {
		t.Fatalf("skipped RTF destination leaked: %q", p1)
	}
	if !strings.Contains(p1, "49\u20ac") || !strings.Contains(p1, "Caf\u00e9") {
		t.Fatalf("expected Euro and accented e in RTF output: %q", p1)
	}
	if res.Pages[1].Text != "Next page" {
		t.Fatalf("unexpected page 2: %q", res.Pages[1].Text)
	}
}

func TestExtractRTFBoundedGroupStack(t *testing.T) {
	deep := `{\rtf1 ` + strings.Repeat("{", 50000) + `DeepText` + strings.Repeat("}", 50000) + ` After}`
	res, err := Extract(context.Background(), "deep.rtf", []byte(deep))
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Pages) != 1 || !strings.Contains(res.Pages[0].Text, "DeepText") || !strings.Contains(res.Pages[0].Text, "After") {
		t.Fatalf("unexpected deep RTF output: %+v", res.Pages)
	}
}

func TestStripRTFRawHighBytesProduceValidUTF8(t *testing.T) {
	var raw bytes.Buffer
	raw.WriteString(`{\rtf1\ansi `)
	for b := 0x80; b <= 0xFF; b++ {
		raw.WriteByte(byte(b))
	}
	raw.WriteByte('}')

	out := stripRTF(raw.Bytes())
	if !utf8.ValidString(out) {
		t.Fatalf("stripRTF returned invalid UTF-8 for raw high bytes")
	}
	if !strings.ContainsRune(out, '\u20ac') || !strings.ContainsRune(out, '\u00fc') || !strings.ContainsRune(out, '\u00ff') {
		t.Fatalf("expected Win-1252 high bytes decoded as Unicode runes, got %q", out)
	}
}

func TestExtractEPUBSpineOrder(t *testing.T) {
	container := `<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>`
	opf := `<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Local AI Handbook</dc:title><dc:creator>Ada</dc:creator></metadata><manifest><item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c1"/><itemref idref="c2"/></spine></package>`
	raw := buildTestZip(t, map[string]string{
		"META-INF/container.xml": container,
		"OEBPS/content.opf":      opf,
		"OEBPS/ch1.xhtml":        `<html><body><h1>Chapter One</h1><p>First chapter text.</p><script>alert(1)</script></body></html>`,
		"OEBPS/ch2.xhtml":        `<html><body><h1>Chapter Two</h1><p>Second chapter text.</p></body></html>`,
	})
	res, err := Extract(context.Background(), "book.epub", raw)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Pages) != 2 {
		t.Fatalf("expected 2 chapters, got %d", len(res.Pages))
	}
	if !strings.Contains(res.Pages[0].Text, "Local AI Handbook") || !strings.Contains(res.Pages[0].Text, "First chapter text.") || strings.Contains(res.Pages[0].Text, "alert") {
		t.Fatalf("bad chapter 1: %s", res.Pages[0].Text)
	}
	if !strings.Contains(res.Pages[1].Text, "Second chapter text.") {
		t.Fatalf("bad chapter 2: %s", res.Pages[1].Text)
	}
}

func TestExtractEMLMultipartAndEncodedHeaders(t *testing.T) {
	b64Body := base64.StdEncoding.EncodeToString([]byte("Invoice attached for March 2026."))
	eml := strings.Join([]string{
		"From: Billing Team <billing@example.com>",
		"To: user@example.com",
		"Date: Tue, 10 Mar 2026 09:30:00 +0100",
		"Subject: =?UTF-8?B?TWFyY2ggSW52b2ljZQ==?=",
		"MIME-Version: 1.0",
		`Content-Type: multipart/mixed; boundary="bnd1"`,
		"",
		"--bnd1",
		"Content-Type: text/plain; charset=utf-8",
		"Content-Transfer-Encoding: base64",
		"",
		b64Body,
		"--bnd1",
		`Content-Type: application/pdf; name="march.pdf"`,
		`Content-Disposition: attachment; filename="march.pdf"`,
		"",
		"%PDF-fake",
		"--bnd1--",
	}, "\r\n")
	res, err := Extract(context.Background(), "mail.eml", []byte(eml))
	if err != nil {
		t.Fatal(err)
	}
	txt := res.Pages[0].Text
	if !strings.Contains(txt, "Subject: March Invoice") || !strings.Contains(txt, "Invoice attached for March 2026.") || !strings.Contains(txt, "march.pdf") {
		t.Fatalf("unexpected eml output:\n%s", txt)
	}
	if res.Meta == nil || res.Meta.Sender != "Billing Team" || res.Meta.DocDate != "2026-03-10" {
		t.Fatalf("unexpected eml meta: %+v", res.Meta)
	}
}

func TestHostileZipBombAndPasswordProtectedOffice(t *testing.T) {
	bombPayload := strings.Repeat("A", 12<<20)
	bombZip := buildTestZip(t, map[string]string{
		"word/document.xml": `<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>` + bombPayload + `</w:t></w:r></w:p></w:body></w:document>`,
	})
	if _, err := Extract(context.Background(), "bomb.docx", bombZip); !errors.Is(err, ErrZipBomb) {
		t.Fatalf("expected ErrZipBomb, got %v", err)
	}

	// Password-protected OOXML stored inside OLE2 EncryptedPackage container
	ole2Enc := append([]byte{}, ole2Magic...)
	ole2Enc = append(ole2Enc, []byte{'E', 0, 'n', 0, 'c', 0, 'r', 0, 'y', 0, 'p', 0, 't', 0, 'e', 0, 'd', 0, 'P', 0, 'a', 0, 'c', 0, 'k', 0, 'a', 0, 'g', 0, 'e', 0}...)
	if _, err := Extract(context.Background(), "secret.docx", ole2Enc); !errors.Is(err, ErrPasswordProtected) {
		t.Fatalf("expected ErrPasswordProtected for OLE2 docx, got %v", err)
	}

	// Password-protected ODT via META-INF/manifest.xml encryption-data
	encODT := buildTestZip(t, map[string]string{
		"META-INF/manifest.xml": `<manifest:manifest><manifest:file-entry manifest:full-path="content.xml"><manifest:encryption-data/></manifest:file-entry></manifest:manifest>`,
		"content.xml":           `encrypted`,
	})
	if _, err := Extract(context.Background(), "secret.odt", encODT); !errors.Is(err, ErrPasswordProtected) {
		t.Fatalf("expected ErrPasswordProtected for encrypted odt, got %v", err)
	}

	// Encrypted ZIP bit flag (bit 0)
	rawZip := buildTestZip(t, map[string]string{"word/document.xml": "<doc/>"})
	// Flip local header and central directory general-purpose bit 0
	if idx := bytes.Index(rawZip, []byte("PK\x03\x04")); idx >= 0 {
		rawZip[idx+6] |= 0x01
	}
	if idx := bytes.Index(rawZip, []byte("PK\x01\x02")); idx >= 0 {
		rawZip[idx+8] |= 0x01
	}
	if _, err := Extract(context.Background(), "zipenc.docx", rawZip); !errors.Is(err, ErrPasswordProtected) {
		t.Fatalf("expected ErrPasswordProtected for encrypted zip flag, got %v", err)
	}
}
