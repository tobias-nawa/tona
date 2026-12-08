// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"image"
	"image/color"
	"image/gif"
	"io"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

type fakeAudioTranscriber struct {
	text string
	err  error
}

func (f *fakeAudioTranscriber) TranscribeAudio(_ context.Context, _, _ string, _ []byte) (string, error) {
	return f.text, f.err
}

type contextCaptureOCR struct {
	lastNote string
	output   string
}

func (c *contextCaptureOCR) OCRPage(_ context.Context, _ string, _ []byte) (string, error) {
	return c.output, nil
}

func (c *contextCaptureOCR) OCRPageWithContext(_ context.Context, _ string, _ []byte, note string) (string, error) {
	c.lastNote = note
	return c.output, nil
}

func buildDocZip(t *testing.T, parts map[string]string) []byte {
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

func TestIngestUniversalOfficeAndXRechnung(t *testing.T) {
	st := mustOpen(t)
	docx := buildDocZip(t, map[string]string{
		"word/document.xml": `<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Invoice March 2026</w:t></w:r></w:p><w:p><w:r><w:t>From: Studio North</w:t></w:r></w:p><w:p><w:r><w:t>Date: 2026-03-05</w:t></w:r></w:p><w:p><w:r><w:t>Total: 320.00 EUR</w:t></w:r></w:p></w:body></w:document>`,
	})
	doc, err := st.Ingest(context.Background(), "studio.docx", docx, nil)
	if err != nil || doc.State != StateNeedsYou || doc.DocType != "Invoice" || doc.Sender != "Studio North" {
		t.Fatalf("docx ingest failed: err=%v doc=%+v", err, doc)
	}

	cii := `<?xml version="1.0"?><rsm:CrossIndustryInvoice xmlns:rsm="urn:un:unece:uncefact:data:standard:CrossIndustryInvoice:100" xmlns:ram="urn:un:unece:uncefact:data:standard:ReusableAggregateBusinessInformationEntity:100" xmlns:udt="urn:un:unece:uncefact:data:standard:UnqualifiedDataType:100"><rsm:ExchangedDocument><ram:ID>XR-77</ram:ID><ram:IssueDateTime><udt:DateTimeString format="102">20260401</udt:DateTimeString></ram:IssueDateTime></rsm:ExchangedDocument><rsm:SupplyChainTradeTransaction><ram:ApplicableHeaderTradeAgreement><ram:SellerTradeParty><ram:Name>Alpine Power AG</ram:Name></ram:SellerTradeParty></ram:ApplicableHeaderTradeAgreement><ram:ApplicableHeaderTradeSettlement><ram:InvoiceCurrencyCode>EUR</ram:InvoiceCurrencyCode><ram:SpecifiedTradePaymentTerms><ram:DueDateDateTime><udt:DateTimeString format="102">20260501</udt:DateTimeString></ram:DueDateDateTime></ram:SpecifiedTradePaymentTerms><ram:SpecifiedTradeSettlementHeaderMonetarySummation><ram:DuePayableAmount>199.50</ram:DuePayableAmount></ram:SpecifiedTradeSettlementHeaderMonetarySummation></ram:ApplicableHeaderTradeSettlement></rsm:SupplyChainTradeTransaction></rsm:CrossIndustryInvoice>`
	xmlDoc, err := st.Ingest(context.Background(), "einvoice.xml", []byte(cii), nil)
	if err != nil || xmlDoc.State != StateNeedsYou || xmlDoc.DocType != "Invoice" {
		t.Fatalf("xrechnung ingest failed: err=%v doc=%+v", err, xmlDoc)
	}
	if xmlDoc.Sender != "Alpine Power AG" || xmlDoc.Amount != "199.50" || xmlDoc.Deadline != "2026-05-01" {
		t.Fatalf("xrechnung fields mismatch: %+v", xmlDoc)
	}
}

func TestIngestODSTabularAndSVG(t *testing.T) {
	st := mustOpen(t)
	ods := buildDocZip(t, map[string]string{
		"content.xml": `<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:spreadsheet><table:table table:name="Bill"><table:table-row><table:table-cell office:value-type="string"><text:p>Service</text:p></table:table-cell><table:table-cell office:value-type="string"><text:p>Amount</text:p></table:table-cell></table:table-row><table:table-row><table:table-cell office:value-type="string"><text:p>Storage</text:p></table:table-cell><table:table-cell office:value-type="float" office:value="25.00"><text:p>25.00</text:p></table:table-cell></table:table-row><table:table-row><table:table-cell office:value-type="string"><text:p>Bandwidth</text:p></table:table-cell><table:table-cell office:value-type="float" office:value="15.00"><text:p>15.00</text:p></table:table-cell></table:table-row></table:table></office:spreadsheet></office:body></office:document-content>`,
	})
	odsDoc, err := st.Ingest(context.Background(), "hetzner-bill.ods", ods, nil)
	if err != nil || odsDoc.State != StateNeedsYou || len(odsDoc.LineItems) != 2 || odsDoc.Amount != "40.00" {
		t.Fatalf("ods tabular ingest failed: err=%v doc=%+v", err, odsDoc)
	}

	svgDoc, err := st.Ingest(context.Background(), "chart.svg", []byte(`<svg xmlns="http://www.w3.org/2000/svg"><title>Sales Q1</title><text>Total 500 EUR</text></svg>`), nil)
	if err != nil || svgDoc.State != StateNeedsYou || svgDoc.OCRStatus != "" || !strings.Contains(svgDoc.Pages[0].Text, "Sales Q1") {
		t.Fatalf("svg ingest failed: err=%v doc=%+v", err, svgDoc)
	}
}

func TestIngestAnimatedGIFPassesContextToOCR(t *testing.T) {
	st := mustOpen(t)
	ocr := &contextCaptureOCR{output: "<doctag><text>Frame sequence confirmed</text></doctag>"}
	st.OCR = ocr

	pal := color.Palette{color.RGBA{255, 255, 255, 255}, color.RGBA{0, 0, 0, 255}}
	anim := &gif.GIF{Config: image.Config{Width: 16, Height: 16, ColorModel: pal}}
	for i := 0; i < 5; i++ {
		anim.Image = append(anim.Image, image.NewPaletted(image.Rect(0, 0, 16, 16), pal))
		anim.Delay = append(anim.Delay, 20)
	}
	var buf bytes.Buffer
	if err := gif.EncodeAll(&buf, anim); err != nil {
		t.Fatal(err)
	}
	doc, err := st.Ingest(context.Background(), "demo.gif", buf.Bytes(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc.OCRStatus != OCRStatusCompleted {
		t.Fatalf("expected OCR completed, got %q", doc.OCRStatus)
	}
	if !strings.Contains(ocr.lastNote, "Animated GIF (5 frames, 1.0s): contact sheet of 4 evenly spaced frames") {
		t.Fatalf("OCR did not receive animated GIF context note: %q", ocr.lastNote)
	}
	if !strings.Contains(doc.Pages[0].Text, "Frame sequence confirmed") || !strings.Contains(doc.Pages[0].Text, "Animated GIF (5 frames") {
		t.Fatalf("expected note + OCR text on page: %q", doc.Pages[0].Text)
	}
}

func TestIngestAudioOfflineFallbackAndOnlineRetry(t *testing.T) {
	st := mustOpen(t)
	st.Transcriber = &fakeAudioTranscriber{err: engine.ErrAudioUnavailable}

	doc, err := st.Ingest(context.Background(), "standup.opus", []byte("OggS-fake-opus"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc.State != StateFailed || !strings.Contains(strings.ToLower(doc.ErrorReason), "transcription") {
		t.Fatalf("expected failed audio doc with clear offline message, got %+v", doc)
	}

	st.Transcriber = &fakeAudioTranscriber{text: "# Transcript: standup\n\n- (0:02) Ship universal formats by Friday."}
	retried, err := st.Retry(context.Background(), doc.ID, nil)
	if err != nil {
		t.Fatal(err)
	}
	if retried.State != StateNeedsYou || !strings.Contains(retried.Pages[0].Text, "Ship universal formats by Friday.") {
		t.Fatalf("audio retry failed: %+v", retried)
	}
}

func TestIngestPasswordProtectedOfficeFailsClearly(t *testing.T) {
	st := mustOpen(t)
	ole2 := append([]byte{0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1},
		[]byte{'E', 0, 'n', 0, 'c', 0, 'r', 0, 'y', 0, 'p', 0, 't', 0, 'e', 0, 'd', 0, 'P', 0, 'a', 0, 'c', 0, 'k', 0, 'a', 0, 'g', 0, 'e', 0}...)
	doc, err := st.Ingest(context.Background(), "locked.docx", ole2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc.State != StateFailed || !strings.Contains(doc.ErrorReason, "Password-protected file") {
		t.Fatalf("expected clear password-protected error, got %+v", doc)
	}
	if errors.Is(err, ErrNotFound) {
		t.Fatal("unexpected ErrNotFound")
	}
}

type recordingParser struct {
	calls []parseclient.Kind
	fn    func(kind parseclient.Kind, data []byte) (*parseclient.Result, error)
}

func (r *recordingParser) Parse(_ context.Context, kind parseclient.Kind, data []byte) (*parseclient.Result, error) {
	r.calls = append(r.calls, kind)
	return r.fn(kind, data)
}

func TestIngestRoutesOfficeThroughSandboxedParserFirst(t *testing.T) {
	st := mustOpen(t)
	mp := &recordingParser{
		fn: func(kind parseclient.Kind, _ []byte) (*parseclient.Result, error) {
			return &parseclient.Result{
				Kind:  string(kind),
				Pages: []parseclient.Page{{N: 1, Text: "Sandboxed output for " + string(kind)}},
			}, nil
		},
	}

	cases := []struct {
		file string
		want parseclient.Kind
	}{
		{"memo.docx", parseclient.DOCX},
		{"report.xlsx", parseclient.XLSX},
		{"sheet.ods", parseclient.ODS},
		{"book.epub", parseclient.EPUB},
		{"note.rtf", parseclient.RTF},
	}
	for _, tc := range cases {
		doc, err := st.Ingest(context.Background(), tc.file, []byte("stub-bytes"), mp)
		if err != nil {
			t.Fatalf("ingest %s: %v", tc.file, err)
		}
		if doc.State != StateNeedsYou || len(doc.Pages) == 0 || !strings.Contains(doc.Pages[0].Text, "Sandboxed output for "+string(tc.want)) {
			t.Fatalf("%s did not use sandboxed parser output: %+v", tc.file, doc)
		}
	}
	if len(mp.calls) != len(cases) {
		t.Fatalf("parser called %d times, want %d: %v", len(mp.calls), len(cases), mp.calls)
	}
	for i, tc := range cases {
		if mp.calls[i] != tc.want {
			t.Fatalf("call %d kind = %q, want %q", i, mp.calls[i], tc.want)
		}
	}

	// Unsupported format (.eml) must bypass Parser.Parse and use pure-Go extract.
	eml := "From: Alice <alice@example.com>\r\nSubject: Hello\r\n\r\nBody text."
	emlDoc, err := st.Ingest(context.Background(), "mail.eml", []byte(eml), mp)
	if err != nil || emlDoc.State != StateNeedsYou || len(mp.calls) != len(cases) {
		t.Fatalf("eml should not invoke parser: err=%v calls=%d doc=%+v", err, len(mp.calls), emlDoc)
	}

	// ErrNoSandbox falls back to hardened pure-Go extract.
	noSandbox := &recordingParser{
		fn: func(_ parseclient.Kind, _ []byte) (*parseclient.Result, error) {
			return nil, parseclient.ErrNoSandbox
		},
	}
	docx := buildDocZip(t, map[string]string{
		"word/document.xml": `<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Fallback OK</w:t></w:r></w:p></w:body></w:document>`,
	})
	fbDoc, err := st.Ingest(context.Background(), "fallback.docx", docx, noSandbox)
	if err != nil || fbDoc.State != StateNeedsYou || !strings.Contains(fbDoc.Pages[0].Text, "Fallback OK") {
		t.Fatalf("ErrNoSandbox fallback failed: err=%v doc=%+v", err, fbDoc)
	}
}
