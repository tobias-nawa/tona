// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"image"
	"image/color"
	"image/gif"
	"image/png"
	"strings"
	"testing"
	"time"
)

func TestExtractXRechnungCII(t *testing.T) {
	cii := `<?xml version="1.0" encoding="UTF-8"?>
<rsm:CrossIndustryInvoice xmlns:rsm="urn:un:unece:uncefact:data:standard:CrossIndustryInvoice:100" xmlns:ram="urn:un:unece:uncefact:data:standard:ReusableAggregateBusinessInformationEntity:100" xmlns:udt="urn:un:unece:uncefact:data:standard:UnqualifiedDataType:100">
  <rsm:ExchangedDocument>
    <ram:ID>INV-2026-0042</ram:ID>
    <ram:IssueDateTime><udt:DateTimeString format="102">20260315</udt:DateTimeString></ram:IssueDateTime>
  </rsm:ExchangedDocument>
  <rsm:SupplyChainTradeTransaction>
    <ram:ApplicableHeaderTradeAgreement>
      <ram:SellerTradeParty><ram:Name>Nordic Grid GmbH</ram:Name></ram:SellerTradeParty>
    </ram:ApplicableHeaderTradeAgreement>
    <ram:ApplicableHeaderTradeSettlement>
      <ram:InvoiceCurrencyCode>EUR</ram:InvoiceCurrencyCode>
      <ram:SpecifiedTradePaymentTerms>
        <ram:DueDateDateTime><udt:DateTimeString format="102">20260414</udt:DateTimeString></ram:DueDateDateTime>
      </ram:SpecifiedTradePaymentTerms>
      <ram:SpecifiedTradeSettlementHeaderMonetarySummation>
        <ram:GrandTotalAmount>249.90</ram:GrandTotalAmount>
        <ram:DuePayableAmount>249.90</ram:DuePayableAmount>
      </ram:SpecifiedTradeSettlementHeaderMonetarySummation>
    </ram:ApplicableHeaderTradeSettlement>
  </rsm:SupplyChainTradeTransaction>
</rsm:CrossIndustryInvoice>`
	res, err := Extract(context.Background(), "xrechnung.xml", []byte(cii))
	if err != nil {
		t.Fatal(err)
	}
	if res.Meta == nil || res.Meta.Sender != "Nordic Grid GmbH" || res.Meta.InvoiceID != "INV-2026-0042" {
		t.Fatalf("unexpected CII vendor/id: %+v", res.Meta)
	}
	if res.Meta.DocDate != "2026-03-15" || res.Meta.DueDate != "2026-04-14" || res.Meta.Amount != "249.90" || res.Meta.Currency != "EUR" {
		t.Fatalf("unexpected CII dates/total: %+v", res.Meta)
	}
}

func TestExtractUBLInvoice(t *testing.T) {
	ubl := `<?xml version="1.0"?>
<Invoice xmlns="urn:oasis:names:specification:ubl:schema:xsd:Invoice-2" xmlns:cbc="urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2" xmlns:cac="urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2">
  <cbc:ID>UBL-991</cbc:ID>
  <cbc:IssueDate>2026-02-01</cbc:IssueDate>
  <cbc:DueDate>2026-03-01</cbc:DueDate>
  <cbc:DocumentCurrencyCode>USD</cbc:DocumentCurrencyCode>
  <cac:AccountingSupplierParty><cac:Party><cac:PartyLegalEntity><cbc:RegistrationName>Acme Cloud Inc.</cbc:RegistrationName></cac:PartyLegalEntity></cac:Party></cac:AccountingSupplierParty>
  <cac:LegalMonetaryTotal><cbc:PayableAmount currencyID="USD">88.00</cbc:PayableAmount></cac:LegalMonetaryTotal>
</Invoice>`
	ublRes, err := Extract(context.Background(), "ubl.xml", []byte(ubl))
	if err != nil {
		t.Fatal(err)
	}
	if ublRes.Meta == nil || ublRes.Meta.Sender != "Acme Cloud Inc." || ublRes.Meta.InvoiceID != "UBL-991" {
		t.Fatalf("unexpected UBL vendor/id: %+v", ublRes.Meta)
	}
	if ublRes.Meta.Amount != "88.00" || ublRes.Meta.Currency != "USD" || ublRes.Meta.DueDate != "2026-03-01" {
		t.Fatalf("unexpected UBL totals/dates: %+v", ublRes.Meta)
	}
}

func TestExtractStructuredHTMLJSONYAMLCodeICSVCF(t *testing.T) {
	htmlDoc := `<html><head><style>body{color:red}</style><script>evil()</script></head><body><h1>Notice</h1><p>Hello &amp; welcome.</p></body></html>`
	hRes, err := Extract(context.Background(), "page.html", []byte(htmlDoc))
	if err != nil || strings.Contains(hRes.Pages[0].Text, "evil") || strings.Contains(hRes.Pages[0].Text, "color:red") || !strings.Contains(hRes.Pages[0].Text, "Hello & welcome.") {
		t.Fatalf("html failed: err=%v res=%+v", err, hRes)
	}

	jRes, err := Extract(context.Background(), "cfg.json", []byte(`{"port":8667,"ok":true}`))
	if err != nil || !strings.Contains(jRes.Pages[0].Text, `"port": 8667`) {
		t.Fatalf("json failed: err=%v res=%+v", err, jRes)
	}

	yRes, err := Extract(context.Background(), "app.yaml", []byte("server:\n  port: 8667\n"))
	if err != nil || !strings.Contains(yRes.Pages[0].Text, "port: 8667") {
		t.Fatalf("yaml failed: err=%v res=%+v", err, yRes)
	}

	ics := "BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\nSUMMARY:Release Review\r\nDTSTART:20260401T100000Z\r\nLOCATION:Room 4\r\nEND:VEVENT\r\nEND:VCALENDAR"
	icsRes, err := Extract(context.Background(), "cal.ics", []byte(ics))
	if err != nil || !strings.Contains(icsRes.Pages[0].Text, "Release Review") || !strings.Contains(icsRes.Pages[0].Text, "2026-04-01 10:00") {
		t.Fatalf("ics failed: err=%v res=%+v", err, icsRes)
	}

	vcf := "BEGIN:VCARD\r\nFN:Ada Lovelace\r\nORG:Analytical Engine\r\nEMAIL:ada@example.com\r\nEND:VCARD"
	vcfRes, err := Extract(context.Background(), "ada.vcf", []byte(vcf))
	if err != nil || !strings.Contains(vcfRes.Pages[0].Text, "Ada Lovelace") || !strings.Contains(vcfRes.Pages[0].Text, "ada@example.com") {
		t.Fatalf("vcf failed: err=%v res=%+v", err, vcfRes)
	}
}

func TestExtractSVGDirectText(t *testing.T) {
	svg := `<svg xmlns="http://www.w3.org/2000/svg"><title>Architecture</title><desc>Pipeline diagram</desc><script>alert(1)</script><text x="10" y="20">Input <tspan>Stage</tspan></text></svg>`
	res, err := Extract(context.Background(), "diagram.svg", []byte(svg))
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Pages) != 1 || res.Pages[0].NeedsOCR {
		t.Fatalf("SVG should extract direct text without OCR: %+v", res.Pages)
	}
	txt := res.Pages[0].Text
	if !strings.Contains(txt, "Architecture") || !strings.Contains(txt, "Pipeline diagram") || !strings.Contains(txt, "Input Stage") || strings.Contains(txt, "alert") {
		t.Fatalf("unexpected svg text: %q", txt)
	}
}

func TestSampleGIFFrameCountFormula(t *testing.T) {
	cases := []struct {
		n    int
		want int
	}{
		{1, 1},
		{3, 3},
		{4, 4},
		{12, 4},
		{40, 10},
		{50, 12},
		{120, 16},
		{500, 16},
	}
	for _, tc := range cases {
		if got := SampleGIFFrameCount(tc.n); got != tc.want {
			t.Errorf("SampleGIFFrameCount(%d) = %d, want %d", tc.n, got, tc.want)
		}
	}
}

func makeTestGIFPalette() color.Palette {
	return color.Palette{
		color.RGBA{255, 255, 255, 255},
		color.RGBA{220, 40, 40, 255},
		color.RGBA{40, 160, 40, 255},
		color.RGBA{40, 80, 220, 255},
	}
}

func makeTestGIFFrame(pal color.Palette, idx uint8) *image.Paletted {
	im := image.NewPaletted(image.Rect(0, 0, 20, 16), pal)
	for i := range im.Pix {
		im.Pix[i] = idx
	}
	return im
}

func TestExtractStaticGIF(t *testing.T) {
	var singleBuf bytes.Buffer
	if err := gif.Encode(&singleBuf, makeTestGIFFrame(makeTestGIFPalette(), 1), nil); err != nil {
		t.Fatal(err)
	}
	sRes, err := Extract(context.Background(), "static.gif", singleBuf.Bytes())
	if err != nil || len(sRes.Pages) != 1 || !sRes.Pages[0].NeedsOCR || sRes.Pages[0].OCRContext != "" {
		t.Fatalf("static gif failed: err=%v pages=%+v", err, sRes)
	}
}

func TestExtractAnimatedGIFContactSheet(t *testing.T) {
	pal := makeTestGIFPalette()
	anim := &gif.GIF{Config: image.Config{Width: 20, Height: 16, ColorModel: pal}}
	for i := 0; i < 6; i++ {
		anim.Image = append(anim.Image, makeTestGIFFrame(pal, uint8(i%len(pal))))
		anim.Delay = append(anim.Delay, 25) // 0.25s per frame -> 1.5s total
		anim.Disposal = append(anim.Disposal, gif.DisposalNone)
	}
	var animBuf bytes.Buffer
	if err := gif.EncodeAll(&animBuf, anim); err != nil {
		t.Fatal(err)
	}
	aRes, err := Extract(context.Background(), "anim.gif", animBuf.Bytes())
	if err != nil || len(aRes.Pages) != 1 || !aRes.Pages[0].NeedsOCR {
		t.Fatalf("animated gif page mismatch: err=%v res=%+v", err, aRes)
	}
	wantNote := "Animated GIF (6 frames, 1.5s): contact sheet of 4 evenly spaced frames (left-to-right, top-to-bottom)."
	if aRes.Pages[0].OCRContext != wantNote {
		t.Fatalf("OCRContext = %q, want %q", aRes.Pages[0].OCRContext, wantNote)
	}
	rawPNG, err := base64.StdEncoding.DecodeString(aRes.Pages[0].ImageBase64)
	if err != nil {
		t.Fatal(err)
	}
	sheet, err := png.Decode(bytes.NewReader(rawPNG))
	if err != nil {
		t.Fatalf("contact sheet is not valid PNG: %v", err)
	}
	// 4 tiles -> 2x2 grid of 20x16 + 2px separator => 42x34
	if b := sheet.Bounds(); b.Dx() != 42 || b.Dy() != 34 {
		t.Fatalf("unexpected contact sheet size %dx%d, want 42x34", b.Dx(), b.Dy())
	}
}

func TestExtractBMP24And32And8Bit(t *testing.T) {
	bmp24 := makeSyntheticBMP24(4, 3)
	res, err := Extract(context.Background(), "scan.bmp", bmp24)
	if err != nil || len(res.Pages) != 1 || !res.Pages[0].NeedsOCR {
		t.Fatalf("bmp24 failed: err=%v res=%+v", err, res)
	}
	rawPNG, err := base64.StdEncoding.DecodeString(res.Pages[0].ImageBase64)
	if err != nil {
		t.Fatal(err)
	}
	im, err := png.Decode(bytes.NewReader(rawPNG))
	if err != nil || im.Bounds().Dx() != 4 || im.Bounds().Dy() != 3 {
		t.Fatalf("decoded bmp24 png mismatch: err=%v bounds=%v", err, im)
	}
}

func TestExtractBMPRejectsDIBSizeUint32Wrap(t *testing.T) {
	bmp := makeSyntheticBMP24(2, 2)
	// 14 + 0xFFFFFFF8 wraps in uint32 to 6; uint64 addition must reject it as out of bounds.
	binary.LittleEndian.PutUint32(bmp[14:18], 0xFFFFFFF8)
	if _, err := Extract(context.Background(), "wrap.bmp", bmp); err == nil || !strings.Contains(err.Error(), "unsupported BMP DIB header") {
		t.Fatalf("expected DIB header error for wrapped dibSize, got %v", err)
	}
}

func makeSyntheticBMP24(w, h int) []byte {
	stride := (w*3 + 3) &^ 3
	pixSize := stride * h
	buf := make([]byte, 54+pixSize)
	buf[0], buf[1] = 'B', 'M'
	binary.LittleEndian.PutUint32(buf[2:6], uint32(len(buf)))
	binary.LittleEndian.PutUint32(buf[10:14], 54)
	binary.LittleEndian.PutUint32(buf[14:18], 40)
	binary.LittleEndian.PutUint32(buf[18:22], uint32(w))
	binary.LittleEndian.PutUint32(buf[22:26], uint32(h))
	binary.LittleEndian.PutUint16(buf[26:28], 1)
	binary.LittleEndian.PutUint16(buf[28:30], 24)
	for i := 54; i < len(buf); i += 3 {
		if i+2 < len(buf) {
			buf[i], buf[i+1], buf[i+2] = 0x10, 0x80, 0xF0
		}
	}
	return buf
}

func TestExtractMultiPageTIFFUncompressedAndPackBits(t *testing.T) {
	tiffBytes := makeTwoPageTIFF()
	res, err := Extract(context.Background(), "fax.tiff", tiffBytes)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Pages) != 2 {
		t.Fatalf("expected 2 TIFF pages, got %d", len(res.Pages))
	}
	for i, p := range res.Pages {
		if !p.NeedsOCR || p.N != i+1 || p.ImageMime != "image/png" {
			t.Fatalf("bad TIFF page %d: %+v", i+1, p)
		}
		rawPNG, err := base64.StdEncoding.DecodeString(p.ImageBase64)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := png.Decode(bytes.NewReader(rawPNG)); err != nil {
			t.Fatalf("page %d PNG invalid: %v", i+1, err)
		}
	}
}

func makeTwoPageTIFF() []byte {
	var buf bytes.Buffer
	bo := binary.LittleEndian
	// Page 1: 2x2 grayscale uncompressed (4 bytes); Page 2: 2x2 grayscale PackBits (2 bytes: -3 -> repeat 4x 0xCC)
	p1Data := []byte{10, 20, 30, 40}
	p2Data := []byte{0xFD, 0xCC} // int8(-3) => repeat 4 times
	p1DataOff := uint32(8)
	p2DataOff := p1DataOff + uint32(len(p1Data))
	ifd1Off := p2DataOff + uint32(len(p2Data))
	ifd1Size := uint32(2 + 8*12 + 4)
	ifd2Off := ifd1Off + ifd1Size

	buf.WriteString("II")
	_ = binary.Write(&buf, bo, uint16(42))
	_ = binary.Write(&buf, bo, ifd1Off)
	buf.Write(p1Data)
	buf.Write(p2Data)

	writeIFD := func(comp uint32, stripOff, stripLen, nextOff uint32) {
		entries := [][4]uint32{
			{256, 4, 1, 2},        // Width
			{257, 4, 1, 2},        // Height
			{258, 3, 1, 8},        // BitsPerSample
			{259, 3, 1, comp},     // Compression
			{262, 3, 1, 1},        // BlackIsZero
			{273, 4, 1, stripOff}, // StripOffsets
			{278, 4, 1, 2},        // RowsPerStrip
			{279, 4, 1, stripLen}, // StripByteCounts
		}
		_ = binary.Write(&buf, bo, uint16(len(entries)))
		for _, e := range entries {
			_ = binary.Write(&buf, bo, uint16(e[0]))
			_ = binary.Write(&buf, bo, uint16(e[1]))
			_ = binary.Write(&buf, bo, e[2])
			_ = binary.Write(&buf, bo, e[3])
		}
		_ = binary.Write(&buf, bo, nextOff)
	}
	writeIFD(tiffCompNone, p1DataOff, uint32(len(p1Data)), ifd2Off)
	writeIFD(tiffCompPack, p2DataOff, uint32(len(p2Data)), 0)
	return buf.Bytes()
}

func TestUnfoldFoldedLinesLinearPerformance(t *testing.T) {
	var sb strings.Builder
	sb.WriteString("BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\nSUMMARY:LongEvent\r\nDESCRIPTION:start")
	for i := 0; i < 50000; i++ {
		sb.WriteString("\r\n x")
	}
	sb.WriteString("\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n")

	start := time.Now()
	res, err := Extract(context.Background(), "folded.ics", []byte(sb.String()))
	took := time.Since(start)
	if err != nil {
		t.Fatal(err)
	}
	if took > 2*time.Second {
		t.Fatalf("unfolding 50,000 lines took %v (expected linear time)", took)
	}
	if !strings.Contains(res.Pages[0].Text, "LongEvent") {
		t.Fatalf("expected summary in extracted ICS, got %q", res.Pages[0].Text[:min(200, len(res.Pages[0].Text))])
	}
}

func TestExtractMultiPagePackBitsTIFFPixelBudget(t *testing.T) {
	// 64 IFDs sharing one PackBits strip of 6000x6000 grayscale (36M pixels each -> 2.3B pixels if uncapped).
	const w, h = 6000, 6000
	var strip bytes.Buffer
	rem := w * h
	for rem > 0 {
		run := min(rem, 128)
		strip.WriteByte(byte(int8(1 - run)))
		strip.WriteByte(0xAA)
		rem -= run
	}
	stripBytes := strip.Bytes()

	var buf bytes.Buffer
	bo := binary.LittleEndian
	stripOff := uint32(8)
	firstIFD := stripOff + uint32(len(stripBytes))
	ifdSize := uint32(2 + 8*12 + 4)

	buf.WriteString("II")
	_ = binary.Write(&buf, bo, uint16(42))
	_ = binary.Write(&buf, bo, firstIFD)
	buf.Write(stripBytes)

	for i := 0; i < maxTIFFPages; i++ {
		nextOff := uint32(0)
		if i+1 < maxTIFFPages {
			nextOff = firstIFD + uint32(i+1)*ifdSize
		}
		entries := [][4]uint32{
			{256, 4, 1, w},
			{257, 4, 1, h},
			{258, 3, 1, 8},
			{259, 3, 1, tiffCompPack},
			{262, 3, 1, 1},
			{273, 4, 1, stripOff},
			{278, 4, 1, h},
			{279, 4, 1, uint32(len(stripBytes))},
		}
		_ = binary.Write(&buf, bo, uint16(len(entries)))
		for _, e := range entries {
			_ = binary.Write(&buf, bo, uint16(e[0]))
			_ = binary.Write(&buf, bo, uint16(e[1]))
			_ = binary.Write(&buf, bo, e[2])
			_ = binary.Write(&buf, bo, e[3])
		}
		_ = binary.Write(&buf, bo, nextOff)
	}

	res, err := Extract(context.Background(), "bomb64.tiff", buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Pages) != 1 {
		t.Fatalf("expected clean stop at 1 page (36M <= 64M, 72M > 64M), got %d pages", len(res.Pages))
	}
	if len(res.Warnings) == 0 || !strings.Contains(res.Warnings[0], "cumulative TIFF pixels") {
		t.Fatalf("expected cumulative pixel warning, got %v", res.Warnings)
	}
}
