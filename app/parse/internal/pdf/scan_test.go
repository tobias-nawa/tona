// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package pdf

import (
	"bytes"
	"compress/zlib"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

// syntheticScannedJPEG builds a valid single-page PDF containing an embedded JPEG XObject and zero text operators.
func syntheticScannedJPEG(t *testing.T, w, h int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetRGBA(x, y, color.RGBA{R: uint8((x * 7) % 255), G: uint8((y * 5) % 255), B: 180, A: 255})
		}
	}
	var jpg bytes.Buffer
	if err := jpeg.Encode(&jpg, img, &jpeg.Options{Quality: 90}); err != nil {
		t.Fatal(err)
	}
	return buildImagePDF(w, h, "/DCTDecode", "/DeviceRGB", jpg.Bytes())
}

// syntheticScannedFlate builds a valid single-page PDF containing a zlib-compressed RGB XObject and zero text.
func syntheticScannedFlate(t *testing.T, w, h int) []byte {
	t.Helper()
	raw := make([]byte, w*h*3)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y*w + x) * 3
			raw[off] = 40
			raw[off+1] = 120
			raw[off+2] = 200
		}
	}
	var zbuf bytes.Buffer
	zw := zlib.NewWriter(&zbuf)
	if _, err := zw.Write(raw); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buildImagePDF(w, h, "/FlateDecode", "/DeviceRGB", zbuf.Bytes())
}

func buildImagePDF(w, h int, filter, colorSpace string, stream []byte) []byte {
	var b bytes.Buffer
	offsets := []int{}
	addObj := func(fn func(*bytes.Buffer)) {
		offsets = append(offsets, b.Len())
		fmt.Fprintf(&b, "%d 0 obj\n", len(offsets))
		fn(&b)
		b.WriteString("\nendobj\n")
	}
	b.WriteString("%PDF-1.4\n")
	addObj(func(buf *bytes.Buffer) { buf.WriteString("<< /Type /Catalog /Pages 2 0 R >>") })
	addObj(func(buf *bytes.Buffer) { buf.WriteString("<< /Type /Pages /Kids [3 0 R] /Count 1 >>") })
	addObj(func(buf *bytes.Buffer) {
		buf.WriteString("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>")
	})
	addObj(func(buf *bytes.Buffer) {
		fmt.Fprintf(buf, "<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace %s /BitsPerComponent 8 /Filter %s /Length %d >>\nstream\n",
			w, h, colorSpace, filter, len(stream))
		buf.Write(stream)
		buf.WriteString("\nendstream")
	})
	content := "q 595 0 0 842 0 0 cm /Im0 Do Q"
	addObj(func(buf *bytes.Buffer) {
		fmt.Fprintf(buf, "<< /Length %d >>\nstream\n%s\nendstream", len(content), content)
	})
	xref := b.Len()
	fmt.Fprintf(&b, "xref\n0 %d\n0000000000 65535 f \n", len(offsets)+1)
	for _, o := range offsets {
		fmt.Fprintf(&b, "%010d 00000 n \n", o)
	}
	fmt.Fprintf(&b, "trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n", len(offsets)+1, xref)
	return b.Bytes()
}

func TestNeedsOCRPage(t *testing.T) {
	if !NeedsOCRPage("", false) {
		t.Fatal("empty text should require OCR")
	}
	if !NeedsOCRPage("   \n\t ", false) {
		t.Fatal("whitespace-only text should require OCR")
	}
	if NeedsOCRPage("alpha one", false) {
		t.Fatal("short text-only page without images should not require OCR")
	}
	if !NeedsOCRPage("Page 1", true) {
		t.Fatal("image-bearing page with tiny stamp text should require OCR")
	}
	if NeedsOCRPage("Invoice 2026-001 Total 148.50 EUR from Stadtwerke", true) {
		t.Fatal("page with substantial text should not require OCR")
	}
}

func TestPageRenderDimsBounds(t *testing.T) {
	// A4 goes to the document reader at the resolution of its evaluation pages: 200 DPI is 1654 x 2339 px
	if w, h := PageRenderDims(595.28, 841.89); w != 1654 || h != 2339 {
		t.Fatalf("A4 dims = %dx%d, want 1654x2339", w, h)
	}
	if w, h := PageRenderDims(612, 792); w != 1700 || h != 2200 {
		t.Fatalf("Letter dims = %dx%d, want 1700x2200", w, h)
	}
	// A3 would be 3307 px at 200 DPI and is scaled down to the cap
	if w, h := PageRenderDims(841.89, 1190.55); h != maxRenderDim || w >= h {
		t.Fatalf("A3 dims = %dx%d, want the long edge at %d", w, h, maxRenderDim)
	}
	w2, h2 := PageRenderDims(99999999, 99999999)
	if w2 > maxRenderDim || h2 > maxRenderDim || w2 < minRenderDim || h2 < minRenderDim {
		t.Fatalf("hostile dims not clamped: %dx%d", w2, h2)
	}
}

func TestExtractXObjectImagesJPEGAndFlate(t *testing.T) {
	jpgPDF := syntheticScannedJPEG(t, 64, 48)
	imgs := ExtractXObjectImages(jpgPDF)
	if len(imgs) != 1 || imgs[0].Mime != "image/jpeg" || imgs[0].Width != 64 || imgs[0].Height != 48 {
		t.Fatalf("JPEG XObject extraction failed: got %+v", imgs)
	}
	if _, err := jpeg.Decode(bytes.NewReader(imgs[0].Data)); err != nil {
		t.Fatalf("extracted JPEG is invalid: %v", err)
	}

	flatePDF := syntheticScannedFlate(t, 32, 24)
	imgs2 := ExtractXObjectImages(flatePDF)
	if len(imgs2) != 1 || imgs2[0].Mime != "image/png" || imgs2[0].Width != 32 || imgs2[0].Height != 24 {
		t.Fatalf("Flate XObject extraction failed: got %+v", imgs2)
	}
	if _, err := png.Decode(bytes.NewReader(imgs2[0].Data)); err != nil {
		t.Fatalf("extracted PNG is invalid: %v", err)
	}
}

func TestExtractXObjectImagesLinearOnRepeatedSubtype(t *testing.T) {
	const targetSize = 1 << 20
	token := []byte("/Subtype ")
	var buf bytes.Buffer
	buf.Grow(targetSize + len(token))
	buf.WriteString("<<")
	for buf.Len() < targetSize {
		buf.Write(token)
	}

	start := time.Now()
	imgs := ExtractXObjectImages(buf.Bytes())
	elapsed := time.Since(start)
	if len(imgs) != 0 {
		t.Fatalf("expected 0 images, got %d", len(imgs))
	}
	if elapsed >= 200*time.Millisecond {
		t.Fatalf("ExtractXObjectImages took %v on 1 MiB repeated /Subtype; want < 200ms", elapsed)
	}

	// Also verify repeated /Subtype /Image >> stream without endstream stays linear across
	// inputs larger than the per-stream search window (doc.MaxPageImageBytes + 64).
	const streamTargetSize = 4 << 20
	streamToken := []byte("<< /Subtype /Image >> stream ")
	var streamBuf bytes.Buffer
	streamBuf.Grow(streamTargetSize + len(streamToken))
	for streamBuf.Len() < streamTargetSize {
		streamBuf.Write(streamToken)
	}
	start2 := time.Now()
	imgs2 := ExtractXObjectImages(streamBuf.Bytes())
	elapsed2 := time.Since(start2)
	if len(imgs2) != 0 {
		t.Fatalf("expected 0 images for unterminated streams, got %d", len(imgs2))
	}
	if elapsed2 >= 200*time.Millisecond {
		t.Fatalf("ExtractXObjectImages took %v on 4 MiB unterminated streams; want < 200ms", elapsed2)
	}

	// Verify an "endstream" marker straddling the watermark boundary past 2 MiB is still extracted.
	jpgPDF := syntheticScannedJPEG(t, 64, 48)
	endstreamIdx := bytes.Index(jpgPDF, []byte("endstream"))
	if endstreamIdx < 0 {
		t.Fatal("syntheticScannedJPEG missing endstream marker")
	}
	// Place the valid JPEG so its endstream starts 4 bytes before the first stream's searchEnd.
	firstSearchEnd := len(streamToken) + doc.MaxPageImageBytes + 64
	padLen := firstSearchEnd - 4 - len(streamToken) - endstreamIdx
	if padLen <= 0 {
		t.Fatalf("unexpected padLen=%d", padLen)
	}
	var boundaryBuf bytes.Buffer
	boundaryBuf.Grow(len(streamToken) + padLen + len(jpgPDF))
	boundaryBuf.Write(streamToken)
	boundaryBuf.Write(bytes.Repeat([]byte(" "), padLen))
	boundaryBuf.Write(jpgPDF)
	imgs3 := ExtractXObjectImages(boundaryBuf.Bytes())
	if len(imgs3) != 1 || imgs3[0].Mime != "image/jpeg" || imgs3[0].Width != 64 || imgs3[0].Height != 48 {
		t.Fatalf("JPEG past 2 MiB watermark boundary not extracted: got %d images", len(imgs3))
	}
}
