// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (linux || darwin || windows) && cgo

package integration

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	_ "image/png"
	"testing"
)

func buildScannedPDFForSandbox(t *testing.T) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 96, 128))
	for y := 0; y < 128; y++ {
		for x := 0; x < 96; x++ {
			img.SetRGBA(x, y, color.RGBA{R: 220, G: 220, B: 230, A: 255})
		}
	}
	var jpg bytes.Buffer
	if err := jpeg.Encode(&jpg, img, &jpeg.Options{Quality: 85}); err != nil {
		t.Fatal(err)
	}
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
		fmt.Fprintf(buf, "<< /Type /XObject /Subtype /Image /Width 96 /Height 128 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length %d >>\nstream\n", jpg.Len())
		buf.Write(jpg.Bytes())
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

func TestScannedPDFRendersImageInsideSandbox(t *testing.T) {
	bin := parserBinary(t, false)
	o := start(t, bin, buildScannedPDFForSandbox(t), "--kind", "pdf")
	if o.code != 0 || o.signaled {
		t.Fatalf("tona-parse failed inside sandbox on scanned PDF: %v", o)
	}
	var res struct {
		Kind  string `json:"kind"`
		Pages []struct {
			N           int    `json:"n"`
			NeedsOCR    bool   `json:"needs_ocr"`
			ImageMime   string `json:"image_mime"`
			ImageBase64 string `json:"image_base64"`
		} `json:"pages"`
	}
	if err := json.Unmarshal([]byte(o.stdout), &res); err != nil {
		t.Fatalf("invalid JSON from tona-parse: %v\n%s", err, o.stdout)
	}
	if len(res.Pages) != 1 || !res.Pages[0].NeedsOCR {
		t.Fatalf("expected 1 NeedsOCR page, got %+v", res.Pages)
	}
	raw, err := base64.StdEncoding.DecodeString(res.Pages[0].ImageBase64)
	if err != nil || len(raw) == 0 {
		t.Fatalf("invalid base64 image: err=%v len=%d", err, len(raw))
	}
	if _, _, err := image.DecodeConfig(bytes.NewReader(raw)); err != nil {
		t.Fatalf("rendered sandbox page image is not decodable: %v", err)
	}
}
