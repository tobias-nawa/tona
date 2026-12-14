// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (linux || darwin || windows) && cgo

package pdf

import (
	"bytes"
	"encoding/base64"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

func TestScanStateSkipsRenderAfterImageBudgetExhausted(t *testing.T) {
	t.Run("stops_on_budget_err_and_skips_xobjects", func(t *testing.T) {
		sample := syntheticScannedJPEG(t, 64, 48)
		xobjs := &lazyXObjects{data: sample, hasImage: true}
		budget := &doc.Budget{}
		res := &doc.Result{Kind: "pdf"}
		state := &scanState{xobjs: xobjs, budget: budget, res: res}

		// 3 pages of 1.8 MiB fit inside 6 MiB; the 4th returns ErrBudget and flips imageExhausted.
		imgBytes := bytes.Repeat([]byte{0xAB}, 1800<<10)
		renderCalls := 0
		for i := range 50 {
			page := doc.Page{N: i + 1}
			state.attachWith(i, &page, func() (ExtractedImage, bool) {
				renderCalls++
				return ExtractedImage{Mime: "image/jpeg", Data: imgBytes}, true
			})
			if !page.NeedsOCR {
				t.Fatalf("page %d: want NeedsOCR=true", i+1)
			}
			if i < 3 && page.ImageBase64 == "" {
				t.Fatalf("page %d: want attached image before budget exhaustion", i+1)
			}
			if i >= 3 && page.ImageBase64 != "" {
				t.Fatalf("page %d: want empty ImageBase64 after budget exhaustion", i+1)
			}
		}
		if renderCalls != 4 {
			t.Fatalf("renderCalls = %d, want 4 (3 accepted + 1 hitting ErrBudget)", renderCalls)
		}
		if xobjs.loaded {
			t.Fatal("expected lazyXObjects not to be loaded after budget exhaustion")
		}
		if !res.Truncated {
			t.Fatal("expected res.Truncated=true after image budget exhaustion")
		}
	})

	t.Run("stops_when_remaining_below_min_threshold", func(t *testing.T) {
		xobjs := &lazyXObjects{hasImage: true}
		budget := &doc.Budget{}
		res := &doc.Result{Kind: "pdf"}
		state := &scanState{xobjs: xobjs, budget: budget, res: res}

		// Leave less than minScannedImageBytes remaining before any render call.
		const chunk = doc.MaxPageImageBytes
		for budget.ImagesRemaining() > chunk {
			if err := budget.Image(chunk); err != nil {
				t.Fatal(err)
			}
		}
		if err := budget.Image(budget.ImagesRemaining() - (minScannedImageBytes - 1)); err != nil {
			t.Fatal(err)
		}

		renderCalls := 0
		for i := range 20 {
			page := doc.Page{N: i + 1}
			state.attachWith(i, &page, func() (ExtractedImage, bool) {
				renderCalls++
				return ExtractedImage{Mime: "image/png", Data: []byte("img")}, true
			})
			if !page.NeedsOCR || page.ImageBase64 != "" {
				t.Fatalf("page %d: unexpected NeedsOCR=%v imgLen=%d", i+1, page.NeedsOCR, len(page.ImageBase64))
			}
		}
		if renderCalls != 0 {
			t.Fatalf("renderCalls = %d, want 0 when ImagesRemaining < %d", renderCalls, minScannedImageBytes)
		}
		if !res.Truncated {
			t.Fatal("expected res.Truncated=true when remaining image budget is below threshold")
		}
	})
}

func syntheticMultiPageNoisyScannedPDF(t *testing.T, pages int) []byte {
	t.Helper()
	const w, h = 640, 880
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	state := uint32(0x12345678)
	for y := range h {
		for x := range w {
			state = state*1664525 + 1013904223
			img.SetRGBA(x, y, color.RGBA{
				R: uint8(state >> 24),
				G: uint8(state >> 16),
				B: uint8(state >> 8),
				A: 255,
			})
		}
	}
	var jpg bytes.Buffer
	if err := jpeg.Encode(&jpg, img, &jpeg.Options{Quality: 92}); err != nil {
		t.Fatal(err)
	}
	stream := jpg.Bytes()

	var b bytes.Buffer
	offsets := []int{}
	addObj := func(fn func(*bytes.Buffer)) {
		offsets = append(offsets, b.Len())
		fmt.Fprintf(&b, "%d 0 obj\n", len(offsets))
		fn(&b)
		b.WriteString("\nendobj\n")
	}
	b.WriteString("%PDF-1.4\n")
	kids := make([]string, pages)
	for i := range pages {
		kids[i] = fmt.Sprintf("%d 0 R", 5+i)
	}
	addObj(func(buf *bytes.Buffer) { buf.WriteString("<< /Type /Catalog /Pages 2 0 R >>") })
	addObj(func(buf *bytes.Buffer) {
		fmt.Fprintf(buf, "<< /Type /Pages /Kids [%s] /Count %d >>", strings.Join(kids, " "), pages)
	})
	addObj(func(buf *bytes.Buffer) {
		fmt.Fprintf(buf, "<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length %d >>\nstream\n",
			w, h, len(stream))
		buf.Write(stream)
		buf.WriteString("\nendstream")
	})
	content := "q 595 0 0 842 0 0 cm /Im0 Do Q"
	addObj(func(buf *bytes.Buffer) {
		fmt.Fprintf(buf, "<< /Length %d >>\nstream\n%s\nendstream", len(content), content)
	})
	for range pages {
		addObj(func(buf *bytes.Buffer) {
			buf.WriteString("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /XObject << /Im0 3 0 R >> >> /Contents 4 0 R >>")
		})
	}
	xref := b.Len()
	fmt.Fprintf(&b, "xref\n0 %d\n0000000000 65535 f \n", len(offsets)+1)
	for _, o := range offsets {
		fmt.Fprintf(&b, "%010d 00000 n \n", o)
	}
	fmt.Fprintf(&b, "trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n", len(offsets)+1, xref)
	return b.Bytes()
}

func TestParseMultiPageScannedPDFStopsRenderingAtImageBudget(t *testing.T) {
	const totalPages = 25
	data := syntheticMultiPageNoisyScannedPDF(t, totalPages)

	start := time.Now()
	res, err := Parse(data, soon())
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}
	if elapsed > 20*time.Second {
		t.Fatalf("Parse took %v, want < 20s", elapsed)
	}
	if len(res.Pages) != totalPages {
		t.Fatalf("pages = %d, want %d", len(res.Pages), totalPages)
	}
	if !res.Truncated {
		t.Fatal("expected res.Truncated=true after exhausting scanned image budget")
	}
	withImg, withoutImg, totalRaw := 0, 0, 0
	for _, p := range res.Pages {
		if !p.NeedsOCR {
			t.Fatalf("page %d: expected NeedsOCR=true", p.N)
		}
		if p.ImageBase64 != "" {
			raw, derr := base64.StdEncoding.DecodeString(p.ImageBase64)
			if derr != nil {
				t.Fatalf("page %d invalid base64: %v", p.N, derr)
			}
			totalRaw += len(raw)
			withImg++
		} else {
			withoutImg++
		}
	}
	if withImg == 0 || withoutImg == 0 {
		t.Fatalf("expected some attached images and some skipped pages, got with=%d without=%d", withImg, withoutImg)
	}
	if totalRaw > doc.MaxImageBytes {
		t.Fatalf("total raw image bytes = %d, want <= %d", totalRaw, doc.MaxImageBytes)
	}
}
