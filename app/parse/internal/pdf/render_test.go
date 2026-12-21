// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package pdf

import (
	"bytes"
	"image/jpeg"
	"image/png"
	"math"
	"testing"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

func TestPageRenderDimsWithMax(t *testing.T) {
	cases := []struct {
		name      string
		wPt, hPt  float64
		maxDim    int
		wantW     int
		wantH     int
		wantMaxAt int
	}{
		{name: "a4_default", wPt: 595, hPt: 842, maxDim: 0, wantW: 1131, wantH: 1600, wantMaxAt: doc.DefaultRenderDim},
		// the page render for the document reader: A4 at 200 DPI
		{name: "a4_ocr", wPt: 595.28, hPt: 841.89, maxDim: 2339, wantW: 1654, wantH: 2339, wantMaxAt: 2339},
		{name: "a4_thumb", wPt: 595, hPt: 842, maxDim: 800, wantW: 565, wantH: 800, wantMaxAt: 800},
		{name: "landscape_slide", wPt: 720, hPt: 405, maxDim: 800, wantW: 800, wantH: 450, wantMaxAt: 800},
		{name: "clamp_high", wPt: 612, hPt: 792, maxDim: 5000, wantW: 1855, wantH: 2400, wantMaxAt: doc.MaxRenderDim},
		{name: "clamp_low", wPt: 600, hPt: 600, maxDim: 10, wantW: 64, wantH: 64, wantMaxAt: doc.MinRenderDim},
		{name: "hostile_huge", wPt: 99999999, hPt: 99999999, maxDim: 1600, wantW: 1600, wantH: 1600, wantMaxAt: 1600},
		{name: "degenerate_zero", wPt: 0, hPt: 0, maxDim: 800, wantW: 565, wantH: 800, wantMaxAt: 800},
		{name: "degenerate_nan", wPt: math.NaN(), hPt: math.Inf(1), maxDim: 800, wantW: 565, wantH: 800, wantMaxAt: 800},
		{name: "extreme_banner", wPt: 100000, hPt: 1, maxDim: 1600, wantW: 1600, wantH: 1, wantMaxAt: 1600},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			w, h := PageRenderDimsWithMax(tc.wPt, tc.hPt, tc.maxDim)
			if w != tc.wantW || h != tc.wantH {
				t.Fatalf("PageRenderDimsWithMax(%v, %v, %d) = %dx%d, want %dx%d",
					tc.wPt, tc.hPt, tc.maxDim, w, h, tc.wantW, tc.wantH)
			}
			if max(w, h) != tc.wantMaxAt {
				t.Fatalf("longest edge = %d, want %d", max(w, h), tc.wantMaxAt)
			}
		})
	}
}

func TestEncodeBGRAImageLimit(t *testing.T) {
	w, h := 160, 160
	bgra := make([]byte, w*h*4)
	// Pseudo-random gradient/noise pattern so PNG is noticeably larger than JPEG.
	var state uint32 = 0x12345678
	for i := 0; i < len(bgra); i += 4 {
		state = state*1664525 + 1013904223
		bgra[i] = byte(state >> 24)
		bgra[i+1] = byte(state >> 16)
		bgra[i+2] = byte(state >> 8)
		bgra[i+3] = 255
	}

	pngImg, ok := EncodeBGRAImageLimit(bgra, w, h, doc.MaxPageImageBytes)
	if !ok || pngImg.Mime != "image/png" {
		t.Fatalf("expected PNG within full cap, got ok=%v mime=%q len=%d", ok, pngImg.Mime, len(pngImg.Data))
	}
	if _, err := png.Decode(bytes.NewReader(pngImg.Data)); err != nil {
		t.Fatalf("encoded PNG failed to decode: %v", err)
	}

	// Cap below the PNG size forces fallback to JPEG.
	jpgCap := len(pngImg.Data) - 1
	jpgImg, ok := EncodeBGRAImageLimit(bgra, w, h, jpgCap)
	if !ok || jpgImg.Mime != "image/jpeg" || len(jpgImg.Data) > jpgCap {
		t.Fatalf("expected JPEG fallback <= %d bytes, got ok=%v mime=%q len=%d", jpgCap, ok, jpgImg.Mime, len(jpgImg.Data))
	}
	if _, err := jpeg.Decode(bytes.NewReader(jpgImg.Data)); err != nil {
		t.Fatalf("fallback JPEG failed to decode: %v", err)
	}

	// Cap smaller than any valid JPEG must fail cleanly.
	if _, ok := EncodeBGRAImageLimit(bgra, w, h, 32); ok {
		t.Fatal("expected tiny byte cap to fail")
	}
	if _, ok := EncodeBGRAImageLimit(bgra[:10], w, h, doc.MaxPageImageBytes); ok {
		t.Fatal("expected short BGRA buffer to fail")
	}
}
