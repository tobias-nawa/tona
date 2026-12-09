// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (linux || darwin || windows) && cgo

package pdf

import (
	"bytes"
	"encoding/base64"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"testing"
)

func TestParseDetectsScannedPDFAndExtractsPageImage(t *testing.T) {
	for _, tc := range []struct {
		name string
		data []byte
	}{
		{name: "jpeg_xobject", data: syntheticScannedJPEG(t, 120, 160)},
		{name: "flate_xobject", data: syntheticScannedFlate(t, 80, 100)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			res, err := Parse(tc.data, soon())
			if err != nil {
				t.Fatalf("Parse failed: %v", err)
			}
			if len(res.Pages) != 1 {
				t.Fatalf("expected 1 page, got %d", len(res.Pages))
			}
			p := res.Pages[0]
			if !p.NeedsOCR {
				t.Fatalf("expected NeedsOCR=true on scanned PDF page, got %+v", p)
			}
			if p.ImageMime != "image/png" && p.ImageMime != "image/jpeg" {
				t.Fatalf("unexpected ImageMime %q", p.ImageMime)
			}
			raw, err := base64.StdEncoding.DecodeString(p.ImageBase64)
			if err != nil || len(raw) == 0 {
				t.Fatalf("invalid ImageBase64: err=%v len=%d", err, len(raw))
			}
			cfg, _, err := image.DecodeConfig(bytes.NewReader(raw))
			if err != nil {
				t.Fatalf("page image cannot be decoded: %v", err)
			}
			if cfg.Width < minRenderDim || cfg.Height < minRenderDim || cfg.Width > maxRenderDim || cfg.Height > maxRenderDim {
				t.Fatalf("unexpected rendered image size: %dx%d", cfg.Width, cfg.Height)
			}
		})
	}
}

func TestParseDigitalTextPDFDoesNotFlagNeedsOCR(t *testing.T) {
	res, err := Parse(pdfOf("Invoice 2026-0042 from Stadtwerke total 148.50 EUR"), soon())
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}
	if len(res.Pages) != 1 {
		t.Fatalf("expected 1 page, got %d", len(res.Pages))
	}
	p := res.Pages[0]
	if p.NeedsOCR || p.ImageBase64 != "" {
		t.Fatalf("digital text page should not require OCR: needs_ocr=%v imgLen=%d", p.NeedsOCR, len(p.ImageBase64))
	}
}
