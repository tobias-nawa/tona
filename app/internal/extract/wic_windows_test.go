// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package extract

import (
	"bytes"
	"context"
	"image"
	"image/color"
	"image/png"
	"strings"
	"testing"
)

// TestDecodeOSImageWICRoundTrip exercises the full Windows Imaging Component (WIC) COM vtable pipeline
// using an in-memory PNG (always supported by Windows's built-in WIC codecs without Store extensions).
func TestDecodeOSImageWICRoundTrip(t *testing.T) {
	src := image.NewNRGBA(image.Rect(0, 0, 4, 3))
	src.SetNRGBA(0, 0, color.NRGBA{R: 255, G: 0, B: 0, A: 255})
	src.SetNRGBA(1, 0, color.NRGBA{R: 0, G: 255, B: 0, A: 255})
	src.SetNRGBA(2, 0, color.NRGBA{R: 0, G: 0, B: 255, A: 255})
	src.SetNRGBA(3, 2, color.NRGBA{R: 120, G: 180, B: 60, A: 128})
	var inBuf bytes.Buffer
	if err := png.Encode(&inBuf, src); err != nil {
		t.Fatal(err)
	}

	outPNG, err := decodeOSImage(context.Background(), ".heic", inBuf.Bytes())
	if err != nil {
		t.Fatalf("decodeOSImage(WIC) failed: %v", err)
	}
	got, err := png.Decode(bytes.NewReader(outPNG))
	if err != nil {
		t.Fatalf("decode output PNG: %v", err)
	}
	if got.Bounds().Dx() != 4 || got.Bounds().Dy() != 3 {
		t.Fatalf("decoded size = %dx%d, want 4x3", got.Bounds().Dx(), got.Bounds().Dy())
	}
	r, g, b, a := got.At(0, 0).RGBA()
	if r>>8 != 255 || g>>8 != 0 || b>>8 != 0 || a>>8 != 255 {
		t.Fatalf("pixel (0,0) = (%d,%d,%d,%d), want (255,0,0,255)", r>>8, g>>8, b>>8, a>>8)
	}
}

func TestDecodeOSImageWICRejectsCorruptAndHugeBounds(t *testing.T) {
	if _, err := decodeOSImage(context.Background(), ".heic", []byte("not-an-image")); err == nil {
		t.Fatal("expected WIC error for corrupt input")
	}
	if _, err := decodeOSImage(context.Background(), ".heic", buildPNGHeaderOnly(maxImageDim+1, 100)); err == nil ||
		!strings.Contains(err.Error(), "exceed safe limit") && !strings.Contains(err.Error(), "HRESULT") {
		t.Fatalf("expected bounds or header error for huge image, got %v", err)
	}
}
