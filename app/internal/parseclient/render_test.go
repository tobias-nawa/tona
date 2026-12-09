// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package parseclient

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"
)

func sampleImage(format string, w, h int) []byte {
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetNRGBA(x, y, color.NRGBA{R: 30, G: 90, B: 180, A: 255})
		}
	}
	var buf bytes.Buffer
	if format == "jpeg" {
		_ = jpeg.Encode(&buf, img, &jpeg.Options{Quality: 85})
	} else {
		_ = png.Encode(&buf, img)
	}
	return buf.Bytes()
}

func parseRenderFlags(extra []string) (page, maxDim int) {
	page, maxDim = 1, DefaultRenderDim
	for i := 0; i+1 < len(extra); i += 2 {
		switch extra[i] {
		case "--page":
			page, _ = strconv.Atoi(extra[i+1])
		case "--max-dim":
			maxDim, _ = strconv.Atoi(extra[i+1])
		}
	}
	return page, maxDim
}

func fakeRender(mode, kind string, extra []string) int {
	page, maxDim := parseRenderFlags(extra)
	switch mode {
	case "render-png", "render-jpeg":
		fmtName, mime := "png", "image/png"
		if mode == "render-jpeg" {
			fmtName, mime = "jpeg", "image/jpeg"
		}
		w, h := maxDim/2, maxDim
		if w < 1 {
			w = 1
		}
		raw := sampleImage(fmtName, 8, 8)
		_ = json.NewEncoder(os.Stdout).Encode(RenderedPage{
			Kind:        kind,
			Page:        page,
			PageCount:   max(page, 3),
			Width:       w,
			Height:      h,
			ImageMime:   mime,
			ImageBase64: base64.StdEncoding.EncodeToString(raw),
			Sandbox:     "fake-sandbox",
		})
		return 0
	case "render-env":
		for _, kv := range os.Environ() {
			if strings.HasPrefix(kv, "TONA_SECRET_TOKEN=") {
				fmt.Fprintln(os.Stderr, "leaked env")
				return 1
			}
		}
		raw := sampleImage("png", 4, 4)
		_ = json.NewEncoder(os.Stdout).Encode(RenderedPage{
			Kind:        kind,
			Page:        page,
			PageCount:   1,
			Width:       4,
			Height:      4,
			ImageMime:   "image/png",
			ImageBase64: base64.StdEncoding.EncodeToString(raw),
			Sandbox:     "env-clean",
		})
		return 0
	case "render-fail":
		fmt.Fprintln(os.Stderr, "tona-parse: PDF page out of range")
		return 1
	}
	return 1
}

func TestRenderPDFPagePNGAndJPEG(t *testing.T) {
	for _, tc := range []struct {
		mode string
		mime string
		page int
		dim  int
	}{
		{mode: "render-png", mime: "image/png", page: 1, dim: ThumbnailRenderDim},
		{mode: "render-jpeg", mime: "image/jpeg", page: 2, dim: DefaultRenderDim},
	} {
		t.Run(tc.mode, func(t *testing.T) {
			var renderer PDFRenderer = clientFor(t, tc.mode)
			got, err := renderer.RenderPDFPage(context.Background(), []byte("%PDF-1.4"), tc.page, tc.dim)
			if err != nil {
				t.Fatalf("RenderPDFPage failed: %v", err)
			}
			if got.Kind != string(PDFRender) || got.Page != tc.page || got.PageCount != 3 ||
				got.ImageMime != tc.mime || got.Sandbox != "fake-sandbox" {
				t.Fatalf("unexpected result: %+v", got)
			}
			if max(got.Width, got.Height) != tc.dim {
				t.Fatalf("got dims %dx%d, want longest edge %d", got.Width, got.Height, tc.dim)
			}
			if _, _, err := image.Decode(bytes.NewReader(got.ImageData)); err != nil {
				t.Fatalf("ImageData is not a valid %s: %v", tc.mime, err)
			}
		})
	}
}

func TestRenderPDFPageDimClamping(t *testing.T) {
	c := clientFor(t, "render-png")
	for _, tc := range []struct {
		in   int
		want int
	}{
		{in: 0, want: DefaultRenderDim},
		{in: -10, want: DefaultRenderDim},
		{in: 10, want: MinRenderDim},
		{in: 800, want: 800},
		{in: 5000, want: MaxRenderDim},
	} {
		got, err := c.RenderPDFPage(context.Background(), []byte("%PDF-1.4"), 1, tc.in)
		if err != nil {
			t.Fatalf("maxDim=%d: %v", tc.in, err)
		}
		if max(got.Width, got.Height) != tc.want {
			t.Errorf("maxDim=%d: got longest edge %d, want %d", tc.in, max(got.Width, got.Height), tc.want)
		}
	}
}

func TestRenderPDFPageGuards(t *testing.T) {
	if _, err := (&Client{Binary: "/nonexistent"}).RenderPDFPage(context.Background(), []byte("%PDF-"), 0, 800); err == nil {
		t.Fatal("expected error for page 0")
	}
	if _, err := (&Client{Binary: "/nonexistent"}).RenderPDFPage(context.Background(), make([]byte, MaxInput+1), 1, 800); err == nil || !strings.Contains(err.Error(), "larger") {
		t.Fatalf("expected input cap error, got %v", err)
	}
	if _, err := clientFor(t, "exit3").RenderPDFPage(context.Background(), []byte("%PDF-"), 1, 800); !errors.Is(err, ErrNoSandbox) {
		t.Fatalf("expected ErrNoSandbox, got %v", err)
	}
	if _, err := clientFor(t, "big").RenderPDFPage(context.Background(), []byte("%PDF-"), 1, 800); err == nil || !strings.Contains(err.Error(), "more than") {
		t.Fatalf("expected oversized stdout error, got %v", err)
	}
	if _, err := clientFor(t, "render-fail").RenderPDFPage(context.Background(), []byte("%PDF-"), 9, 800); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("expected child error message, got %v", err)
	}

	slow := clientFor(t, "hang")
	slow.Wall = 400 * time.Millisecond
	if _, err := slow.RenderPDFPage(context.Background(), []byte("%PDF-"), 1, 800); err == nil || !strings.Contains(err.Error(), "out of time") {
		t.Fatalf("expected timeout error, got %v", err)
	}

	t.Setenv("TONA_SECRET_TOKEN", "secret")
	got, err := clientFor(t, "render-env").RenderPDFPage(context.Background(), []byte("%PDF-"), 1, 800)
	if err != nil || got.Sandbox != "env-clean" {
		t.Fatalf("expected clean env, got err=%v res=%+v", err, got)
	}
}

func TestDecodeRenderedPageValidation(t *testing.T) {
	pngB64 := base64.StdEncoding.EncodeToString(sampleImage("png", 4, 4))
	jpgB64 := base64.StdEncoding.EncodeToString(sampleImage("jpeg", 4, 4))
	svgB64 := base64.StdEncoding.EncodeToString([]byte("<svg></svg>"))

	validJSON := func(mut func(*RenderedPage)) []byte {
		rp := RenderedPage{
			Kind:        string(PDFRender),
			Page:        2,
			PageCount:   4,
			Width:       600,
			Height:      800,
			ImageMime:   "image/png",
			ImageBase64: pngB64,
		}
		if mut != nil {
			mut(&rp)
		}
		b, _ := json.Marshal(rp)
		return b
	}

	if _, err := decodeRenderedPage(2, 800, validJSON(nil)); err != nil {
		t.Fatalf("valid rendered page rejected: %v", err)
	}

	bad := map[string][]byte{
		"wrong_kind":      validJSON(func(r *RenderedPage) { r.Kind = "pdf" }),
		"wrong_page":      validJSON(func(r *RenderedPage) { r.Page = 1 }),
		"page_gt_count":   validJSON(func(r *RenderedPage) { r.PageCount = 1 }),
		"zero_width":      validJSON(func(r *RenderedPage) { r.Width = 0 }),
		"over_max_dim":    validJSON(func(r *RenderedPage) { r.Height = 801 }),
		"bad_mime":        validJSON(func(r *RenderedPage) { r.ImageMime = "image/svg+xml" }),
		"empty_b64":       validJSON(func(r *RenderedPage) { r.ImageBase64 = "" }),
		"bad_b64":         validJSON(func(r *RenderedPage) { r.ImageBase64 = "%%%not-base64%%%" }),
		"png_with_svg":    validJSON(func(r *RenderedPage) { r.ImageBase64 = svgB64 }),
		"png_with_jpeg":   validJSON(func(r *RenderedPage) { r.ImageBase64 = jpgB64 }),
		"jpeg_with_png":   validJSON(func(r *RenderedPage) { r.ImageMime = "image/jpeg"; r.ImageBase64 = pngB64 }),
		"oversized_b64":   validJSON(func(r *RenderedPage) { r.ImageBase64 = strings.Repeat("A", maxPageImageB64+1) }),
		"unknown_field":   []byte(`{"kind":"pdf-render","page":2,"page_count":4,"width":10,"height":10,"image_mime":"image/png","image_base64":"` + pngB64 + `","extra":1}`),
		"two_json_values": append(validJSON(nil), validJSON(nil)...),
	}
	for name, raw := range bad {
		if _, err := decodeRenderedPage(2, 800, raw); err == nil {
			t.Errorf("%s: expected rejection, got nil", name)
		}
	}
}

func TestResultPageCountValidation(t *testing.T) {
	valid := []byte(`{"kind":"pdf","page_count":5,"pages":[{"n":1,"text":"a"}],"truncated":true}`)
	res, err := decode(PDF, valid)
	if err != nil || res.PageCount != 5 {
		t.Fatalf("valid page_count rejected: err=%v res=%+v", err, res)
	}
	for name, raw := range map[string]string{
		"negative":   `{"kind":"pdf","page_count":-1}`,
		"less_pages": `{"kind":"pdf","page_count":1,"pages":[{"n":1,"text":"a"},{"n":2,"text":"b"}]}`,
	} {
		if _, err := decode(PDF, []byte(raw)); err == nil {
			t.Errorf("%s: expected error", name)
		}
	}
}
