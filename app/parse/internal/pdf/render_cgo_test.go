// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (linux || darwin || windows) && cgo

package pdf

import (
	"bytes"
	"encoding/base64"
	"errors"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

func decodeRenderedImage(t *testing.T, rp *doc.RenderedPage) (image.Image, []byte) {
	t.Helper()
	if rp.ImageMime != "image/png" && rp.ImageMime != "image/jpeg" {
		t.Fatalf("unexpected mime %q", rp.ImageMime)
	}
	raw, err := base64.StdEncoding.DecodeString(rp.ImageBase64)
	if err != nil || len(raw) == 0 {
		t.Fatalf("invalid base64: err=%v len=%d", err, len(raw))
	}
	if len(raw) > doc.MaxPageImageBytes {
		t.Fatalf("rendered image %d bytes exceeds MaxPageImageBytes (%d)", len(raw), doc.MaxPageImageBytes)
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("rendered image failed to decode: %v", err)
	}
	b := img.Bounds()
	if b.Dx() != rp.Width || b.Dy() != rp.Height {
		t.Fatalf("decoded bounds %dx%d != metadata %dx%d", b.Dx(), b.Dy(), rp.Width, rp.Height)
	}
	return img, raw
}

func TestRenderPageSinglePage(t *testing.T) {
	single := pdfOf("Hello Page One")
	rp, err := RenderPage(single, 1, 800, soon())
	if err != nil {
		t.Fatalf("RenderPage single page failed: %v", err)
	}
	if rp.Kind != "pdf-render" || rp.Page != 1 || rp.PageCount != 1 {
		t.Fatalf("unexpected metadata: %+v", rp)
	}
	if max(rp.Width, rp.Height) != 800 {
		t.Fatalf("expected longest edge 800, got %dx%d", rp.Width, rp.Height)
	}
	decodeRenderedImage(t, rp)
}

func TestRenderPageMultiPage(t *testing.T) {
	multi := pdfOf("Alpha Page One", "Beta Page Two", "Gamma Page Three")
	rendered := make([][]byte, 3)
	for p := 1; p <= 3; p++ {
		rp, err := RenderPage(multi, p, 800, soon())
		if err != nil {
			t.Fatalf("RenderPage page %d failed: %v", p, err)
		}
		if rp.Page != p || rp.PageCount != 3 {
			t.Fatalf("page %d: got page=%d page_count=%d", p, rp.Page, rp.PageCount)
		}
		_, rendered[p-1] = decodeRenderedImage(t, rp)
	}
	if bytes.Equal(rendered[0], rendered[1]) {
		t.Fatal("page 1 and page 2 rendered identical bytes despite distinct text")
	}
}

func TestRenderPageMaxDimBounds(t *testing.T) {
	data := pdfOf("Sized Page")
	for _, tc := range []struct {
		maxDim int
		want   int
	}{
		{maxDim: 0, want: doc.DefaultRenderDim},
		{maxDim: 800, want: 800},
		{maxDim: 1600, want: 1600},
		{maxDim: 5000, want: doc.MaxRenderDim},
		{maxDim: 10, want: doc.MinRenderDim},
	} {
		rp, err := RenderPage(data, 1, tc.maxDim, soon())
		if err != nil {
			t.Fatalf("maxDim=%d failed: %v", tc.maxDim, err)
		}
		if got := max(rp.Width, rp.Height); got != tc.want {
			t.Errorf("maxDim=%d: longest edge=%d, want %d", tc.maxDim, got, tc.want)
		}
		decodeRenderedImage(t, rp)
	}
}

func TestRenderPageErrors(t *testing.T) {
	twoPage := pdfOf("first", "second")
	for _, p := range []int{-1, 0, 3, 99} {
		if _, err := RenderPage(twoPage, p, 800, soon()); !errors.Is(err, ErrPageOutOfRange) {
			t.Errorf("page=%d: got err=%v, want ErrPageOutOfRange", p, err)
		}
	}
	for name, bad := range map[string][]byte{
		"empty":     nil,
		"not_pdf":   []byte("%PDF-1.4 garbage"),
		"truncated": twoPage[:60],
	} {
		if _, err := RenderPage(bad, 1, 800, soon()); err == nil {
			t.Errorf("%s: expected error on corrupted PDF", name)
		}
	}
	if _, err := RenderPage(twoPage, 1, 800, time.Now().Add(-time.Second)); err == nil {
		t.Fatal("expected error on expired deadline")
	}
}

func TestParsePopulatesPageCount(t *testing.T) {
	data := pdfOf("one", "two", "three")
	res, err := Parse(data, soon())
	if err != nil {
		t.Fatal(err)
	}
	if res.PageCount != 3 || len(res.Pages) != 3 {
		t.Fatalf("page_count=%d len(pages)=%d, want 3/3", res.PageCount, len(res.Pages))
	}

	trunc, err := Parse(data, time.Now().Add(-time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if !trunc.Truncated || len(trunc.Pages) != 0 || trunc.PageCount != 3 {
		t.Fatalf("truncated=%v len(pages)=%d page_count=%d, want true/0/3",
			trunc.Truncated, len(trunc.Pages), trunc.PageCount)
	}
}
