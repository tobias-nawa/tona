// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

// fixturePDFParser provides deterministic PDF text parsing and valid PNG page rendering for Playwright UI tests
// without requiring cgo pdfium during fixture runs.
type fixturePDFParser struct{}

var _ parseclient.PDFRenderer = fixturePDFParser{}

func (fixturePDFParser) Parse(_ context.Context, kind parseclient.Kind, data []byte) (*parseclient.Result, error) {
	if kind != parseclient.PDF {
		return nil, parseclient.ErrNoSandbox
	}
	if bytes.Contains(data, []byte("%broken")) {
		return nil, errors.New("corrupt PDF header")
	}
	rawPages := strings.Split(string(data), "\f")
	pages := make([]parseclient.Page, 0, len(rawPages))
	for i, txt := range rawPages {
		pages = append(pages, parseclient.Page{N: i + 1, Text: txt, Width: 595, Height: 842})
	}
	return &parseclient.Result{
		Kind:      string(kind),
		PageCount: len(pages),
		Pages:     pages,
	}, nil
}

func (fixturePDFParser) RenderPDFPage(_ context.Context, data []byte, page int, maxDim int) (*parseclient.RenderedPage, error) {
	if bytes.Contains(data, []byte("%broken")) {
		return nil, errors.New("corrupt PDF header")
	}
	pageCount := max(1, strings.Count(string(data), "\f")+1)
	if page < 1 || page > pageCount {
		return nil, fmt.Errorf("page %d out of range (1..%d)", page, pageCount)
	}
	dim := maxDim
	if dim <= 0 {
		dim = parseclient.DefaultRenderDim
	}
	h := min(dim, 560)
	w := max(64, (h*3)/4)
	pngBytes, err := renderFixturePagePNG(w, h, page)
	if err != nil {
		return nil, err
	}
	return &parseclient.RenderedPage{
		Kind:        string(parseclient.PDFRender),
		Page:        page,
		PageCount:   pageCount,
		Width:       w,
		Height:      h,
		ImageMime:   "image/png",
		ImageBase64: base64.StdEncoding.EncodeToString(pngBytes),
		ImageData:   pngBytes,
	}, nil
}

func renderFixturePagePNG(w, h, page int) ([]byte, error) {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	bg := color.RGBA{R: 255, G: 255, B: 255, A: 255}
	header := color.RGBA{R: 16, G: 42, B: 67, A: 255}
	accent := color.RGBA{R: 18, G: 112, B: 168, A: 255}
	if page%2 == 0 {
		accent = color.RGBA{R: 26, G: 107, B: 66, A: 255}
	}
	line := color.RGBA{R: 203, G: 211, B: 222, A: 255}
	fillRect(img, 0, 0, w, h, bg)
	fillRect(img, 24, 24, w-24, 56, header)
	fillRect(img, 24, 68, 24+(w-48)/2, 80, accent)
	for row := 0; row < 10; row++ {
		y := 108 + row*34
		if y+10 >= h-24 {
			break
		}
		right := w - 24
		if (row+page)%3 == 0 {
			right = w - 24 - (w / 4)
		}
		fillRect(img, 24, y, right, y+10, line)
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func fillRect(img *image.RGBA, x0, y0, x1, y1 int, c color.RGBA) {
	b := img.Bounds()
	x0, y0 = max(x0, b.Min.X), max(y0, b.Min.Y)
	x1, y1 = min(x1, b.Max.X), min(y1, b.Max.Y)
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			img.SetRGBA(x, y, c)
		}
	}
}
