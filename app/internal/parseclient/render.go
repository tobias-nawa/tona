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
	"io"
	"strconv"
)

const (
	// MinRenderDim is the smallest pixel cap accepted for PDF page rendering.
	MinRenderDim = 64
	// MaxRenderDim is the largest pixel cap accepted for PDF page rendering (the render for the document reader).
	MaxRenderDim = 2400
	// MaxViewDim is the largest pixel cap of a page shown to the user.
	MaxViewDim = 1600
	// OCRRenderDim is the longest edge of a page rendered for the document reader: A4 at 200 DPI (2339 px), the highest
	// resolution of the pages it was measured on (research/measurements/2026-12-20-ocr-model-comparison.md). The
	// reader crops every block from the full page, so a coarser page loses small text.
	OCRRenderDim = 2339
	// DefaultRenderDim is used when maxDim <= 0.
	DefaultRenderDim = 1600
	// ThumbnailRenderDim is the recommended longest edge for crisp Page-1 previews.
	ThumbnailRenderDim = 800

	maxRenderOutput   = 4 << 20
	maxPageImageBytes = 2 << 20
)

var (
	pngMagic  = []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'}
	jpegMagic = []byte{0xff, 0xd8, 0xff}
)

// PDFRenderer renders a single 1-based page of a PDF document into a PNG or JPEG image.
type PDFRenderer interface {
	RenderPDFPage(ctx context.Context, data []byte, page int, maxDim int) (*RenderedPage, error)
}

var _ PDFRenderer = (*Client)(nil)

// RenderedPage is one rendered PDF page returned by tona-parse (--kind pdf-render).
// Page is 1-based; PageCount is the total page count of the PDF.
// ImageData holds the decoded PNG or JPEG bytes verified against ImageMime.
type RenderedPage struct {
	Kind        string `json:"kind"`
	Page        int    `json:"page"`
	PageCount   int    `json:"page_count"`
	Width       int    `json:"width"`
	Height      int    `json:"height"`
	ImageMime   string `json:"image_mime"`
	ImageBase64 string `json:"image_base64"`
	Sandbox     string `json:"sandbox,omitempty"`
	ImageData   []byte `json:"-"`
}

// RenderPDFPage renders one 1-based PDF page inside the sandboxed tona-parse process.
// maxDim bounds the longest rendered edge in pixels (defaults to DefaultRenderDim when <= 0,
// clamped to [MinRenderDim, MaxRenderDim]).
func (c *Client) RenderPDFPage(ctx context.Context, data []byte, page int, maxDim int) (*RenderedPage, error) {
	if page < 1 {
		return nil, fmt.Errorf("invalid page number %d", page)
	}
	dim := clampRenderDim(maxDim)
	raw, err := c.runChild(ctx, data, maxRenderOutput,
		"--kind", string(PDFRender),
		"--page", strconv.Itoa(page),
		"--max-dim", strconv.Itoa(dim),
	)
	if err != nil {
		return nil, err
	}
	return decodeRenderedPage(page, dim, raw)
}

func clampRenderDim(maxDim int) int {
	if maxDim <= 0 {
		return DefaultRenderDim
	}
	return min(max(maxDim, MinRenderDim), MaxRenderDim)
}

func decodeRenderedPage(requestedPage, maxDim int, raw []byte) (*RenderedPage, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var res RenderedPage
	if err := dec.Decode(&res); err != nil {
		return nil, fmt.Errorf("document reader answered with invalid JSON: %w", err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, errors.New("document reader wrote more than one JSON document")
	}
	if err := validateRenderedMeta(&res, requestedPage, maxDim); err != nil {
		return nil, fmt.Errorf("document reader answer rejected: %w", err)
	}
	imgBytes, err := decodeValidatedImage(res.ImageMime, res.ImageBase64)
	if err != nil {
		return nil, fmt.Errorf("document reader answer rejected: %w", err)
	}
	res.ImageData = imgBytes
	return &res, nil
}

func validateRenderedMeta(r *RenderedPage, requestedPage, maxDim int) error {
	if r.Kind != string(PDFRender) {
		return fmt.Errorf("answer is of kind %q, asked for %q", r.Kind, PDFRender)
	}
	if r.Page != requestedPage || r.Page < 1 {
		return fmt.Errorf("page %d does not match requested page %d", r.Page, requestedPage)
	}
	if r.PageCount < r.Page || r.PageCount > maxPages {
		return fmt.Errorf("invalid page_count %d for page %d", r.PageCount, r.Page)
	}
	if r.Width < 1 || r.Width > maxDim || r.Height < 1 || r.Height > maxDim {
		return fmt.Errorf("rendered dimensions %dx%d outside [1, %d]", r.Width, r.Height, maxDim)
	}
	return nil
}

func decodeValidatedImage(mime, b64 string) ([]byte, error) {
	if mime != "image/png" && mime != "image/jpeg" {
		return nil, fmt.Errorf("unsupported image mime %q", mime)
	}
	if b64 == "" || len(b64) > maxPageImageB64 {
		return nil, errors.New("rendered image is missing or exceeds base64 limit")
	}
	data, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		return nil, fmt.Errorf("invalid base64 image: %w", err)
	}
	if len(data) == 0 || len(data) > maxPageImageBytes {
		return nil, fmt.Errorf("rendered image size %d outside (0, %d]", len(data), maxPageImageBytes)
	}
	if !hasValidImageSignature(mime, data) {
		return nil, fmt.Errorf("rendered image bytes do not match %s", mime)
	}
	return data, nil
}

func hasValidImageSignature(mime string, data []byte) bool {
	if mime == "image/png" {
		return bytes.HasPrefix(data, pngMagic)
	}
	return bytes.HasPrefix(data, jpegMagic)
}
