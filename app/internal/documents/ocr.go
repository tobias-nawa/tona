// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"net/http"
	"path/filepath"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/extract"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

const (
	// OCRStatusModelNotLoaded is stored on a scanned document when no model for reading documents is available.
	OCRStatusModelNotLoaded = "Scanned page (OCR model not loaded)"
	// OCRStatusCompleted indicates one or more scanned pages were converted through OCR.
	OCRStatusCompleted = "OCR completed"
)

// OCRClient reads one rendered or attached page image and returns the blocks of the page in reading order. page is the
// 1-based number of the page in its document.
type OCRClient interface {
	OCRPage(ctx context.Context, mime string, imageBytes []byte, page int) (*engine.OCRResult, error)
}

// ModelOCR sends scanned page images to tona-server's document reader, POST /v1/ocr.
type ModelOCR struct {
	Client *engine.Client
	// Language is an optional hint such as "de"; empty lets the reader detect it.
	Language string
}

// OCRPage submits one page image as a base64 data URI and returns the page as the reader read it.
func (m *ModelOCR) OCRPage(ctx context.Context, mime string, imageBytes []byte, page int) (*engine.OCRResult, error) {
	if m == nil || m.Client == nil {
		return nil, engine.ErrNotRunning
	}
	if len(imageBytes) == 0 {
		return nil, errors.New("empty page image")
	}
	if mime == "" {
		mime = "image/png"
	}
	dataURI := fmt.Sprintf("data:%s;base64,%s", mime, base64.StdEncoding.EncodeToString(imageBytes))
	return m.Client.OCR(ctx, dataURI, page, m.Language)
}

// applyOCR runs OCR over any NeedsOCR pages (from scanned PDFs or attached image files).
// When no vision/OCR model is loaded or reachable, it degrades gracefully by preserving the document
// in needs_you state with OCRStatusModelNotLoaded instead of failing ingestion.
func (s *Store) applyOCR(ctx context.Context, origName string, data []byte, pages []parseclient.Page, renderer parseclient.PDFRenderer) ([]parseclient.Page, string, bool) {
	hasScan := false
	for _, p := range pages {
		if p.NeedsOCR {
			hasScan = true
			break
		}
	}
	if !hasScan {
		return stripPageImages(pages), "", false
	}
	if s.OCR == nil {
		return stripPageImages(pages), OCRStatusModelNotLoaded, true
	}
	out := make([]parseclient.Page, len(pages))
	copy(out, pages)
	docs, status := s.readScanPages(ctx, origName, data, out, renderer)
	anyOK := false
	for i := 1; i < len(docs); i++ {
		if docs[i] != nil && docs[i-1] != nil {
			JoinContinuedTable(docs[i-1], docs[i])
		}
	}
	for i, dp := range docs {
		if dp == nil {
			continue
		}
		converted := dp.ToParsePage(out[i].N, out[i].Width, out[i].Height)
		if note := strings.TrimSpace(out[i].OCRContext); note != "" {
			converted.Text = note + "\n\n" + converted.Text
			converted.OCRContext = note
		}
		out[i] = converted
		anyOK = true
	}
	out = stripPageImages(out)
	if status != "" {
		return out, status, true
	}
	if anyOK {
		return out, OCRStatusCompleted, false
	}
	return out, "", false
}

// readScanPages reads every page that needs OCR and returns its structure at the page's index (nil for a page that was
// not read), with the status of the pages that could not be read.
func (s *Store) readScanPages(ctx context.Context, origName string, data []byte, pages []parseclient.Page, renderer parseclient.PDFRenderer) ([]*DocPage, string) {
	docs := make([]*DocPage, len(pages))
	status := ""
	for i := range pages {
		if !pages[i].NeedsOCR {
			continue
		}
		mime, imgBytes, ok := scanPageImage(ctx, origName, data, pages[i], renderer)
		if !ok {
			status = OCRStatusModelNotLoaded
			continue
		}
		res, err := s.OCR.OCRPage(ctx, mime, imgBytes, pages[i].N)
		if err != nil {
			if isOCRUnavailable(err) || status == "" {
				status = OCRStatusModelNotLoaded
			}
			continue
		}
		docPage := DocPageFromOCR(res)
		if strings.TrimSpace(docPage.Markdown()) == "" {
			status = OCRStatusModelNotLoaded
			continue
		}
		docs[i] = &docPage
	}
	return docs, status
}

// rendererOf is the parser as the renderer of single PDF pages, nil when it cannot render.
func rendererOf(p Parser) parseclient.PDFRenderer {
	r, _ := p.(parseclient.PDFRenderer)
	return r
}

// scanPageImage is the image of one page for the document reader. A page of a PDF is rendered on its own at the
// resolution the reader was measured at, so the pages of a long scan do not have to fit into one parse result (it
// caps the images it carries); the image of the parse result is the fallback.
func scanPageImage(ctx context.Context, origName string, data []byte, p parseclient.Page, renderer parseclient.PDFRenderer) (string, []byte, bool) {
	if renderer != nil && strings.EqualFold(filepath.Ext(origName), ".pdf") && p.N >= 1 {
		if rp, err := renderer.RenderPDFPage(ctx, data, p.N, parseclient.OCRRenderDim); err == nil && len(rp.ImageData) > 0 {
			return rp.ImageMime, rp.ImageData, true
		}
	}
	return pageImageBytes(origName, data, p)
}

func pageImageBytes(origName string, fileData []byte, p parseclient.Page) (string, []byte, bool) {
	if p.ImageBase64 != "" {
		raw, err := base64.StdEncoding.DecodeString(p.ImageBase64)
		if err != nil || len(raw) == 0 {
			return "", nil, false
		}
		mime := p.ImageMime
		if mime == "" {
			mime = "image/png"
		}
		return mime, raw, true
	}
	if isImageExt(origName) && len(fileData) > 0 {
		return mimeOf(origName), fileData, true
	}
	return "", nil, false
}

func isImageExt(name string) bool {
	return extract.IsOCRImage(name)
}

func stripPageImages(pages []parseclient.Page) []parseclient.Page {
	out := make([]parseclient.Page, len(pages))
	for i, p := range pages {
		p.ImageBase64 = ""
		p.ImageMime = ""
		out[i] = p
	}
	return out
}

// isOCRUnavailable reports whether an engine error indicates that no model for reading documents is installed or the
// route is missing (503, 501, 404).
func isOCRUnavailable(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, engine.ErrNotRunning) {
		return true
	}
	var he *engine.HTTPError
	if !errors.As(err, &he) {
		return false
	}
	if he.Status == http.StatusServiceUnavailable || he.Status == http.StatusNotImplemented || he.Status == http.StatusNotFound {
		return true
	}
	return false
}
