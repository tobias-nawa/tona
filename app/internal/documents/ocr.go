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
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

const (
	// GraniteDoclingPrompt is the page-to-DocLang instruction expected by Granite Docling V2
	// (engine/models/granite_docling/chat/chat_granite_docling.cpp).
	GraniteDoclingPrompt = "Convert this page to docling."
	// OCRStatusModelNotLoaded is stored on a scanned document when no vision/OCR model is available.
	OCRStatusModelNotLoaded = "Scanned page (OCR model not loaded)"
	// OCRStatusCompleted indicates one or more scanned pages were converted through OCR.
	OCRStatusCompleted = "OCR completed"
)

// OCRClient runs vision OCR on one rendered or attached page image and returns Granite Docling V2 DocLang text.
type OCRClient interface {
	OCRPage(ctx context.Context, mime string, imageBytes []byte) (string, error)
}

// ModelOCR sends scanned page images to tona-server's OpenAI-compatible /v1/chat/completions endpoint
// with multimodal image_url content and the Granite Docling V2 prompt.
type ModelOCR struct {
	Client *engine.Client
	Model  string
}

// OCRPage submits one page image as a base64 data URI and returns the model's DocLang XML output.
func (m *ModelOCR) OCRPage(ctx context.Context, mime string, imageBytes []byte) (string, error) {
	if m == nil || m.Client == nil {
		return "", engine.ErrNotRunning
	}
	if len(imageBytes) == 0 {
		return "", errors.New("empty page image")
	}
	if mime == "" {
		mime = "image/png"
	}
	dataURI := fmt.Sprintf("data:%s;base64,%s", mime, base64.StdEncoding.EncodeToString(imageBytes))
	msgs := []engine.Message{{
		Role: "user",
		Parts: []engine.ContentPart{
			{Type: "image_url", ImageURL: &engine.ImageURL{URL: dataURI}},
			{Type: "text", Text: GraniteDoclingPrompt},
		},
	}}
	client := m.Client
	if m.Model != "" {
		client = client.WithModel(m.Model)
	}
	return client.Complete(ctx, msgs)
}

// applyOCR runs OCR over any NeedsOCR pages (from scanned PDFs or attached image files).
// When no vision/OCR model is loaded or reachable, it degrades gracefully by preserving the document
// in needs_you state with OCRStatusModelNotLoaded instead of failing ingestion.
func (s *Store) applyOCR(ctx context.Context, origName string, data []byte, pages []parseclient.Page) ([]parseclient.Page, string, bool) {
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
	anyOK := false
	status := ""
	for i := range out {
		if !out[i].NeedsOCR {
			continue
		}
		mime, imgBytes, ok := pageImageBytes(origName, data, out[i])
		if !ok {
			status = OCRStatusModelNotLoaded
			continue
		}
		raw, err := s.OCR.OCRPage(ctx, mime, imgBytes)
		if err != nil {
			if isOCRUnavailable(err) || status == "" {
				status = OCRStatusModelNotLoaded
			}
			continue
		}
		docPage := ParseDocLang(raw)
		converted := docPage.ToParsePage(out[i].N, out[i].Width, out[i].Height)
		if strings.TrimSpace(converted.Text) == "" {
			status = OCRStatusModelNotLoaded
			continue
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
	switch strings.ToLower(filepath.Ext(name)) {
	case ".png", ".jpg", ".jpeg", ".webp":
		return true
	}
	return false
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

// isOCRUnavailable reports whether an engine error indicates that no vision/OCR model is currently loaded.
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
	if he.Status == http.StatusBadRequest {
		msg := strings.ToLower(he.Message)
		return strings.Contains(msg, "vision") || strings.Contains(msg, "image") ||
			strings.Contains(msg, "multimodal") || strings.Contains(msg, "not loaded")
	}
	return false
}
