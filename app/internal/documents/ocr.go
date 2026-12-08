// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"net/http"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/extract"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

const (
	// GraniteDoclingPrompt is the page-to-DocLang instruction expected by Granite Docling V2
	// (engine/models/granite_docling/chat/chat_granite_docling.cpp).
	GraniteDoclingPrompt = "Convert this page to docling."
	// GeneralVLMOCRPrompt is sent to general-purpose vision-language models so they transcribe page
	// text verbatim in Markdown instead of replying with prose or Docling JSON.
	GeneralVLMOCRPrompt = "Transcribe all visible text, numbers, dates, and tables from this page verbatim in plain Markdown. Output only the extracted text, with no commentary or code fences."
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
	return m.OCRPageWithContext(ctx, mime, imageBytes, "")
}

// OCRPageWithContext submits one page image with optional contextual guidance (such as animated GIF contact-sheet notes).
func (m *ModelOCR) OCRPageWithContext(ctx context.Context, mime string, imageBytes []byte, note string) (string, error) {
	if m == nil || m.Client == nil {
		return "", engine.ErrNotRunning
	}
	if len(imageBytes) == 0 {
		return "", errors.New("empty page image")
	}
	if mime == "" {
		mime = "image/png"
	}
	basePrompt := GeneralVLMOCRPrompt
	if isDoclingModel(m.activeModel(ctx)) {
		basePrompt = GraniteDoclingPrompt
	}
	prompt := basePrompt
	if strings.TrimSpace(note) != "" {
		prompt = strings.TrimSpace(note) + "\n" + basePrompt
	}
	dataURI := fmt.Sprintf("data:%s;base64,%s", mime, base64.StdEncoding.EncodeToString(imageBytes))
	msgs := []engine.Message{{
		Role: "user",
		Parts: []engine.ContentPart{
			{Type: "image_url", ImageURL: &engine.ImageURL{URL: dataURI}},
			{Type: "text", Text: prompt},
		},
	}}
	client := m.Client
	if m.Model != "" {
		client = client.WithModel(m.Model)
	}
	return client.Complete(ctx, msgs)
}

func isDoclingModel(model string) bool {
	return strings.Contains(strings.ToLower(model), "docling")
}

func (m *ModelOCR) activeModel(ctx context.Context) string {
	if strings.TrimSpace(m.Model) != "" {
		return m.Model
	}
	if m.Client == nil {
		return ""
	}
	if cm := strings.TrimSpace(m.Client.Model()); cm != "" {
		return cm
	}
	if st := m.Client.StatusInfo(ctx); st.Model != "" {
		return st.Model
	}
	return ""
}

type contextualOCRClient interface {
	OCRPageWithContext(ctx context.Context, mime string, imageBytes []byte, note string) (string, error)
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
		raw, err := callOCR(ctx, s.OCR, mime, imgBytes, out[i].OCRContext)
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

func callOCR(ctx context.Context, client OCRClient, mime string, imgBytes []byte, note string) (string, error) {
	if note != "" {
		if cc, ok := client.(contextualOCRClient); ok {
			return cc.OCRPageWithContext(ctx, mime, imgBytes, note)
		}
	}
	return client.OCRPage(ctx, mime, imgBytes)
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
