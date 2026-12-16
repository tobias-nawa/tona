// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"fmt"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

func (s *api) pdfRenderer() parseclient.PDFRenderer {
	if s.cfg.PDFRenderer != nil {
		return s.cfg.PDFRenderer
	}
	if r, ok := s.cfg.Parser.(parseclient.PDFRenderer); ok {
		return r
	}
	return nil
}

func (s *api) loadVisibleDocument(w http.ResponseWriter, r *http.Request) (documents.Document, bool) {
	return s.loadVisibleDocumentByID(w, r, r.PathValue("id"))
}

func (s *api) loadVisibleDocumentByID(w http.ResponseWriter, r *http.Request, rawID string) (documents.Document, bool) {
	if !s.requireDocuments(w) {
		return documents.Document{}, false
	}
	id := strings.TrimSpace(rawID)
	if id == "" || strings.Contains(id, "..") || strings.ContainsAny(id, `/\`) {
		writeError(w, http.StatusBadRequest, "bad_request", "Invalid document id.")
		return documents.Document{}, false
	}
	doc, err := s.cfg.Documents.Get(id)
	if err != nil {
		writeDocError(w, err)
		return documents.Document{}, false
	}
	if isPairedDeviceRequest(r) && doc.IsLocal() {
		writeError(w, http.StatusNotFound, "not_found", "Document not found.")
		return documents.Document{}, false
	}
	if owner := strings.TrimSpace(r.URL.Query().Get("owner")); owner != "" && !doc.VisibleTo(owner) {
		writeError(w, http.StatusNotFound, "not_found", "Document not found.")
		return documents.Document{}, false
	}
	return doc, true
}

func (s *api) documentPreview(w http.ResponseWriter, r *http.Request) {
	doc, ok := s.loadVisibleDocument(w, r)
	if !ok {
		return
	}
	prev, err := s.cfg.Documents.Preview(r.Context(), doc.ID, s.pdfRenderer())
	if errors.Is(err, documents.ErrNoPreview) || errors.Is(err, documents.ErrPreviewUnavailable) {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	if err != nil {
		writePreviewError(w, err)
		return
	}
	writeRasterImage(w, prev.Mime, prev.Data)
}

func (s *api) documentPage(w http.ResponseWriter, r *http.Request) {
	doc, ok := s.loadVisibleDocument(w, r)
	if !ok {
		return
	}
	page, err := parsePositivePage(r.PathValue("n"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_page", err.Error())
		return
	}
	maxDim := documents.ViewerMaxDim
	if rawDim := strings.TrimSpace(r.URL.Query().Get("max_dim")); rawDim != "" {
		n, err := strconv.Atoi(rawDim)
		if err != nil || n < 1 {
			writeError(w, http.StatusBadRequest, "invalid_max_dim", "max_dim must be a positive integer.")
			return
		}
		maxDim = n
	}
	prev, err := s.cfg.Documents.RenderPDFPage(r.Context(), doc.ID, page, maxDim, s.pdfRenderer())
	if err != nil {
		writePreviewError(w, err)
		return
	}
	writeRasterImage(w, prev.Mime, prev.Data)
}

func (s *api) documentDownload(w http.ResponseWriter, r *http.Request) {
	doc, ok := s.loadVisibleDocument(w, r)
	if !ok {
		return
	}
	data, _, err := s.cfg.Documents.FileBytes(doc.ID)
	if err != nil {
		writeDocError(w, err)
		return
	}
	name := safeDownloadName(doc.OrigName)
	h := w.Header()
	h.Set("Content-Type", "application/octet-stream")
	h.Set("X-Content-Type-Options", "nosniff")
	h.Set("Content-Disposition", fmt.Sprintf("attachment; filename=%q", name))
	h.Set("Content-Length", strconv.Itoa(len(data)))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(data)
}

func writeRasterImage(w http.ResponseWriter, mimeType string, data []byte) {
	h := w.Header()
	h.Set("Content-Type", mimeType)
	h.Set("X-Content-Type-Options", "nosniff")
	h.Set("Content-Security-Policy", "default-src 'none'; sandbox")
	h.Set("Content-Length", strconv.Itoa(len(data)))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(data)
}

func writePreviewError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, documents.ErrNotFound):
		writeError(w, http.StatusNotFound, "not_found", "Document not found.")
	case errors.Is(err, documents.ErrPageOutOfRange):
		writeError(w, http.StatusNotFound, "page_out_of_range", "Requested page is out of range.")
	case errors.Is(err, documents.ErrNotPDF):
		writeError(w, http.StatusBadRequest, "not_pdf", "Page rendering is only supported for PDF documents.")
	case errors.Is(err, documents.ErrPreviewUnavailable):
		writeError(w, http.StatusServiceUnavailable, "renderer_unavailable", "PDF page renderer is not available.")
	default:
		writeError(w, http.StatusBadRequest, "preview_error", "Could not render document preview.")
	}
}

func parsePositivePage(raw string) (int, error) {
	n, err := strconv.Atoi(strings.TrimSpace(raw))
	if err != nil || n < 1 || n > documents.MaxViewerPage {
		return 0, errors.New("page must be an integer between 1 and 200000")
	}
	return n, nil
}

func safeDownloadName(orig string) string {
	base := filepath.Base(strings.TrimSpace(orig))
	if base == "" || base == "." || base == ".." || base == string(filepath.Separator) {
		return "document"
	}
	clean := asciiName(base)
	clean = strings.TrimLeft(clean, ".")
	if clean == "" {
		return "document"
	}
	return clean
}
