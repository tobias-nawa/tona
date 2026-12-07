// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/base64"
	"errors"
	"net/http"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/documents"
)

// maxDocBody caps base64-encoded document uploads (~20 MiB raw file).
const maxDocBody = 28 << 20

func (s *api) documentRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/documents", s.sessions.require(s.listDocuments))
	mux.HandleFunc("POST /api/documents", s.sessions.require(s.uploadDocument))
	mux.HandleFunc("PATCH /api/documents/settings", s.sessions.require(s.updateDocumentSettings))
	mux.HandleFunc("GET /api/documents/{id}", s.sessions.require(s.getDocument))
	mux.HandleFunc("PATCH /api/documents/{id}", s.sessions.require(s.patchDocument))
	mux.HandleFunc("POST /api/documents/{id}/file", s.sessions.require(s.fileDocument))
	mux.HandleFunc("POST /api/documents/{id}/retry", s.sessions.require(s.retryDocument))
	mux.HandleFunc("POST /api/documents/{id}/undo", s.sessions.require(s.undoDocument))
	mux.HandleFunc("DELETE /api/documents/{id}", s.sessions.require(s.deleteDocument))
}

func (s *api) requireDocuments(w http.ResponseWriter) bool {
	if s.cfg.Documents == nil {
		writeError(w, http.StatusServiceUnavailable, "no_documents", "Documents store is not configured.")
		return false
	}
	return true
}

func (s *api) listDocuments(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	q := r.URL.Query()
	docs, counts, err := s.cfg.Documents.List(documents.Filter{
		View:    q.Get("view"),
		DocType: q.Get("type"),
	})
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read documents.")
		return
	}
	st, err := s.cfg.Documents.Settings()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read document settings.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"documents": docs,
		"counts":    counts,
		"settings":  st,
	})
}

func (s *api) uploadDocument(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	var body struct {
		Filename      string `json:"filename"`
		ContentBase64 string `json:"content_base64"`
		Text          string `json:"text"`
	}
	if !readJSONMax(w, r, &body, maxDocBody) {
		return
	}
	var data []byte
	var err error
	if body.ContentBase64 != "" {
		data, err = base64.StdEncoding.DecodeString(strings.TrimSpace(body.ContentBase64))
		if err != nil {
			writeError(w, http.StatusBadRequest, "bad_request", "Invalid base64 file content.")
			return
		}
	} else {
		data = []byte(body.Text)
	}
	doc, err := s.cfg.Documents.Ingest(r.Context(), body.Filename, data, s.cfg.Parser)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, map[string]any{"document": doc})
}

func (s *api) getDocument(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	id := r.PathValue("id")
	doc, err := s.cfg.Documents.Get(id)
	if err != nil {
		writeDocError(w, err)
		return
	}
	vers, err := s.cfg.Documents.Versions(id)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read version history.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"document": doc, "versions": vers})
}

func (s *api) patchDocument(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	var body struct {
		Title     *string   `json:"title"`
		Sender    *string   `json:"sender"`
		DocType   *string   `json:"doc_type"`
		DocDate   *string   `json:"doc_date"`
		Amount    *string   `json:"amount"`
		Currency  *string   `json:"currency"`
		Deadline  *string   `json:"deadline"`
		Tags      *[]string `json:"tags"`
		Uncertain *[]string `json:"uncertain"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	patch := documents.FieldPatch{
		Title:    body.Title,
		Sender:   body.Sender,
		DocType:  body.DocType,
		DocDate:  body.DocDate,
		Amount:   body.Amount,
		Currency: body.Currency,
		Deadline: body.Deadline,
	}
	if body.Tags != nil {
		patch.Tags = *body.Tags
		patch.HasTags = true
	}
	if body.Uncertain != nil {
		patch.Uncertain = *body.Uncertain
		patch.HasUncert = true
	}
	doc, err := s.cfg.Documents.UpdateFields(r.PathValue("id"), patch, "user")
	if err != nil {
		writeDocError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"document": doc})
}

func (s *api) fileDocument(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	doc, err := s.cfg.Documents.File(r.PathValue("id"), "user")
	if err != nil {
		writeDocError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"document": doc})
}

func (s *api) retryDocument(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	doc, err := s.cfg.Documents.Retry(r.Context(), r.PathValue("id"), s.cfg.Parser)
	if err != nil {
		writeDocError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"document": doc})
}

func (s *api) undoDocument(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	doc, err := s.cfg.Documents.Undo(r.PathValue("id"))
	if err != nil {
		writeDocError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"document": doc})
}

func (s *api) deleteDocument(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	if err := s.cfg.Documents.Delete(r.PathValue("id")); err != nil {
		writeDocError(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *api) updateDocumentSettings(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	var body documents.Settings
	if !readJSON(w, r, &body) {
		return
	}
	st, err := s.cfg.Documents.UpdateSettings(body)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not save document settings.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"settings": st})
}

func writeDocError(w http.ResponseWriter, err error) {
	if errors.Is(err, documents.ErrNotFound) {
		writeError(w, http.StatusNotFound, "not_found", "Document not found.")
		return
	}
	writeError(w, http.StatusBadRequest, "bad_request", err.Error())
}
