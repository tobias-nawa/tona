// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/base64"
	"errors"
	"io"
	"mime"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
)

// maxDocBody caps base64-encoded document uploads (~20 MiB raw file).
const maxDocBody = 28 << 20

func (s *api) documentRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/documents", s.sessions.require(s.listDocuments))
	mux.HandleFunc("POST /api/documents", s.sessions.require(s.uploadDocument))
	mux.HandleFunc("PATCH /api/documents/settings", s.sessions.require(s.updateDocumentSettings))
	mux.HandleFunc("GET /api/documents/schemas", s.sessions.require(s.getDocumentSchemas))
	mux.HandleFunc("PUT /api/documents/schemas", s.sessions.require(s.updateDocumentSchemas))
	mux.HandleFunc("GET /api/documents/fields", s.sessions.require(s.queryDocumentFields))
	mux.HandleFunc("POST /api/documents/query", s.sessions.require(s.queryDocuments))
	mux.HandleFunc("GET /api/documents/deadlines", s.sessions.require(s.listDocumentDeadlines))
	mux.HandleFunc("GET /api/documents/deadlines.ics", s.sessions.require(s.exportDocumentDeadlinesICS))
	mux.HandleFunc("GET /api/documents/retention", s.sessions.require(s.getDocumentRetention))
	mux.HandleFunc("PUT /api/documents/retention", s.sessions.require(s.updateDocumentRetention))
	mux.HandleFunc("GET /api/documents/rules", s.sessions.require(s.listDocumentRules))
	mux.HandleFunc("POST /api/documents/rules", s.sessions.require(s.createDocumentRule))
	mux.HandleFunc("DELETE /api/documents/rules/{id}", s.sessions.require(s.deleteDocumentRule))
	mux.HandleFunc("POST /api/documents/folders", s.sessions.require(s.createDocumentFolder))
	mux.HandleFunc("DELETE /api/documents/folders", s.sessions.require(s.deleteDocumentFolder))
	mux.HandleFunc("POST /api/documents/reorganize/propose", s.sessions.require(s.proposeDocumentReorganize))
	mux.HandleFunc("POST /api/documents/reorganize/apply", s.sessions.require(s.applyDocumentReorganize))
	mux.HandleFunc("POST /api/documents/reorganize/undo", s.sessions.require(s.undoDocumentReorganize))
	mux.HandleFunc("GET /api/documents/{id}", s.sessions.require(s.getDocument))
	mux.HandleFunc("GET /api/documents/{id}/preview", s.sessions.require(s.documentPreview))
	mux.HandleFunc("GET /api/documents/{id}/page/{n}", s.sessions.require(s.documentPage))
	mux.HandleFunc("GET /api/documents/{id}/download", s.sessions.require(s.documentDownload))
	mux.HandleFunc("GET /api/documents/{id}/versions", s.sessions.require(s.listDocumentVersions))
	mux.HandleFunc("POST /api/documents/{id}/versions", s.sessions.require(s.uploadDocumentVersion))
	mux.HandleFunc("GET /api/documents/{id}/versions/{num}/download", s.sessions.require(s.downloadDocumentVersion))
	mux.HandleFunc("GET /api/documents/{id}/versions/{num}/preview", s.sessions.require(s.previewDocumentVersion))
	mux.HandleFunc("POST /api/documents/{id}/versions/{num}/restore", s.sessions.require(s.restoreDocumentVersion))
	mux.HandleFunc("POST /api/documents/{id}/versions/{num}/split", s.sessions.require(s.splitDocumentVersion))
	mux.HandleFunc("POST /api/documents/{id}/resolve-version", s.sessions.require(s.resolveDocumentVersion))
	mux.HandleFunc("PATCH /api/documents/{id}", s.sessions.require(s.patchDocument))
	mux.HandleFunc("PUT /api/documents/{id}", s.sessions.require(s.patchDocument))
	mux.HandleFunc("POST /api/documents/{id}/file", s.sessions.require(s.fileDocument))
	mux.HandleFunc("POST /api/documents/{id}/retry", s.sessions.require(s.retryDocument))
	mux.HandleFunc("POST /api/documents/{id}/undo", s.sessions.require(s.undoDocument))
	mux.HandleFunc("POST /api/documents/{id}/resolve-duplicate", s.sessions.require(s.resolveDocumentDuplicate))
	mux.HandleFunc("GET /api/documents/{id}/line-items", s.sessions.require(s.getDocumentLineItems))
	mux.HandleFunc("PUT /api/documents/{seg1}/{seg2}", s.sessions.require(s.putDocumentSubroute))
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
		Folder:  q.Get("folder"),
		DocType: q.Get("type"),
	})
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read documents.")
		return
	}
	folders, err := s.cfg.Documents.Folders()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read document folders.")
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
		"folders":   folders,
		"settings":  st,
	})
}

func (s *api) uploadDocument(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	filename, data, ok := readDocumentUpload(w, r)
	if !ok {
		return
	}
	doc, err := s.cfg.Documents.Ingest(engine.WithSessionID(r.Context(), "tona-doc-ingest"), filename, data, s.cfg.Parser)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, map[string]any{
		"document":      doc,
		"auto_attached": doc.AutoAttachedVersion > 0 && doc.AutoAttachedVersion == doc.VersionCount,
	})
}

func readDocumentUpload(w http.ResponseWriter, r *http.Request) (string, []byte, bool) {
	if mt, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type")); mt == "application/octet-stream" {
		return readRawDocumentUpload(w, r)
	}
	var body struct {
		Filename      string `json:"filename"`
		ContentBase64 string `json:"content_base64"`
		Text          string `json:"text"`
	}
	if !readJSONMax(w, r, &body, maxDocBody) {
		return "", nil, false
	}
	if body.ContentBase64 != "" {
		data, err := base64.StdEncoding.DecodeString(strings.TrimSpace(body.ContentBase64))
		if err != nil {
			writeError(w, http.StatusBadRequest, "bad_request", "Invalid base64 file content.")
			return "", nil, false
		}
		return body.Filename, data, true
	}
	return body.Filename, []byte(body.Text), true
}

func readRawDocumentUpload(w http.ResponseWriter, r *http.Request) (string, []byte, bool) {
	rc := http.NewResponseController(w)
	_ = rc.SetReadDeadline(time.Now().Add(5 * time.Minute))
	defer func() { _ = rc.SetReadDeadline(time.Time{}) }()
	body := http.MaxBytesReader(w, r.Body, documents.MaxFileBytes+1)
	data, err := io.ReadAll(body)
	var tooBig *http.MaxBytesError
	if errors.As(err, &tooBig) || len(data) > documents.MaxFileBytes {
		writeError(w, http.StatusRequestEntityTooLarge, "too_large", "File is larger than 50 MiB.")
		return "", nil, false
	}
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", "Could not read file upload.")
		return "", nil, false
	}
	return r.URL.Query().Get("name"), data, true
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
	fileVers, err := s.cfg.Documents.ListFileVersions(id)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read file versions.")
		return
	}
	schemas, _ := s.cfg.Documents.Schemas()
	writeJSON(w, http.StatusOK, map[string]any{
		"document":      doc,
		"versions":      vers,
		"file_versions": fileVers,
		"schema":        documents.SchemaFor(schemas, doc.DocType),
	})
}

func (s *api) patchDocument(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	var body struct {
		Title     *string           `json:"title"`
		Sender    *string           `json:"sender"`
		DocType   *string           `json:"doc_type"`
		Folder    *string           `json:"folder"`
		Summary   *string           `json:"summary"`
		DocDate   *string           `json:"doc_date"`
		Amount    *string           `json:"amount"`
		Currency  *string           `json:"currency"`
		Deadline  *string           `json:"deadline"`
		Tags      *[]string         `json:"tags"`
		Uncertain *[]string         `json:"uncertain"`
		Fields    map[string]string `json:"fields"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	patch := documents.FieldPatch{
		Title:    body.Title,
		Sender:   body.Sender,
		DocType:  body.DocType,
		Folder:   body.Folder,
		Summary:  body.Summary,
		DocDate:  body.DocDate,
		Amount:   body.Amount,
		Currency: body.Currency,
		Deadline: body.Deadline,
		Fields:   body.Fields,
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
	docID := r.PathValue("id")
	doc, err := s.cfg.Documents.Retry(engine.WithSessionID(r.Context(), "tona-doc-"+docID), docID, s.cfg.Parser)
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
	id := r.PathValue("id")
	if err := s.cfg.Documents.Delete(id); err != nil {
		writeDocError(w, err)
		return
	}
	if s.cfg.Knowledge != nil {
		_ = s.cfg.Knowledge.PurgeDocument(id)
	}
	if s.cfg.Schedule != nil {
		_ = s.cfg.Schedule.DeleteDocumentDeadline("doc:" + id)
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *api) updateDocumentSettings(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	var body struct {
		AutoFileWhenSure  *bool     `json:"auto_file_when_sure"`
		WatchFolders      *[]string `json:"watch_folders"`
		FilingPreferences *string   `json:"filing_preferences"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	cur, err := s.cfg.Documents.Settings()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read document settings.")
		return
	}
	if body.AutoFileWhenSure != nil {
		cur.AutoFileWhenSure = *body.AutoFileWhenSure
	}
	if body.WatchFolders != nil {
		cur.WatchFolders = *body.WatchFolders
	}
	if body.FilingPreferences != nil {
		cur.FilingPreferences = *body.FilingPreferences
	}
	st, err := s.cfg.Documents.UpdateSettings(cur)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not save document settings.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"settings": st})
}

func (s *api) getDocumentSchemas(w http.ResponseWriter, _ *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	schemas, err := s.cfg.Documents.Schemas()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read document schemas.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"schemas": schemas})
}

func (s *api) updateDocumentSchemas(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	var body struct {
		Schemas []documents.TypeSchema `json:"schemas"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	schemas, err := s.cfg.Documents.UpdateSchemas(body.Schemas)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"schemas": schemas})
}

func (s *api) queryDocumentFields(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	q := r.URL.Query()
	fq := documents.FieldQuery{
		DocType:      q.Get("type"),
		Sender:       q.Get("sender"),
		FieldKey:     q.Get("key"),
		DateFrom:     q.Get("from"),
		DateTo:       q.Get("to"),
		GroundedOnly: q.Get("grounded") == "true" || q.Get("grounded") == "1",
	}
	if n, err := strconv.Atoi(q.Get("limit")); err == nil && n > 0 {
		fq.Limit = n
	}
	rows, err := s.cfg.Documents.QueryFields(fq)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not query document fields.")
		return
	}
	agg, err := s.cfg.Documents.AggregateField(fq)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not aggregate document fields.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"rows": rows, "aggregate": agg})
}

func writeDocError(w http.ResponseWriter, err error) {
	if errors.Is(err, documents.ErrNotFound) {
		writeError(w, http.StatusNotFound, "not_found", "Document not found.")
		return
	}
	if errors.Is(err, documents.ErrVersionNotFound) {
		writeError(w, http.StatusNotFound, "not_found", "Document version not found.")
		return
	}
	writeError(w, http.StatusBadRequest, "bad_request", err.Error())
}
