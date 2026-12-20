// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/base64"
	"errors"
	"io"
	"mime"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/httpx"
)

// maxDocBody caps base64-encoded document uploads (~20 MiB raw file).
const maxDocBody = 28 << 20

func (s *api) documentRoutes(r RouteRegistrar) {
	r.HandleScoped("GET /api/documents", s.listDocuments)
	r.HandleScoped("POST /api/documents", s.uploadDocument)
	r.HandleDesktop("PATCH /api/documents/settings", s.updateDocumentSettings)
	r.HandleDesktop("GET /api/documents/schemas", s.getDocumentSchemas)
	r.HandleDesktop("PUT /api/documents/schemas", s.updateDocumentSchemas)
	r.HandleDesktop("GET /api/documents/fields", s.queryDocumentFields)
	r.HandleDesktopStream("POST /api/documents/query", s.queryDocuments)
	r.HandleDesktop("GET /api/documents/deadlines", s.listDocumentDeadlines)
	r.HandleDesktop("GET /api/documents/deadlines.ics", s.exportDocumentDeadlinesICS)
	r.HandleDesktop("GET /api/documents/retention", s.getDocumentRetention)
	r.HandleDesktop("PUT /api/documents/retention", s.updateDocumentRetention)
	r.HandleDesktop("GET /api/documents/rules", s.listDocumentRules)
	r.HandleDesktop("POST /api/documents/rules", s.createDocumentRule)
	r.HandleDesktop("DELETE /api/documents/rules/{id}", s.deleteDocumentRule)
	r.HandleDesktop("POST /api/documents/folders", s.createDocumentFolder)
	r.HandleDesktop("DELETE /api/documents/folders", s.deleteDocumentFolder)
	r.HandleDesktopStream("POST /api/documents/reorganize/propose", s.proposeDocumentReorganize)
	r.HandleDesktop("POST /api/documents/reorganize/apply", s.applyDocumentReorganize)
	r.HandleDesktop("POST /api/documents/reorganize/undo", s.undoDocumentReorganize)
	r.HandleScoped("GET /api/documents/{id}", s.getDocument)
	r.HandleScoped("GET /api/documents/{id}/preview", s.documentPreview)
	r.HandleScoped("GET /api/documents/{id}/page/{n}", s.documentPage)
	r.HandleScoped("GET /api/documents/{id}/download", s.documentDownload)
	r.HandleScoped("GET /api/documents/{id}/versions", s.listDocumentVersions)
	r.HandleDesktop("POST /api/documents/{id}/versions", s.uploadDocumentVersion)
	r.HandleScoped("GET /api/documents/{id}/versions/{num}/download", s.downloadDocumentVersion)
	r.HandleScoped("GET /api/documents/{id}/versions/{num}/preview", s.previewDocumentVersion)
	r.HandleDesktop("POST /api/documents/{id}/versions/{num}/restore", s.restoreDocumentVersion)
	r.HandleDesktop("POST /api/documents/{id}/versions/{num}/split", s.splitDocumentVersion)
	r.HandleDesktop("POST /api/documents/{id}/resolve-version", s.resolveDocumentVersion)
	r.HandleScoped("PATCH /api/documents/{id}", s.patchDocument)
	r.HandleScoped("PUT /api/documents/{id}", s.patchDocument)
	r.HandleScoped("POST /api/documents/{id}/file", s.fileDocument)
	r.HandleScoped("POST /api/documents/{id}/retry", s.retryDocument)
	r.HandleScoped("POST /api/documents/{id}/undo", s.undoDocument)
	r.HandleDesktop("POST /api/documents/{id}/resolve-duplicate", s.resolveDocumentDuplicate)
	r.HandleScoped("GET /api/documents/{id}/line-items", s.getDocumentLineItems)
	r.HandleScoped("PUT /api/documents/{seg1}/{seg2}", s.putDocumentSubroute)
	r.HandleScoped("DELETE /api/documents/{id}", s.deleteDocument)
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
		View:       q.Get("view"),
		Folder:     q.Get("folder"),
		DocType:    q.Get("type"),
		SharedOnly: isPairedDeviceRequest(r),
	})
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read documents.")
		return
	}
	folders, err := s.cfg.Documents.FoldersFiltered(isPairedDeviceRequest(r))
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
	if key := r.Header.Get(idempotencyKeyHeader); key != "" && !documents.ValidIdempotencyKey(key) {
		writeError(w, http.StatusBadRequest, "bad_request", "Idempotency-Key must be 8-64 characters of A-Z, a-z, 0-9, _ or -.")
		return
	}
	filename, data, ok := readDocumentUpload(w, r)
	if !ok {
		return
	}
	if documents.CheckIndexable(filename) != nil {
		writeError(w, http.StatusUnsupportedMediaType, "unsupported_type", unsupportedTypeMessage(filename))
		return
	}
	ctx := engine.WithScopedSessionID(r.Context(), "tona-doc-ingest", false)
	status := http.StatusCreated
	var doc documents.Document
	var err error
	if key := r.Header.Get(idempotencyKeyHeader); key != "" {
		var replayed bool
		doc, replayed, err = s.cfg.Documents.IngestIdempotent(ctx, uploadIdempotencyOwner(r), key, filename, data, s.cfg.Parser)
		if replayed {
			status = http.StatusOK
		}
	} else {
		doc, err = s.cfg.Documents.Ingest(ctx, filename, data, s.cfg.Parser)
	}
	if errors.Is(err, documents.ErrIdempotencyConflict) {
		writeError(w, http.StatusConflict, "idempotency_conflict", "This Idempotency-Key was already used with different file content.")
		return
	}
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", err.Error())
		return
	}
	writeJSON(w, status, map[string]any{
		"document":      doc,
		"auto_attached": doc.AutoAttachedVersion > 0 && doc.AutoAttachedVersion == doc.VersionCount,
	})
}

// unsupportedTypeMessage names the file type and what the Documents view can read, in the words of the chat refusal.
func unsupportedTypeMessage(filename string) string {
	kind := strings.ToLower(filepath.Ext(strings.TrimSpace(filename)))
	if kind == "" {
		kind = "this file"
	}
	return "Unsupported file type: " + kind + ". Use PDF, Office docs, spreadsheets, images, or plain text."
}

// idempotencyKeyHeader lets mobile clients retry an upload after a read timeout without creating a second document.
const idempotencyKeyHeader = "Idempotency-Key"

// uploadIdempotencyOwner scopes keys per paired device so two devices cannot collide; browser sessions share "local".
func uploadIdempotencyOwner(r *http.Request) string {
	if id := currentDeviceID(r.Context()); id != "" {
		return "device:" + id
	}
	return "local"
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
	defer httpx.WithReadDeadline(w, 5*time.Minute)()
	body := http.MaxBytesReader(w, r.Body, documents.MaxFileBytes+1)
	data, err := io.ReadAll(body)
	if httpx.IsBodyTooLarge(err) || len(data) > documents.MaxFileBytes {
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
	if isPairedDeviceRequest(r) && doc.IsLocal() {
		writeDocError(w, documents.ErrNotFound)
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
	existing, ok := s.loadVisibleDocument(w, r)
	if !ok {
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
	doc, err := s.cfg.Documents.UpdateFields(existing.ID, patch, "user")
	if err != nil {
		writeDocError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"document": doc})
}

func (s *api) fileDocument(w http.ResponseWriter, r *http.Request) {
	existing, ok := s.loadVisibleDocument(w, r)
	if !ok {
		return
	}
	doc, err := s.cfg.Documents.File(existing.ID, "user")
	if err != nil {
		writeDocError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"document": doc})
}

func (s *api) retryDocument(w http.ResponseWriter, r *http.Request) {
	existing, ok := s.loadVisibleDocument(w, r)
	if !ok {
		return
	}
	docCtx := engine.WithScopedSessionID(r.Context(), "tona-doc-"+existing.ID, existing.IsLocal())
	doc, err := s.cfg.Documents.Retry(docCtx, existing.ID, s.cfg.Parser)
	if err != nil {
		writeDocError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"document": doc})
}

func (s *api) undoDocument(w http.ResponseWriter, r *http.Request) {
	existing, ok := s.loadVisibleDocument(w, r)
	if !ok {
		return
	}
	doc, err := s.cfg.Documents.Undo(existing.ID)
	if err != nil {
		writeDocError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"document": doc})
}

func (s *api) deleteDocument(w http.ResponseWriter, r *http.Request) {
	existing, ok := s.loadVisibleDocument(w, r)
	if !ok {
		return
	}
	id := existing.ID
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
