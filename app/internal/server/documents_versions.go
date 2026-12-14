// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/httpx"
)

const maxMultipartVersionBody = documents.MaxFileBytes + (1 << 20)

func (s *api) listDocumentVersions(w http.ResponseWriter, r *http.Request) {
	doc, ok := s.loadVisibleDocument(w, r)
	if !ok {
		return
	}
	vers, err := s.cfg.Documents.ListFileVersions(doc.ID)
	if err != nil {
		writeDocError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"versions":      vers,
		"version_count": doc.VersionCount,
	})
}

func (s *api) uploadDocumentVersion(w http.ResponseWriter, r *http.Request) {
	doc, ok := s.loadVisibleDocument(w, r)
	if !ok {
		return
	}
	up, ok := readVersionUpload(w, r)
	if !ok {
		return
	}
	if up.owner != "" && !doc.VisibleTo(up.owner) {
		writeError(w, http.StatusNotFound, "not_found", "Document not found.")
		return
	}
	docCtx := engine.WithScopedSessionID(r.Context(), "tona-doc-"+doc.ID, doc.IsLocal())
	updated, err := s.cfg.Documents.AddFileVersion(docCtx, doc.ID, up.filename, up.data, up.note, s.cfg.Parser)
	if err != nil {
		writeDocError(w, err)
		return
	}
	vers, _ := s.cfg.Documents.ListFileVersions(updated.ID)
	writeJSON(w, http.StatusCreated, map[string]any{
		"document": updated,
		"versions": vers,
	})
}

func (s *api) downloadDocumentVersion(w http.ResponseWriter, r *http.Request) {
	doc, ok := s.loadVisibleDocument(w, r)
	if !ok {
		return
	}
	num, err := parsePositiveVersionNum(r.PathValue("num"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_version", err.Error())
		return
	}
	data, fv, err := s.cfg.Documents.FileVersionBytes(doc.ID, num)
	if err != nil {
		writeDocError(w, err)
		return
	}
	name := safeDownloadName(fv.OrigName)
	h := w.Header()
	h.Set("Content-Type", "application/octet-stream")
	h.Set("X-Content-Type-Options", "nosniff")
	h.Set("Content-Disposition", fmt.Sprintf("attachment; filename=%q", name))
	h.Set("Content-Length", strconv.Itoa(len(data)))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(data)
}

func (s *api) previewDocumentVersion(w http.ResponseWriter, r *http.Request) {
	doc, ok := s.loadVisibleDocument(w, r)
	if !ok {
		return
	}
	num, err := parsePositiveVersionNum(r.PathValue("num"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_version", err.Error())
		return
	}
	page := 1
	if rawPage := strings.TrimSpace(r.URL.Query().Get("page")); rawPage != "" {
		p, err := parsePositivePage(rawPage)
		if err != nil {
			writeError(w, http.StatusBadRequest, "invalid_page", err.Error())
			return
		}
		page = p
	}
	maxDim := 0
	if rawDim := strings.TrimSpace(r.URL.Query().Get("max_dim")); rawDim != "" {
		n, err := strconv.Atoi(rawDim)
		if err != nil || n < 1 {
			writeError(w, http.StatusBadRequest, "invalid_max_dim", "max_dim must be a positive integer.")
			return
		}
		maxDim = n
	}
	prev, err := s.cfg.Documents.PreviewFileVersion(r.Context(), doc.ID, num, page, maxDim, s.pdfRenderer())
	if errors.Is(err, documents.ErrNoPreview) || errors.Is(err, documents.ErrPreviewUnavailable) {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	if err != nil {
		if errors.Is(err, documents.ErrVersionNotFound) {
			writeError(w, http.StatusNotFound, "not_found", "Document version not found.")
			return
		}
		writePreviewError(w, err)
		return
	}
	writeRasterImage(w, prev.Mime, prev.Data)
}

func (s *api) restoreDocumentVersion(w http.ResponseWriter, r *http.Request) {
	doc, ok := s.loadVisibleDocument(w, r)
	if !ok {
		return
	}
	num, err := parsePositiveVersionNum(r.PathValue("num"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_version", err.Error())
		return
	}
	docCtx := engine.WithScopedSessionID(r.Context(), "tona-doc-"+doc.ID, doc.IsLocal())
	updated, err := s.cfg.Documents.RestoreFileVersion(docCtx, doc.ID, num, s.cfg.Parser)
	if err != nil {
		writeDocError(w, err)
		return
	}
	vers, _ := s.cfg.Documents.ListFileVersions(updated.ID)
	writeJSON(w, http.StatusOK, map[string]any{
		"document": updated,
		"versions": vers,
	})
}

func (s *api) splitDocumentVersion(w http.ResponseWriter, r *http.Request) {
	doc, ok := s.loadVisibleDocument(w, r)
	if !ok {
		return
	}
	num, err := parsePositiveVersionNum(r.PathValue("num"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_version", err.Error())
		return
	}
	docCtx := engine.WithScopedSessionID(r.Context(), "tona-doc-"+doc.ID, doc.IsLocal())
	res, err := s.cfg.Documents.SplitFileVersion(docCtx, doc.ID, num, s.cfg.Parser)
	if err != nil {
		writeDocError(w, err)
		return
	}
	vers, _ := s.cfg.Documents.ListFileVersions(res.Parent.ID)
	writeJSON(w, http.StatusCreated, map[string]any{
		"document": res.Document,
		"parent":   res.Parent,
		"versions": vers,
	})
}

func (s *api) resolveDocumentVersion(w http.ResponseWriter, r *http.Request) {
	doc, ok := s.loadVisibleDocument(w, r)
	if !ok {
		return
	}
	var body struct {
		Action string `json:"action"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	docCtx := engine.WithScopedSessionID(r.Context(), "tona-doc-"+doc.ID, doc.IsLocal())
	res, err := s.cfg.Documents.ResolveVersionCandidate(docCtx, doc.ID, body.Action, s.cfg.Parser)
	if err != nil {
		writeDocError(w, err)
		return
	}
	vers, _ := s.cfg.Documents.ListFileVersions(res.ID)
	writeJSON(w, http.StatusOK, map[string]any{
		"document": res,
		"versions": vers,
	})
}

type parsedVersionUpload struct {
	filename string
	data     []byte
	note     string
	owner    string
}

func readVersionUpload(w http.ResponseWriter, r *http.Request) (parsedVersionUpload, bool) {
	mt, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type"))
	switch mt {
	case "multipart/form-data":
		return readMultipartVersionUpload(w, r)
	case "application/octet-stream":
		name, data, ok := readRawDocumentUpload(w, r)
		if !ok {
			return parsedVersionUpload{}, false
		}
		return parsedVersionUpload{
			filename: name,
			data:     data,
			note:     strings.TrimSpace(r.URL.Query().Get("note")),
			owner:    strings.TrimSpace(r.URL.Query().Get("owner")),
		}, true
	default:
		return readJSONVersionUpload(w, r)
	}
}

func readMultipartVersionUpload(w http.ResponseWriter, r *http.Request) (parsedVersionUpload, bool) {
	defer httpx.WithReadDeadline(w, 5*time.Minute)()
	r.Body = http.MaxBytesReader(w, r.Body, maxMultipartVersionBody)
	if err := r.ParseMultipartForm(8 << 20); err != nil {
		if httpx.IsBodyTooLarge(err) {
			writeError(w, http.StatusRequestEntityTooLarge, "too_large", "File is larger than 50 MiB.")
			return parsedVersionUpload{}, false
		}
		writeError(w, http.StatusBadRequest, "bad_request", "Could not read multipart upload.")
		return parsedVersionUpload{}, false
	}
	defer func() {
		if r.MultipartForm != nil {
			_ = r.MultipartForm.RemoveAll()
		}
	}()
	file, hdr, err := r.FormFile("file")
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", "Form field 'file' is required.")
		return parsedVersionUpload{}, false
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, documents.MaxFileBytes+1))
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", "Could not read uploaded file.")
		return parsedVersionUpload{}, false
	}
	if len(data) > documents.MaxFileBytes {
		writeError(w, http.StatusRequestEntityTooLarge, "too_large", "File is larger than 50 MiB.")
		return parsedVersionUpload{}, false
	}
	name := strings.TrimSpace(r.FormValue("filename"))
	if name == "" && hdr != nil {
		name = hdr.Filename
	}
	return parsedVersionUpload{
		filename: name,
		data:     data,
		note:     strings.TrimSpace(r.FormValue("note")),
		owner:    strings.TrimSpace(r.FormValue("owner")),
	}, true
}

func readJSONVersionUpload(w http.ResponseWriter, r *http.Request) (parsedVersionUpload, bool) {
	var body struct {
		Filename      string `json:"filename"`
		ContentBase64 string `json:"content_base64"`
		Text          string `json:"text"`
		Note          string `json:"note"`
		Owner         string `json:"owner"`
	}
	if !readJSONMax(w, r, &body, maxDocBody) {
		return parsedVersionUpload{}, false
	}
	data := []byte(body.Text)
	if body.ContentBase64 != "" {
		dec, err := base64.StdEncoding.DecodeString(strings.TrimSpace(body.ContentBase64))
		if err != nil {
			writeError(w, http.StatusBadRequest, "bad_request", "Invalid base64 file content.")
			return parsedVersionUpload{}, false
		}
		data = dec
	}
	return parsedVersionUpload{
		filename: body.Filename,
		data:     data,
		note:     strings.TrimSpace(body.Note),
		owner:    strings.TrimSpace(body.Owner),
	}, true
}

func parsePositiveVersionNum(raw string) (int, error) {
	n, err := strconv.Atoi(strings.TrimSpace(raw))
	if err != nil || n < 1 || n > 100_000 {
		return 0, errors.New("version number must be a positive integer")
	}
	return n, nil
}
