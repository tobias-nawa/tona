// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
)

func (s *api) listDocumentDeadlines(w http.ResponseWriter, _ *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	items, err := s.cfg.Documents.Deadlines(time.Now().UTC())
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read document deadlines.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"deadlines": items})
}

func (s *api) exportDocumentDeadlinesICS(w http.ResponseWriter, _ *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	now := time.Now().UTC()
	items, err := s.cfg.Documents.Deadlines(now)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not export document deadlines.")
		return
	}
	ics := documents.RenderDeadlinesICS(items, now)
	w.Header().Set("Content-Type", "text/calendar; charset=utf-8")
	w.Header().Set("Content-Disposition", `attachment; filename="tona-deadlines.ics"`)
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(ics))
}

func (s *api) getDocumentRetention(w http.ResponseWriter, _ *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	policies, err := s.cfg.Documents.RetentionPolicies()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read retention policies.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"policies": policies})
}

func (s *api) updateDocumentRetention(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	var body struct {
		Policies []documents.RetentionPolicy `json:"policies"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	policies, err := s.cfg.Documents.UpdateRetentionPolicies(body.Policies)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"policies": policies})
}

func (s *api) resolveDocumentDuplicate(w http.ResponseWriter, r *http.Request) {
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
	resolved, err := s.cfg.Documents.ResolveDuplicate(doc.ID, body.Action)
	if err != nil {
		writeDocError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"document": resolved})
}

func (s *api) listDocumentRules(w http.ResponseWriter, _ *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	rules, err := s.cfg.Documents.Rules()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read document rules.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"rules": rules})
}

func (s *api) createDocumentRule(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	var body documents.Rule
	if !readJSON(w, r, &body) {
		return
	}
	body.ID = ""
	saved, err := s.cfg.Documents.SaveRule(body)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, map[string]any{"rule": saved})
}

func (s *api) updateDocumentRule(w http.ResponseWriter, r *http.Request, id string) {
	if !s.requireDocuments(w) {
		return
	}
	var body documents.Rule
	if !readJSON(w, r, &body) {
		return
	}
	body.ID = id
	saved, err := s.cfg.Documents.SaveRule(body)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"rule": saved})
}

func (s *api) deleteDocumentRule(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	if err := s.cfg.Documents.DeleteRule(r.PathValue("id")); err != nil {
		writeDocError(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}
