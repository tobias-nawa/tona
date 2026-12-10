// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"net/http"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/knowledge"
)

func (s *api) workspaceKnowledgeRoutes(mux *http.ServeMux) {
	r := s.sessions.require
	mux.HandleFunc("GET /api/knowledge", r(s.getWorkspaceKnowledge))
	mux.HandleFunc("GET /api/knowledge/entities/{id}", r(s.getKnowledgeEntity))
	mux.HandleFunc("POST /api/knowledge/entities/{id}/pin", r(s.pinKnowledgeEntity))
	mux.HandleFunc("POST /api/knowledge/ask", r(s.askKnowledge))
	mux.HandleFunc("POST /api/knowledge/rebuild", r(s.rebuildKnowledge))
	mux.HandleFunc("GET /api/knowledge/export", r(s.exportKnowledge))
	mux.HandleFunc("POST /api/knowledge/reset", r(s.resetKnowledge))
}

func (s *api) requireKnowledge(w http.ResponseWriter) bool {
	if s.cfg.Knowledge == nil || s.cfg.Knowledge.Store == nil {
		writeError(w, http.StatusServiceUnavailable, "unavailable", "Knowledge graph is not configured.")
		return false
	}
	return true
}

func (s *api) getWorkspaceKnowledge(w http.ResponseWriter, r *http.Request) {
	if !s.requireKnowledge(w) {
		return
	}
	_ = s.cfg.Knowledge.EnsureSynced(r.Context())
	q := r.URL.Query()
	resp, err := s.cfg.Knowledge.Store.Graph(q.Get("kind"), q.Get("q"))
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read workspace knowledge graph.")
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *api) getKnowledgeEntity(w http.ResponseWriter, r *http.Request) {
	if !s.requireKnowledge(w) {
		return
	}
	_ = s.cfg.Knowledge.EnsureSynced(r.Context())
	detail, err := s.cfg.Knowledge.Store.EntityByID(r.PathValue("id"))
	if errors.Is(err, knowledge.ErrNotFound) {
		writeError(w, http.StatusNotFound, "not_found", "This knowledge topic does not exist.")
		return
	}
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read knowledge topic.")
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *api) pinKnowledgeEntity(w http.ResponseWriter, r *http.Request) {
	if !s.requireKnowledge(w) {
		return
	}
	var body struct{}
	if r.ContentLength > 0 && !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	ent, err := s.cfg.Knowledge.Store.TogglePin(r.PathValue("id"))
	if errors.Is(err, knowledge.ErrNotFound) {
		writeError(w, http.StatusNotFound, "not_found", "This knowledge topic does not exist.")
		return
	}
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not update pinned state.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"entity": ent})
}

func (s *api) askKnowledge(w http.ResponseWriter, r *http.Request) {
	if !s.requireKnowledge(w) {
		return
	}
	var req struct {
		Query    string `json:"query"`
		EntityID string `json:"entity_id,omitempty"`
	}
	if !readJSONMax(w, r, &req, 8<<10) {
		return
	}
	req.Query = strings.TrimSpace(req.Query)
	req.EntityID = strings.TrimSpace(req.EntityID)
	if req.Query == "" {
		writeError(w, http.StatusBadRequest, "invalid_request", "Enter a question for your knowledge graph.")
		return
	}
	_ = s.cfg.Knowledge.EnsureSynced(r.Context())
	var comp knowledge.Completer
	if s.cfg.Engine != nil {
		comp = s.cfg.Engine
	}
	sid := "tona-knowledge"
	if req.EntityID != "" {
		sid = "tona-knowledge-" + req.EntityID
	}
	ans, err := s.cfg.Knowledge.Store.Ask(engine.WithSessionID(r.Context(), sid), comp, req.Query, req.EntityID)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not query the workspace knowledge graph.")
		return
	}
	writeJSON(w, http.StatusOK, ans)
}

func (s *api) rebuildKnowledge(w http.ResponseWriter, r *http.Request) {
	if !s.requireKnowledge(w) {
		return
	}
	var body struct{}
	if r.ContentLength > 0 && !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	if _, err := s.cfg.Knowledge.Rebuild(r.Context()); err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not rebuild workspace knowledge graph.")
		return
	}
	resp, err := s.cfg.Knowledge.Store.Graph("", "")
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read rebuilt knowledge graph.")
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *api) exportKnowledge(w http.ResponseWriter, r *http.Request) {
	if !s.requireKnowledge(w) {
		return
	}
	_ = s.cfg.Knowledge.EnsureSynced(r.Context())
	payload, err := s.cfg.Knowledge.Store.Export()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not export workspace knowledge graph.")
		return
	}
	w.Header().Set("Content-Disposition", `attachment; filename="tona-knowledge.json"`)
	writeJSON(w, http.StatusOK, payload)
}

func (s *api) resetKnowledge(w http.ResponseWriter, r *http.Request) {
	if !s.requireKnowledge(w) {
		return
	}
	var req struct {
		Rebuild bool `json:"rebuild,omitempty"`
	}
	if r.ContentLength > 0 && !readJSONMax(w, r, &req, 1<<10) {
		return
	}
	if _, err := s.cfg.Knowledge.Reset(r.Context(), req.Rebuild); err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not reset workspace knowledge graph.")
		return
	}
	resp, err := s.cfg.Knowledge.Store.Graph("", "")
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read workspace knowledge graph.")
		return
	}
	writeJSON(w, http.StatusOK, resp)
}
