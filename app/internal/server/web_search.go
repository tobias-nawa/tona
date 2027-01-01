// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"log"
	"net/http"

	"github.com/tobias-nawa/tona/app/internal/websearch"
)

func (s *api) requireWebSearch(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if s.cfg.WebSearch == nil {
			writeError(w, http.StatusServiceUnavailable, "unavailable", "Web search is not configured.")
			return
		}
		next(w, r)
	}
}

func (s *api) webSearchRoutes(r RouteRegistrar) {
	req := s.requireWebSearch
	r.HandleDesktop("GET /api/web-search/settings", req(s.webSearchSettings))
	r.HandleDesktop("PUT /api/web-search/settings", req(s.webSearchSetSettings))
	r.HandleDesktop("POST /api/web-search/approvals/{id}", req(s.webSearchResolveApproval))
}

func (s *api) webSearchSettings(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.cfg.WebSearch.SettingsView())
}

func (s *api) webSearchSetSettings(w http.ResponseWriter, r *http.Request) {
	var body struct {
		AutoApproveSearch bool `json:"auto_approve_search"`
		Disabled          bool `json:"disabled"`
	}
	if !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	next := websearch.Settings{AutoApproveSearch: body.AutoApproveSearch, Disabled: body.Disabled}
	if err := s.cfg.WebSearch.Settings.Set(next); err != nil {
		if errors.Is(err, websearch.ErrUnsupportedSettingsVersion) {
			writeError(w, http.StatusConflict, "unsupported_settings_version", "Web search settings file uses a newer schema version and cannot be overwritten.")
			return
		}
		log.Printf("web search settings: %v", err)
		writeError(w, http.StatusInternalServerError, "store", "tona-app could not save web search settings.")
		return
	}
	writeJSON(w, http.StatusOK, s.cfg.WebSearch.SettingsView())
}

func (s *api) webSearchResolveApproval(w http.ResponseWriter, r *http.Request) {
	var body websearch.ApprovalResponse
	if !readJSONMax(w, r, &body, 16<<10) {
		return
	}
	if s.cfg.WebSearch.Approvals == nil || !s.cfg.WebSearch.Approvals.Resolve(r.PathValue("id"), body) {
		writeError(w, http.StatusNotFound, "not_found", "This approval request is no longer open.")
		return
	}
	w.WriteHeader(http.StatusNoContent)
}
