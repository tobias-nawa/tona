// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/qr"
)

func (s *api) deviceRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/devices/info", s.sessions.require(s.devicesInfo))
	mux.HandleFunc("POST /api/pair/create", s.sessions.require(s.createPair))
	mux.HandleFunc("POST /api/sessions/revoke-all", s.sessions.require(s.revokeAllSessions))
}

func (s *api) baseURL() string {
	if s.cfg.BaseURL != "" {
		return strings.TrimRight(s.cfg.BaseURL, "/")
	}
	if s.cfg.PublicURL != "" {
		return strings.TrimRight(s.cfg.PublicURL, "/")
	}
	scheme := "http"
	if s.cfg.TLS {
		scheme = "https"
	}
	return scheme + "://127.0.0.1:" + s.cfg.Port
}

func (s *api) isHTTPS() bool {
	return s.cfg.TLS || strings.HasPrefix(strings.ToLower(s.cfg.PublicURL), "https://")
}

func (s *api) devicesInfo(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"lan_enabled":     s.cfg.LANEnabled,
		"https":           s.isHTTPS(),
		"base_url":        s.baseURL(),
		"public_url":      s.cfg.PublicURL,
		"active_sessions": s.sessions.count(),
	})
}

func (s *api) createPair(w http.ResponseWriter, r *http.Request) {
	var body struct{}
	if !readJSON(w, r, &body) {
		return
	}
	tok, exp, err := s.sessions.pairs.Create()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "pair_failed", "Could not create a pairing code.")
		return
	}
	// Fragment (#token=) never travels to servers, proxies, or Referer headers.
	pairURL := s.baseURL() + "/#token=" + tok
	code, err := qr.Encode(pairURL, qr.LevelM)
	if err != nil {
		code, err = qr.Encode(pairURL, qr.LevelL)
	}
	if err != nil {
		writeError(w, http.StatusInternalServerError, "qr_failed", "The pairing URL is too long to encode as a QR code.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"url":                pairURL,
		"expires_at":         exp.UTC().Format(time.RFC3339),
		"expires_in_seconds": int(pairTokenLife.Seconds()),
		"qr_size":            code.Size,
		"modules":            code.Modules,
	})
}

func (s *api) revokeAllSessions(w http.ResponseWriter, r *http.Request) {
	var body struct{}
	if !readJSON(w, r, &body) {
		return
	}
	revoked := s.sessions.revokeAll(w)
	writeJSON(w, http.StatusOK, map[string]int{"revoked": revoked})
}
