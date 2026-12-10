// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/tobias-nawa/tona/app/internal/i18n"
)

const maxSettingsBytes = 16 << 10

// AppSettings holds persisted user-level UI preferences stored in settings.json (0600).
type AppSettings struct {
	Locale    string `json:"locale"`
	Onboarded bool   `json:"onboarded"`
}

type settingsResponse struct {
	Locale          string `json:"locale"`
	Onboarded       bool   `json:"onboarded"`
	NeedsOnboarding bool   `json:"needs_onboarding"`
}

type i18nResponse struct {
	Locale          string            `json:"locale"`
	Locales         []i18n.LocaleInfo `json:"locales"`
	Onboarded       bool              `json:"onboarded"`
	NeedsOnboarding bool              `json:"needs_onboarding"`
	Strings         map[string]string `json:"strings"`
}

type settingsStore struct {
	mu      sync.Mutex
	path    string
	catalog *i18n.Catalog
	state   AppSettings
}

func newSettingsStore(path string, cat *i18n.Catalog) *settingsStore {
	st := &settingsStore{
		path:    strings.TrimSpace(path),
		catalog: cat,
	}
	st.load()
	return st
}

func (s *settingsStore) load() {
	if s.path == "" {
		return
	}
	data, ok := readRegularFile(s.path, maxSettingsBytes)
	if !ok {
		return
	}
	var disk AppSettings
	if json.Unmarshal(data, &disk) != nil {
		return
	}
	if strings.TrimSpace(disk.Locale) != "" {
		if s.catalog != nil {
			disk.Locale = s.catalog.Normalize(disk.Locale)
		} else {
			disk.Locale = strings.TrimSpace(disk.Locale)
		}
	}
	s.state = disk
}

func (s *settingsStore) reload() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.state = AppSettings{}
	s.load()
}

func (s *settingsStore) get() AppSettings {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.state
}

func (s *settingsStore) update(locale *string, onboarded *bool) (AppSettings, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	next := s.state
	if locale != nil {
		next.Locale = s.catalog.Normalize(*locale)
	}
	if onboarded != nil {
		next.Onboarded = *onboarded
	}
	if s.path != "" {
		if err := writeSettingsFile(s.path, next); err != nil {
			return s.state, err
		}
	}
	s.state = next
	return next, nil
}

func writeSettingsFile(path string, st AppSettings) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	tmp, err := os.CreateTemp(dir, ".settings-*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	ok := false
	defer func() {
		if !ok {
			_ = os.Remove(tmpPath)
		}
	}()
	if err := tmp.Chmod(0o600); err != nil {
		_ = tmp.Close()
		return err
	}
	if _, err := tmp.Write(raw); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return err
	}
	ok = true
	return nil
}

func (s *api) i18nRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/i18n", s.sessions.require(s.getI18n))
	mux.HandleFunc("GET /api/settings", s.sessions.require(s.getSettings))
	mux.HandleFunc("PATCH /api/settings", s.sessions.require(s.patchSettings))
}

func (s *api) hasWorkspaceData() bool {
	if s.cfg.Chats != nil && len(s.cfg.Chats.List()) > 0 {
		return true
	}
	if s.cfg.Notes != nil {
		if nodes, err := s.cfg.Notes.Tree(); err == nil && len(nodes) > 0 {
			return true
		}
	}
	if s.cfg.Documents != nil {
		if stamps, err := s.cfg.Documents.Stamps(); err == nil && len(stamps) > 0 {
			return true
		}
	}
	return false
}

func (s *api) effectiveLocale(r *http.Request, st AppSettings) string {
	if st.Locale != "" {
		return s.catalog.Normalize(st.Locale)
	}
	if r != nil {
		if matched, ok := s.catalog.MatchAcceptLanguage(r.Header.Get("Accept-Language")); ok {
			return matched
		}
	}
	if matched, ok := s.catalog.MatchEnvLocale(os.Getenv); ok {
		return matched
	}
	return i18n.DefaultLocale
}

func (s *api) getI18n(w http.ResponseWriter, r *http.Request) {
	st := s.settings.get()
	requested := strings.TrimSpace(r.URL.Query().Get("locale"))
	if requested == "" {
		requested = s.effectiveLocale(r, st)
	}
	active, strs := s.catalog.Resolve(requested)
	writeJSON(w, http.StatusOK, i18nResponse{
		Locale:          active,
		Locales:         s.catalog.Locales(),
		Onboarded:       st.Onboarded,
		NeedsOnboarding: !st.Onboarded && !s.hasWorkspaceData(),
		Strings:         strs,
	})
}

func (s *api) getSettings(w http.ResponseWriter, r *http.Request) {
	st := s.settings.get()
	writeJSON(w, http.StatusOK, settingsResponse{
		Locale:          s.effectiveLocale(r, st),
		Onboarded:       st.Onboarded,
		NeedsOnboarding: !st.Onboarded && !s.hasWorkspaceData(),
	})
}

func (s *api) patchSettings(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Locale    *string `json:"locale"`
		Onboarded *bool   `json:"onboarded"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	if body.Locale != nil && !s.catalog.HasLocale(*body.Locale) {
		writeError(w, http.StatusBadRequest, "bad_request", "Unsupported locale.")
		return
	}
	st, err := s.settings.update(body.Locale, body.Onboarded)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "settings_error", "Could not save settings.")
		return
	}
	writeJSON(w, http.StatusOK, settingsResponse{
		Locale:          st.Locale,
		Onboarded:       st.Onboarded,
		NeedsOnboarding: !st.Onboarded && !s.hasWorkspaceData(),
	})
}
