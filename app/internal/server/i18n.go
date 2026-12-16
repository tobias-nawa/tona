// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/tobias-nawa/tona/app/internal/i18n"
)

const (
	maxSettingsBytes = 16 << 10
	// SettingsConfigVersion is the schema version written to settings.json.
	SettingsConfigVersion = 1
)

// ErrUnsupportedSettingsVersion reports a settings.json file with a schema version outside 1..SettingsConfigVersion.
var ErrUnsupportedSettingsVersion = errors.New("settings.json: unsupported config version")

// AppSettings holds persisted user-level UI preferences stored in settings.json (0600).
type AppSettings struct {
	Version   int    `json:"version"`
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
	loadErr error
}

func newSettingsStore(path string, cat *i18n.Catalog) *settingsStore {
	st := &settingsStore{
		path:    strings.TrimSpace(path),
		catalog: cat,
		state:   AppSettings{Version: SettingsConfigVersion},
	}
	st.load()
	return st
}

// checkSettingsVersion validates the optional top-level "version" field in settings.json.
// Omitted "version" defaults to 1 (legacy files); explicit non-integer, null, < 1, or > 1 fails.
func checkSettingsVersion(raw []byte) error {
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(raw, &envelope); err != nil {
		return fmt.Errorf("parse settings.json: %w", err)
	}
	if envelope == nil {
		return errors.New("parse settings.json: expected JSON object")
	}
	verRaw, exists := envelope["version"]
	if !exists {
		return nil
	}
	trimmed := strings.TrimSpace(string(verRaw))
	if trimmed == "" || trimmed == "null" {
		return fmt.Errorf("settings.json: invalid version %s (expected integer %d)", trimmed, SettingsConfigVersion)
	}
	var v int
	if err := json.Unmarshal(verRaw, &v); err != nil {
		return fmt.Errorf("settings.json: invalid version %s (expected integer %d)", trimmed, SettingsConfigVersion)
	}
	if v < 1 || v > SettingsConfigVersion {
		return fmt.Errorf("%w %d (supported: 1..%d)", ErrUnsupportedSettingsVersion, v, SettingsConfigVersion)
	}
	return nil
}

// LoadSettingsFile reads and validates settings.json, returning defaults when the file does not exist.
func LoadSettingsFile(path string, cat *i18n.Catalog) (AppSettings, error) {
	def := AppSettings{Version: SettingsConfigVersion}
	if strings.TrimSpace(path) == "" {
		return def, nil
	}
	info, err := os.Stat(path)
	if errors.Is(err, os.ErrNotExist) {
		return def, nil
	}
	if err != nil {
		return def, err
	}
	if !info.Mode().IsRegular() {
		return def, errors.New("settings.json: not a regular file")
	}
	data, ok := readRegularFile(path, maxSettingsBytes)
	if !ok {
		return def, errors.New("settings.json: exceeds maximum file size")
	}
	if err := checkSettingsVersion(data); err != nil {
		return def, err
	}
	var disk AppSettings
	if err := json.Unmarshal(data, &disk); err != nil {
		return def, fmt.Errorf("parse settings.json: %w", err)
	}
	disk.Version = SettingsConfigVersion
	if strings.TrimSpace(disk.Locale) != "" {
		if cat != nil {
			disk.Locale = cat.Normalize(disk.Locale)
		} else {
			disk.Locale = strings.TrimSpace(disk.Locale)
		}
	}
	return disk, nil
}

func (s *settingsStore) load() {
	s.loadErr = nil
	if s.path == "" {
		return
	}
	disk, err := LoadSettingsFile(s.path, s.catalog)
	if err != nil {
		if errors.Is(err, ErrUnsupportedSettingsVersion) {
			s.loadErr = err
		}
		log.Printf("settings: %v", err)
		return
	}
	s.state = disk
}

func (s *settingsStore) reload() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.state = AppSettings{Version: SettingsConfigVersion}
	s.loadErr = nil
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
	if s.loadErr != nil {
		return s.state, s.loadErr
	}
	next := s.state
	next.Version = SettingsConfigVersion
	if locale != nil {
		if s.catalog != nil {
			next.Locale = s.catalog.Normalize(*locale)
		} else {
			next.Locale = strings.TrimSpace(*locale)
		}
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
	if existing, err := os.ReadFile(path); err == nil {
		if verr := checkSettingsVersion(existing); errors.Is(verr, ErrUnsupportedSettingsVersion) {
			return verr
		}
	}
	st.Version = SettingsConfigVersion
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

func (s *api) i18nRoutes(r RouteRegistrar) {
	r.HandleScoped("GET /api/i18n", s.getI18n)
	r.HandleDesktop("GET /api/settings", s.getSettings)
	r.HandleDesktop("PATCH /api/settings", s.patchSettings)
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
	needsOnboarding := !st.Onboarded && !s.hasWorkspaceData()
	if isPairedDeviceRequest(r) {
		needsOnboarding = false
	}
	writeJSON(w, http.StatusOK, i18nResponse{
		Locale:          active,
		Locales:         s.catalog.Locales(),
		Onboarded:       st.Onboarded,
		NeedsOnboarding: needsOnboarding,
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
		if errors.Is(err, ErrUnsupportedSettingsVersion) {
			writeError(w, http.StatusConflict, "unsupported_settings_version", "Settings file uses a newer schema version and cannot be overwritten.")
			return
		}
		writeError(w, http.StatusInternalServerError, "settings_error", "Could not save settings.")
		return
	}
	writeJSON(w, http.StatusOK, settingsResponse{
		Locale:          st.Locale,
		Onboarded:       st.Onboarded,
		NeedsOnboarding: !st.Onboarded && !s.hasWorkspaceData(),
	})
}
