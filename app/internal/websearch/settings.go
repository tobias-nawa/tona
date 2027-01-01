// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package websearch

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

// SettingsConfigVersion is the schema version written to web-search.json.
const SettingsConfigVersion = 1

// ErrUnsupportedSettingsVersion reports a web-search.json file with a schema version outside 0..SettingsConfigVersion.
var ErrUnsupportedSettingsVersion = errors.New("web-search.json: unsupported config version")

// Settings persists user preferences for web search approvals.
type Settings struct {
	Version           int  `json:"version"`
	AutoApproveSearch bool `json:"auto_approve_search"`
	Disabled          bool `json:"disabled,omitempty"`
}

// SettingsStore reads and atomically writes web search settings to an owner-only JSON file.
type SettingsStore struct {
	mu   sync.Mutex
	path string
	cur  Settings
}

// checkSettingsVersion validates the optional top-level "version" field of web-search.json.
// Legacy files omitting "version" or using 0 default to 1; newer or non-integer versions fail closed.
func checkSettingsVersion(raw []byte) error {
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(raw, &envelope); err != nil {
		return fmt.Errorf("parse web-search.json: %w", err)
	}
	if envelope == nil {
		return errors.New("parse web-search.json: expected JSON object")
	}
	verRaw, exists := envelope["version"]
	if !exists {
		return nil
	}
	trimmed := strings.TrimSpace(string(verRaw))
	if trimmed == "" || trimmed == "null" {
		return fmt.Errorf("web-search.json: invalid version %s (expected integer 1)", trimmed)
	}
	var v int
	if err := json.Unmarshal(verRaw, &v); err != nil {
		return fmt.Errorf("web-search.json: invalid version %s (expected integer 1)", trimmed)
	}
	if v < 0 || v > SettingsConfigVersion {
		return fmt.Errorf("%w %d (supported: 1..%d)", ErrUnsupportedSettingsVersion, v, SettingsConfigVersion)
	}
	return nil
}

// OpenSettings opens or initializes the web search settings file at path.
func OpenSettings(path string) (*SettingsStore, error) {
	s := &SettingsStore{
		path: path,
		cur:  Settings{Version: SettingsConfigVersion},
	}
	if path == "" {
		return s, nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, err
	}
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return s, nil
	}
	if err != nil {
		return nil, err
	}
	if err := checkSettingsVersion(data); err != nil {
		return nil, err
	}
	var st Settings
	if err := json.Unmarshal(data, &st); err != nil {
		return nil, fmt.Errorf("parse web-search.json: %w", err)
	}
	if st.Disabled {
		st.AutoApproveSearch = false
	}
	st.Version = SettingsConfigVersion
	s.cur = st
	return s, nil
}

// Get returns a copy of the current web search settings.
func (s *SettingsStore) Get() Settings {
	if s == nil {
		return Settings{Version: SettingsConfigVersion}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.cur
}

// Set persists st atomically with 0600 permissions and schema version 1.
func (s *SettingsStore) Set(st Settings) error {
	if s == nil {
		return nil
	}
	if st.Disabled {
		st.AutoApproveSearch = false
	}
	st.Version = SettingsConfigVersion
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.path != "" {
		if err := writeSettingsFile(s.path, st); err != nil {
			return err
		}
	}
	s.cur = st
	return nil
}

func writeSettingsFile(path string, st Settings) error {
	if existing, err := os.ReadFile(path); err == nil {
		if verr := checkSettingsVersion(existing); errors.Is(verr, ErrUnsupportedSettingsVersion) {
			return verr
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	data, err := json.Marshal(st)
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".web-search-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	_, werr := tmp.Write(data)
	if werr == nil {
		werr = tmp.Chmod(0o600)
	}
	if werr == nil {
		werr = tmp.Sync()
	}
	if cerr := tmp.Close(); werr == nil {
		werr = cerr
	}
	if werr != nil {
		return werr
	}
	return os.Rename(tmpName, path)
}
