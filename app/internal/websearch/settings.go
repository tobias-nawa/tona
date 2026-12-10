// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package websearch

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
)

// Settings persists user preferences for web search approvals.
type Settings struct {
	AutoApproveSearch bool `json:"auto_approve_search"`
}

// SettingsStore reads and atomically writes web search settings to an owner-only JSON file.
type SettingsStore struct {
	mu   sync.Mutex
	path string
	cur  Settings
}

// OpenSettings opens or initializes the web search settings file at path.
func OpenSettings(path string) (*SettingsStore, error) {
	s := &SettingsStore{path: path}
	if path == "" {
		return s, nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, err
	}
	data, err := os.ReadFile(path)
	if err == nil {
		_ = json.Unmarshal(data, &s.cur)
	}
	return s, nil
}

// Get returns a copy of the current web search settings.
func (s *SettingsStore) Get() Settings {
	if s == nil {
		return Settings{}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.cur
}

// Set persists st atomically with 0600 permissions.
func (s *SettingsStore) Set(st Settings) error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.path != "" {
		data, err := json.Marshal(st)
		if err != nil {
			return err
		}
		tmp, err := os.CreateTemp(filepath.Dir(s.path), ".web-search-*")
		if err != nil {
			return err
		}
		defer os.Remove(tmp.Name())
		_, werr := tmp.Write(data)
		if werr == nil {
			werr = tmp.Sync()
		}
		if cerr := tmp.Close(); werr == nil {
			werr = cerr
		}
		if werr != nil {
			return werr
		}
		if err := os.Rename(tmp.Name(), s.path); err != nil {
			return err
		}
	}
	s.cur = st
	return nil
}
