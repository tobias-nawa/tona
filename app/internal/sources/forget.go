// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sources

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// SettingsConfigVersion is the schema version written to sources/settings.json.
const SettingsConfigVersion = 1

// ErrUnsupportedSettingsVersion reports a sources/settings.json file with a schema version outside 0..SettingsConfigVersion.
var ErrUnsupportedSettingsVersion = errors.New("sources/settings.json: unsupported config version")

// Settings of the sources. ForgetDays is 0 (off, the default) or ForgetDays: sources not used for that long are
// deleted, except those marked Keep.
type Settings struct {
	Version    int `json:"version"`
	ForgetDays int `json:"forget_days"`
}

func (s *Store) settingsPath() string { return filepath.Join(s.dir, "settings.json") }

// checkSettingsVersion validates the optional top-level "version" field of sources/settings.json.
// Legacy files omitting "version" or using 0 default to 1; newer or non-integer versions fail closed.
func checkSettingsVersion(raw []byte) error {
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(raw, &envelope); err != nil {
		return fmt.Errorf("parse sources/settings.json: %w", err)
	}
	if envelope == nil {
		return errors.New("parse sources/settings.json: expected JSON object")
	}
	verRaw, exists := envelope["version"]
	if !exists {
		return nil
	}
	trimmed := strings.TrimSpace(string(verRaw))
	if trimmed == "" || trimmed == "null" {
		return fmt.Errorf("sources/settings.json: invalid version %s (expected integer 1)", trimmed)
	}
	var v int
	if err := json.Unmarshal(verRaw, &v); err != nil {
		return fmt.Errorf("sources/settings.json: invalid version %s (expected integer 1)", trimmed)
	}
	if v < 0 || v > SettingsConfigVersion {
		return fmt.Errorf("%w %d (supported: 1..%d)", ErrUnsupportedSettingsVersion, v, SettingsConfigVersion)
	}
	return nil
}

// LoadSettings reads and validates sources/settings.json, returning an error on unsupported schema versions.
func (s *Store) LoadSettings() (Settings, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.loadSettingsLocked()
}

// Settings reads the settings; no file means the defaults, and unreadable or unsupported versions fail closed to off.
func (s *Store) Settings() Settings {
	s.mu.Lock()
	defer s.mu.Unlock()
	st, err := s.loadSettingsLocked()
	if err != nil {
		return Settings{Version: SettingsConfigVersion}
	}
	return st
}

func (s *Store) loadSettingsLocked() (Settings, error) {
	data, err := os.ReadFile(s.settingsPath())
	if errors.Is(err, os.ErrNotExist) {
		return Settings{Version: SettingsConfigVersion}, nil
	}
	if err != nil {
		return Settings{}, err
	}
	if err := checkSettingsVersion(data); err != nil {
		return Settings{}, err
	}
	var st Settings
	if err := json.Unmarshal(data, &st); err != nil {
		return Settings{}, fmt.Errorf("parse sources/settings.json: %w", err)
	}
	if st.ForgetDays != 0 && st.ForgetDays != ForgetDays {
		return Settings{}, ErrInvalid
	}
	st.Version = SettingsConfigVersion
	return st, nil
}

// SetSettings atomically saves the settings with schema version 1; only 0 and ForgetDays are accepted.
// If an existing settings.json on disk has a newer unsupported version, SetSettings fails closed without overwriting it.
func (s *Store) SetSettings(st Settings) error {
	if st.ForgetDays != 0 && st.ForgetDays != ForgetDays {
		return ErrInvalid
	}
	st.Version = SettingsConfigVersion
	s.mu.Lock()
	defer s.mu.Unlock()
	if data, err := os.ReadFile(s.settingsPath()); err == nil {
		if err := checkSettingsVersion(data); err != nil {
			return err
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return writeSettingsAtomic(s.dir, s.settingsPath(), st)
}

func writeSettingsAtomic(dir, target string, st Settings) error {
	data, err := json.Marshal(st)
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".settings-*")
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
	return os.Rename(tmpName, target)
}

// deadline is when a source is forgotten, or the zero time when it never is.
func deadline(src Source, st Settings) time.Time {
	if st.ForgetDays == 0 || src.Keep {
		return time.Time{}
	}
	return src.LastUsed.AddDate(0, 0, st.ForgetDays)
}

// ForgottenSoon reports whether the source is within SoonDays of its forgetting.
func (s *Store) ForgottenSoon(src Source) bool {
	d := deadline(src, s.Settings())
	return !d.IsZero() && !s.now().Before(d.AddDate(0, 0, -SoonDays))
}

// Sweep deletes (purges) every source past its deadline and returns how many it removed. It does nothing when the
// setting is off.
func (s *Store) Sweep() (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	st, err := s.loadSettingsLocked()
	if err != nil {
		return 0, err
	}
	if st.ForgetDays == 0 {
		return 0, nil
	}
	all, err := s.all()
	if err != nil {
		return 0, err
	}
	n := 0
	for _, src := range all {
		if d := deadline(src, st); !d.IsZero() && !s.now().Before(d) {
			if err := s.purge(src.ID); err != nil && !errors.Is(err, fs.ErrNotExist) {
				return n, err
			}
			n++
		}
	}
	return n, nil
}
