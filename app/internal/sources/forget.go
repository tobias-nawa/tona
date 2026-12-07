// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sources

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"time"
)

// Settings of the sources. ForgetDays is 0 (off, the default) or ForgetDays: sources not used for that long are
// deleted, except those marked Keep.
type Settings struct {
	ForgetDays int `json:"forget_days"`
}

func (s *Store) settingsPath() string { return filepath.Join(s.dir, "settings.json") }

// Settings reads the settings; no file means the defaults.
func (s *Store) Settings() Settings {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.settings()
}

func (s *Store) settings() Settings {
	var st Settings
	data, err := os.ReadFile(s.settingsPath())
	if err != nil || json.Unmarshal(data, &st) != nil || (st.ForgetDays != 0 && st.ForgetDays != ForgetDays) {
		return Settings{}
	}
	return st
}

// SetSettings saves the settings; only 0 and ForgetDays are accepted.
func (s *Store) SetSettings(st Settings) error {
	if st.ForgetDays != 0 && st.ForgetDays != ForgetDays {
		return ErrInvalid
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	data, err := json.Marshal(st)
	if err != nil {
		return err
	}
	return os.WriteFile(s.settingsPath(), data, 0o600)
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
	st := s.settings()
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
