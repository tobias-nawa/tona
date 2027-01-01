// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package websearch

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestWebSearchSettingsVersioning(t *testing.T) {
	path := filepath.Join(t.TempDir(), "web-search.json")
	st, err := OpenSettings(path)
	if err != nil {
		t.Fatalf("OpenSettings fresh: %v", err)
	}
	if got := st.Get(); got.Version != SettingsConfigVersion || got.AutoApproveSearch {
		t.Fatalf("default Get() = %+v, want version=1 auto=false", got)
	}
	if err := st.Set(Settings{AutoApproveSearch: true}); err != nil {
		t.Fatalf("Set: %v", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var disk map[string]any
	if err := json.Unmarshal(raw, &disk); err != nil {
		t.Fatalf("unmarshal raw web-search.json: %v", err)
	}
	if disk["version"] != float64(1) {
		t.Fatalf("web-search.json version = %#v, want 1", disk["version"])
	}
	reopened, err := OpenSettings(path)
	if err != nil || reopened.Get().Version != 1 || !reopened.Get().AutoApproveSearch {
		t.Fatalf("reopen = (%+v, %v)", reopened, err)
	}
}

func TestWebSearchSettingsDisabledNormalization(t *testing.T) {
	path := filepath.Join(t.TempDir(), "web-search.json")
	st, err := OpenSettings(path)
	if err != nil {
		t.Fatalf("OpenSettings: %v", err)
	}
	if err := st.Set(Settings{AutoApproveSearch: true, Disabled: true}); err != nil {
		t.Fatalf("Set disabled: %v", err)
	}
	if got := st.Get(); !got.Disabled || got.AutoApproveSearch {
		t.Fatalf("disabled must clear auto_approve_search, got %+v", got)
	}
	reopened, err := OpenSettings(path)
	if err != nil || !reopened.Get().Disabled || reopened.Get().AutoApproveSearch {
		t.Fatalf("reopen disabled = (%+v, %v)", reopened, err)
	}
}

func TestWebSearchSettingsLegacyAndFutureVersions(t *testing.T) {
	for _, tc := range []struct {
		name string
		raw  string
	}{
		{"omitted_version", `{"auto_approve_search":true}`},
		{"zero_version", `{"version":0,"auto_approve_search":true}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "web-search.json")
			if err := os.WriteFile(path, []byte(tc.raw), 0o600); err != nil {
				t.Fatal(err)
			}
			st, err := OpenSettings(path)
			if err != nil {
				t.Fatalf("OpenSettings(%s): %v", tc.raw, err)
			}
			got := st.Get()
			if got.Version != 1 || !got.AutoApproveSearch {
				t.Fatalf("Get() = %+v, want version=1 auto=true", got)
			}
		})
	}

	for _, tc := range []struct {
		name string
		raw  string
	}{
		{"version_99", `{"version":99,"auto_approve_search":true}`},
		{"version_negative", `{"version":-1}`},
		{"version_string", `{"version":"1"}`},
		{"version_null", `{"version":null}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "web-search.json")
			if err := os.WriteFile(path, []byte(tc.raw), 0o600); err != nil {
				t.Fatal(err)
			}
			if _, err := OpenSettings(path); err == nil {
				t.Fatalf("OpenSettings(%s) unexpectedly succeeded", tc.raw)
			}
			after, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			if string(after) != tc.raw {
				t.Fatalf("file modified on failed open: got %q, want %q", string(after), tc.raw)
			}
		})
	}

	t.Run("set_fails_closed_on_future_version", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "web-search.json")
		st, err := OpenSettings(path)
		if err != nil {
			t.Fatalf("OpenSettings empty: %v", err)
		}
		futureRaw := `{"version":99,"auto_approve_search":true}`
		if err := os.WriteFile(path, []byte(futureRaw), 0o600); err != nil {
			t.Fatal(err)
		}
		err = st.Set(Settings{AutoApproveSearch: false})
		if !errors.Is(err, ErrUnsupportedSettingsVersion) {
			t.Fatalf("Set err = %v, want ErrUnsupportedSettingsVersion", err)
		}
		after, err := os.ReadFile(path)
		if err != nil || string(after) != futureRaw {
			t.Fatalf("web-search.json modified on failed Set: err=%v got=%q", err, string(after))
		}
	})
}
