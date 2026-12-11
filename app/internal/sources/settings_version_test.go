// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sources

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestSourcesSettingsVersioning(t *testing.T) {
	dir := t.TempDir()
	st, err := Open(dir)
	if err != nil {
		t.Fatalf("Open fresh: %v", err)
	}
	if got := st.Settings(); got.Version != SettingsConfigVersion || got.ForgetDays != 0 {
		t.Fatalf("default Settings() = %+v, want version=1 forget_days=0", got)
	}
	if err := st.SetSettings(Settings{ForgetDays: ForgetDays}); err != nil {
		t.Fatalf("SetSettings: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "settings.json"))
	if err != nil {
		t.Fatal(err)
	}
	var disk map[string]any
	if err := json.Unmarshal(raw, &disk); err != nil {
		t.Fatalf("unmarshal settings.json: %v", err)
	}
	if disk["version"] != float64(1) {
		t.Fatalf("sources/settings.json version = %#v, want 1", disk["version"])
	}
	loaded, err := st.LoadSettings()
	if err != nil || loaded.Version != 1 || loaded.ForgetDays != ForgetDays {
		t.Fatalf("LoadSettings = (%+v, %v)", loaded, err)
	}
}

func TestSourcesSettingsLegacyAndFutureVersions(t *testing.T) {
	for _, tc := range []struct {
		name string
		raw  string
	}{
		{"omitted_version", `{"forget_days":90}`},
		{"zero_version", `{"version":0,"forget_days":90}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(tc.raw), 0o600); err != nil {
				t.Fatal(err)
			}
			st, err := Open(dir)
			if err != nil {
				t.Fatalf("Open(%s): %v", tc.raw, err)
			}
			got := st.Settings()
			if got.Version != 1 || got.ForgetDays != ForgetDays {
				t.Fatalf("Settings() = %+v, want version=1 forget_days=%d", got, ForgetDays)
			}
		})
	}

	t.Run("future_version_fails_closed_untouched", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "settings.json")
		futureRaw := `{"version":99,"forget_days":90}`
		if err := os.WriteFile(path, []byte(futureRaw), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := Open(dir); err == nil {
			t.Fatal("Open unexpectedly succeeded for version 99")
		}
		after, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if string(after) != futureRaw {
			t.Fatalf("settings.json modified on failed Open: got %q, want %q", string(after), futureRaw)
		}

		// Also verify an already-opened store refuses LoadSettings, SetSettings, and Sweep without overwriting.
		openDir := t.TempDir()
		st, err := Open(openDir)
		if err != nil {
			t.Fatal(err)
		}
		openPath := filepath.Join(openDir, "settings.json")
		if err := os.WriteFile(openPath, []byte(futureRaw), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := st.LoadSettings(); err == nil {
			t.Fatal("LoadSettings unexpectedly succeeded for version 99")
		}
		if err := st.SetSettings(Settings{ForgetDays: 0}); err == nil {
			t.Fatal("SetSettings unexpectedly overwrote version 99")
		}
		if _, err := st.Sweep(); err == nil {
			t.Fatal("Sweep unexpectedly succeeded for version 99")
		}
		afterOpen, err := os.ReadFile(openPath)
		if err != nil {
			t.Fatal(err)
		}
		if string(afterOpen) != futureRaw {
			t.Fatalf("settings.json modified on failed SetSettings: got %q, want %q", string(afterOpen), futureRaw)
		}
	})
}
