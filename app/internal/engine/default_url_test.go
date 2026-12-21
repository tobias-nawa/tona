// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"os"
	"path/filepath"
	"testing"
)

func TestResolveEngineURL(t *testing.T) {
	tmp := t.TempDir()
	// Fallback when neither env nor tona.conf exists.
	if got := resolveEngineURL("linux", "", "", tmp, ""); got != DefaultURL {
		t.Fatalf("empty = %q, want %q", got, DefaultURL)
	}
	// TONA_PORT environment variable wins over tona.conf.
	confDir := filepath.Join(tmp, ".config", "tona")
	if err := os.MkdirAll(confDir, 0o755); err != nil {
		t.Fatal(err)
	}
	confPath := filepath.Join(confDir, "tona.conf")
	if err := os.WriteFile(confPath, []byte("# comment\nTONA_PORT=8665\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := resolveEngineURL("linux", "8669", "", tmp, ""); got != "http://127.0.0.1:8669" {
		t.Fatalf("env override = %q, want http://127.0.0.1:8669", got)
	}
	// Reads TONA_PORT from ~/.config/tona/tona.conf on Linux/macOS.
	if got := resolveEngineURL("linux", "", "", tmp, ""); got != "http://127.0.0.1:8665" {
		t.Fatalf("linux conf = %q, want http://127.0.0.1:8665", got)
	}
	// Quoted values and invalid env fall back cleanly.
	if err := os.WriteFile(confPath, []byte("TONA_PORT='8671'\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := resolveEngineURL("darwin", "bad", "", tmp, ""); got != "http://127.0.0.1:8671" {
		t.Fatalf("quoted conf = %q, want http://127.0.0.1:8671", got)
	}
	// Windows reads %LocalAppData%\tona\config\tona.conf.
	winApp := filepath.Join(tmp, "LocalAppData")
	winConfDir := filepath.Join(winApp, "tona", "config")
	if err := os.MkdirAll(winConfDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(winConfDir, "tona.conf"), []byte("TONA_PORT=8674\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := resolveEngineURL("windows", "", "", tmp, winApp); got != "http://127.0.0.1:8674" {
		t.Fatalf("windows conf = %q, want http://127.0.0.1:8674", got)
	}
	// Out-of-range port in tona.conf falls back to DefaultURL.
	if err := os.WriteFile(confPath, []byte("TONA_PORT=80\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := resolveEngineURL("linux", "", "", tmp, ""); got != DefaultURL {
		t.Fatalf("out-of-range conf = %q, want %q", got, DefaultURL)
	}
}

// The installer writes ~/.config/tona and does not read XDG_CONFIG_HOME, so its folder wins over a stray file there.
func TestResolveEngineURLInstallerFolderBeatsXDG(t *testing.T) {
	tmp := t.TempDir()
	write := func(dir, port string) {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "tona.conf"), []byte("TONA_PORT="+port+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	xdg := filepath.Join(tmp, "xdg")
	write(filepath.Join(xdg, "tona"), "8681")
	if got := resolveEngineURL("linux", "", xdg, tmp, ""); got != "http://127.0.0.1:8681" {
		t.Fatalf("xdg only = %q", got)
	}
	write(filepath.Join(tmp, ".config", "tona"), "8682")
	if got := resolveEngineURL("linux", "", xdg, tmp, ""); got != "http://127.0.0.1:8682" {
		t.Fatalf("installer folder = %q, want port 8682", got)
	}
}
