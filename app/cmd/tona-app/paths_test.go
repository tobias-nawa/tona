// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"os"
	"path/filepath"
	"testing"
)

func writeTempKey(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("secret-key\n"), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestResolveKeyFileEnvOverride(t *testing.T) {
	got := resolveKeyFile("darwin", "/custom/api-key", "", "/home/u", "/home/u/Library/Application Support", "")
	if got != "/custom/api-key" {
		t.Fatalf("got %q, want /custom/api-key", got)
	}
}

func TestResolveKeyFileDarwinXDGAndHomeConfig(t *testing.T) {
	tmp := t.TempDir()
	home := filepath.Join(tmp, "home")
	xdg := filepath.Join(tmp, "xdg")
	appSup := filepath.Join(home, "Library", "Application Support")

	homeKey := filepath.Join(home, ".config", "tona", "api-key")
	xdgKey := filepath.Join(xdg, "tona", "api-key")
	appSupKey := filepath.Join(appSup, "tona", "api-key")

	// When nothing exists yet on macOS, default to ~/.config/tona/api-key (matching tona setup).
	if got := resolveKeyFile("darwin", "", "", home, appSup, ""); got != homeKey {
		t.Fatalf("default darwin path: got %q, want %q", got, homeKey)
	}

	// When only Application Support exists, fall back to it.
	writeTempKey(t, appSupKey)
	if got := resolveKeyFile("darwin", "", "", home, appSup, ""); got != appSupKey {
		t.Fatalf("fallback darwin path: got %q, want %q", got, appSupKey)
	}

	// When ~/.config/tona/api-key exists (written by tona setup), prefer it over Application Support.
	writeTempKey(t, homeKey)
	if got := resolveKeyFile("darwin", "", "", home, appSup, ""); got != homeKey {
		t.Fatalf("home config darwin path: got %q, want %q", got, homeKey)
	}

	// When XDG_CONFIG_HOME is set and contains tona/api-key, prefer it first.
	writeTempKey(t, xdgKey)
	if got := resolveKeyFile("darwin", "", xdg, home, appSup, ""); got != xdgKey {
		t.Fatalf("xdg darwin path: got %q, want %q", got, xdgKey)
	}
}

func TestResolveKeyFileWindows(t *testing.T) {
	tmp := t.TempDir()
	localApp := filepath.Join(tmp, "LocalAppData")
	roaming := filepath.Join(tmp, "Roaming")
	localKey := filepath.Join(localApp, "tona", "config", "api-key")
	roamingKey := filepath.Join(roaming, "tona", "api-key")

	writeTempKey(t, roamingKey)
	if got := resolveKeyFile("windows", "", "", "", roaming, localApp); got != roamingKey {
		t.Fatalf("windows fallback: got %q, want %q", got, roamingKey)
	}

	writeTempKey(t, localKey)
	if got := resolveKeyFile("windows", "", "", "", roaming, localApp); got != localKey {
		t.Fatalf("windows local key: got %q, want %q", got, localKey)
	}
}
