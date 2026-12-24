// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package paths

import (
	"os"
	"path/filepath"
	"testing"
)

func writeTempFile(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("secret-key\n"), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestResolveKeyFileEnvOverride(t *testing.T) {
	got := ResolveKeyFile(Env{
		GOOS:          "darwin",
		KeyFileEnv:    "/custom/api-key",
		Home:          "/home/u",
		UserConfigDir: "/home/u/Library/Application Support",
	})
	if got != "/custom/api-key" {
		t.Fatalf("got %q, want /custom/api-key", got)
	}
}

func TestResolveKeyFileDarwinParityAndFallback(t *testing.T) {
	tmp := t.TempDir()
	home := filepath.Join(tmp, "home")
	xdg := filepath.Join(tmp, "xdg")
	appSup := filepath.Join(home, "Library", "Application Support")

	homeKey := filepath.Join(home, ".config", "tona", "api-key")
	xdgKey := filepath.Join(xdg, "tona", "api-key")
	appSupKey := filepath.Join(appSup, "tona", "api-key")

	// Matches installer/core/sys.cpp: ~/.config/tona/api-key when nothing exists yet.
	if got := ResolveKeyFile(Env{GOOS: "darwin", Home: home, UserConfigDir: appSup}); got != homeKey {
		t.Fatalf("default darwin path: got %q, want %q", got, homeKey)
	}

	// Falls back to os.UserConfigDir() when only Application Support exists.
	writeTempFile(t, appSupKey)
	if got := ResolveKeyFile(Env{GOOS: "darwin", Home: home, UserConfigDir: appSup}); got != appSupKey {
		t.Fatalf("fallback darwin path: got %q, want %q", got, appSupKey)
	}

	// Prefers ~/.config/tona/api-key over Application Support once present.
	writeTempFile(t, homeKey)
	if got := ResolveKeyFile(Env{GOOS: "darwin", Home: home, UserConfigDir: appSup}); got != homeKey {
		t.Fatalf("home config darwin path: got %q, want %q", got, homeKey)
	}

	// The installer's folder wins over XDG_CONFIG_HOME, which the installer does not read.
	writeTempFile(t, xdgKey)
	if got := ResolveKeyFile(Env{GOOS: "darwin", XDGConfigHome: xdg, Home: home, UserConfigDir: appSup}); got != homeKey {
		t.Fatalf("xdg darwin path: got %q, want %q", got, homeKey)
	}
}

func TestResolveKeyFileLinuxAndWindows(t *testing.T) {
	tmp := t.TempDir()
	home := filepath.Join(tmp, "linux-home")
	xdg := filepath.Join(tmp, "linux-xdg")
	homeKey := filepath.Join(home, ".config", "tona", "api-key")
	xdgKey := filepath.Join(xdg, "tona", "api-key")

	if got := ResolveKeyFile(Env{GOOS: "linux", Home: home}); got != homeKey {
		t.Fatalf("linux default key: got %q, want %q", got, homeKey)
	}
	// A key only below XDG_CONFIG_HOME is still found, after the installer's folder.
	if got := ResolveKeyFile(Env{GOOS: "linux", XDGConfigHome: xdg, Home: home}); got != homeKey {
		t.Fatalf("linux without file falls to first candidate: got %q, want %q", got, homeKey)
	}
	writeTempFile(t, xdgKey)
	if got := ResolveKeyFile(Env{GOOS: "linux", XDGConfigHome: xdg, Home: home}); got != xdgKey {
		t.Fatalf("linux xdg key: got %q, want %q", got, xdgKey)
	}
	// Directory at candidate path does not satisfy fileExists.
	if err := os.Remove(xdgKey); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(xdgKey, 0o700); err != nil {
		t.Fatal(err)
	}
	writeTempFile(t, homeKey)
	if got := ResolveKeyFile(Env{GOOS: "linux", XDGConfigHome: xdg, Home: home}); got != homeKey {
		t.Fatalf("linux directory ignored: got %q, want %q", got, homeKey)
	}

	localApp := filepath.Join(tmp, "LocalAppData")
	roaming := filepath.Join(tmp, "Roaming")
	localKey := filepath.Join(localApp, "tona", "config", "api-key")
	roamingKey := filepath.Join(roaming, "tona", "api-key")

	// Default Windows path matches installer/core/sys.cpp (LOCALAPPDATA\tona\config).
	if got := ResolveKeyFile(Env{GOOS: "windows", UserConfigDir: roaming, LocalAppData: localApp}); got != localKey {
		t.Fatalf("windows default key: got %q, want %q", got, localKey)
	}
	writeTempFile(t, roamingKey)
	if got := ResolveKeyFile(Env{GOOS: "windows", UserConfigDir: roaming, LocalAppData: localApp}); got != roamingKey {
		t.Fatalf("windows fallback key: got %q, want %q", got, roamingKey)
	}
	writeTempFile(t, localKey)
	if got := ResolveKeyFile(Env{GOOS: "windows", UserConfigDir: roaming, LocalAppData: localApp}); got != localKey {
		t.Fatalf("windows local key: got %q, want %q", got, localKey)
	}

	// Fallback when all inputs are empty.
	wantEmpty := filepath.Join(".", "tona", "api-key")
	if got := ResolveKeyFile(Env{GOOS: "linux"}); got != wantEmpty {
		t.Fatalf("empty env key: got %q, want %q", got, wantEmpty)
	}
}

func TestResolveDataDirCrossOS(t *testing.T) {
	cases := []struct {
		name string
		env  Env
		want string
	}{
		{
			name: "linux default",
			env:  Env{GOOS: "linux", Home: "/home/alice"},
			want: filepath.Join("/home/alice", ".local", "share", "tona", "app"),
		},
		{
			name: "linux xdg override",
			env:  Env{GOOS: "linux", Home: "/home/alice", XDGDataHome: "/srv/data"},
			want: filepath.Join("/srv/data", "tona", "app"),
		},
		{
			name: "darwin",
			env:  Env{GOOS: "darwin", Home: "/Users/alice"},
			want: filepath.Join("/Users/alice", "Library", "Application Support", "tona", "app"),
		},
		{
			name: "windows",
			env:  Env{GOOS: "windows", LocalAppData: "/Users/alice/AppData/Local"},
			want: filepath.Join("/Users/alice/AppData/Local", "tona", "app"),
		},
		{
			name: "empty fallback",
			env:  Env{GOOS: "linux"},
			want: filepath.Join(".", "tona", "app"),
		},
	}
	for _, tc := range cases {
		if got := ResolveDataDir(tc.env); got != tc.want {
			t.Errorf("%s: got %q, want %q", tc.name, got, tc.want)
		}
	}
}

func TestResolveConfigDirIsTheFolderOfTheInstaller(t *testing.T) {
	cases := []struct {
		name string
		env  Env
		want string
	}{
		{"linux ignores XDG_CONFIG_HOME", Env{GOOS: "linux", Home: "/home/u", XDGConfigHome: "/x", UserConfigDir: "/x"}, "/home/u/.config/tona"},
		{"macos is not Application Support", Env{GOOS: "darwin", Home: "/Users/u", UserConfigDir: "/Users/u/Library/Application Support"}, "/Users/u/.config/tona"},
		{"windows", Env{GOOS: "windows", LocalAppData: `/L`, UserConfigDir: "/A"}, filepath.Join("/L", "tona", "config")},
		{"no home", Env{GOOS: "linux", UserConfigDir: "/cfg"}, filepath.Join("/cfg", "tona")},
		{"nothing", Env{}, filepath.Join(".", "tona")},
	}
	for _, c := range cases {
		if got := ResolveConfigDir(c.env); got != filepath.FromSlash(c.want) {
			t.Errorf("%s: ResolveConfigDir = %q, want %q", c.name, got, c.want)
		}
	}
}

// A token that an earlier version wrote below XDG_CONFIG_HOME moves into the folder of the installer, once.
func TestConfigPathAdoptsATokenFromTheLegacyFolder(t *testing.T) {
	home, xdg := t.TempDir(), t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("XDG_CONFIG_HOME", xdg)
	t.Setenv("AppData", xdg)              // Windows: where os.UserConfigDir points
	t.Setenv("LocalAppData", t.TempDir()) // Windows: the installer folder, not the real profile
	// The folder of earlier versions is wherever the platform's own config folder is: XDG_CONFIG_HOME on Linux,
	// Library/Application Support below HOME on macOS, AppData on Windows
	platform, err := os.UserConfigDir()
	if err != nil {
		t.Fatal(err)
	}
	legacy := filepath.Join(platform, "tona", "app-token")
	if err := os.MkdirAll(filepath.Dir(legacy), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(legacy, []byte("old-token"), 0o600); err != nil {
		t.Fatal(err)
	}
	want := filepath.Join(ResolveConfigDir(currentEnv()), "app-token")
	if got := ConfigPath("app-token"); got != want {
		t.Fatalf("ConfigPath = %q, want %q", got, want)
	}
	if b, err := os.ReadFile(want); err != nil || string(b) != "old-token" {
		t.Fatalf("token not adopted: %q, %v", b, err)
	}
	if _, err := os.Stat(legacy); err == nil {
		t.Fatal("the legacy file stays behind")
	}
	// A token in the new folder is never overwritten by a stale one.
	if err := os.WriteFile(legacy, []byte("stale"), 0o600); err != nil {
		t.Fatal(err)
	}
	ConfigPath("app-token")
	if b, _ := os.ReadFile(want); string(b) != "old-token" {
		t.Fatalf("the new token was replaced: %q", b)
	}
}
