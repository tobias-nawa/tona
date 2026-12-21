// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

// Package paths resolves Tona's cross-OS configuration, API key, and application data paths.
package paths

import (
	"os"
	"path/filepath"
	"runtime"
)

// Env captures OS and environment inputs for deterministic path resolution and cross-OS tests.
type Env struct {
	GOOS          string
	KeyFileEnv    string
	XDGConfigHome string
	XDGDataHome   string
	Home          string
	UserConfigDir string
	LocalAppData  string
}

func currentEnv() Env {
	home, _ := os.UserHomeDir()
	userCfg, _ := os.UserConfigDir()
	return Env{
		GOOS:          runtime.GOOS,
		KeyFileEnv:    os.Getenv("TONA_API_KEY_FILE"),
		XDGConfigHome: os.Getenv("XDG_CONFIG_HOME"),
		XDGDataHome:   os.Getenv("XDG_DATA_HOME"),
		Home:          home,
		UserConfigDir: userCfg,
		LocalAppData:  os.Getenv("LocalAppData"),
	}
}

// ConfigDir returns the per-user Tona config directory.
func ConfigDir() string {
	return ResolveConfigDir(currentEnv())
}

// ResolveConfigDir returns the per-user Tona config directory for env: the folder the installer and the tona command
// use (installer/core/sys.cpp config_dir), ~/.config/tona on Linux and macOS and %LOCALAPPDATA%\tona\config on Windows.
// XDG_CONFIG_HOME is not read, because the installer does not read it either: one folder holds the key, tona.conf and
// the tokens, and `tona uninstall` removes it whole.
func ResolveConfigDir(env Env) string {
	if env.GOOS == "windows" && env.LocalAppData != "" {
		return filepath.Join(env.LocalAppData, "tona", "config")
	}
	if env.GOOS != "windows" && env.Home != "" {
		return filepath.Join(env.Home, ".config", "tona")
	}
	dir := env.UserConfigDir
	if dir == "" {
		dir = "."
	}
	return filepath.Join(dir, "tona")
}

// legacyConfigDir is where earlier versions put the tokens: the platform's own config folder (XDG_CONFIG_HOME on
// Linux, Application Support on macOS, AppData on Windows). "" when it is the current folder.
func legacyConfigDir(env Env) string {
	if env.UserConfigDir == "" {
		return ""
	}
	old := filepath.Join(env.UserConfigDir, "tona")
	if old == ResolveConfigDir(env) {
		return ""
	}
	return old
}

// ConfigPath returns a file path inside ConfigDir (next to the engine key). A file that an earlier version left in
// the platform's config folder moves over once, so a sign-in token or an agent token stays valid.
func ConfigPath(name string) string {
	env := currentEnv()
	path := filepath.Join(ResolveConfigDir(env), name)
	if old := legacyConfigDir(env); old != "" {
		adoptLegacy(filepath.Join(old, name), path)
	}
	return path
}

// adoptLegacy moves old to path when path does not exist yet. Best effort: a failure leaves old where it is and the
// caller creates a new file, which is what a first start does anyway.
func adoptLegacy(old, path string) {
	if _, err := os.Lstat(path); err == nil {
		return
	}
	data, err := os.ReadFile(old)
	if err != nil {
		return
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return
	}
	if err := os.WriteFile(path, data, 0o600); err != nil {
		return
	}
	_ = os.Remove(old)
}

// DefaultKeyFile returns the engine API key path written by `tona setup`, honoring TONA_API_KEY_FILE.
// Matches installer/core/sys.cpp (LOCALAPPDATA\tona\config on Windows; ~/.config/tona on Unix/macOS). A key that an
// earlier version or a hand-made setup left below XDG_CONFIG_HOME or os.UserConfigDir() is still found, after the
// installer's folder.
func DefaultKeyFile() string {
	return ResolveKeyFile(currentEnv())
}

// ResolveKeyFile resolves the engine API key file path for env, checking candidates with fileExists.
func ResolveKeyFile(env Env) string {
	if env.KeyFileEnv != "" {
		return env.KeyFileEnv
	}
	candidates := keyFileCandidates(env)
	for _, p := range candidates {
		if fileExists(p) {
			return p
		}
	}
	if len(candidates) > 0 {
		return candidates[0]
	}
	return filepath.Join(".", "tona", "api-key")
}

func keyFileCandidates(env Env) []string {
	var candidates []string
	if env.GOOS == "windows" {
		if env.LocalAppData != "" {
			candidates = append(candidates, filepath.Join(env.LocalAppData, "tona", "config", "api-key"))
		}
		if env.UserConfigDir != "" {
			candidates = append(candidates, filepath.Join(env.UserConfigDir, "tona", "api-key"))
		}
		return candidates
	}
	if env.Home != "" {
		candidates = append(candidates, filepath.Join(env.Home, ".config", "tona", "api-key"))
	}
	if env.XDGConfigHome != "" {
		candidates = append(candidates, filepath.Join(env.XDGConfigHome, "tona", "api-key"))
	}
	if env.UserConfigDir != "" {
		candidates = append(candidates, filepath.Join(env.UserConfigDir, "tona", "api-key"))
	}
	return candidates
}

// DefaultDataDir returns tona/app in the user's application data folder:
// ~/.local/share (or XDG_DATA_HOME) on Linux, ~/Library/Application Support on macOS, LocalAppData on Windows.
func DefaultDataDir() string {
	return ResolveDataDir(currentEnv())
}

// ResolveDataDir resolves the application data directory for env.
func ResolveDataDir(env Env) string {
	var base string
	switch env.GOOS {
	case "windows":
		base = env.LocalAppData
	case "darwin":
		if env.Home != "" {
			base = filepath.Join(env.Home, "Library", "Application Support")
		}
	default:
		base = env.XDGDataHome
		if base == "" && env.Home != "" {
			base = filepath.Join(env.Home, ".local", "share")
		}
	}
	if base == "" {
		base = "."
	}
	return filepath.Join(base, "tona", "app")
}

func fileExists(path string) bool {
	if path == "" {
		return false
	}
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}
