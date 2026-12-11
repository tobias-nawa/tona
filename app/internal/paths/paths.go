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

// ConfigDir returns the per-user Tona config directory (based on os.UserConfigDir).
func ConfigDir() string {
	return ResolveConfigDir(currentEnv())
}

// ResolveConfigDir returns the per-user Tona config directory for env.
func ResolveConfigDir(env Env) string {
	dir := env.UserConfigDir
	if dir == "" {
		dir = "."
	}
	return filepath.Join(dir, "tona")
}

// ConfigPath returns a file path inside ConfigDir (next to app-token and agent-token).
func ConfigPath(name string) string {
	return filepath.Join(ConfigDir(), name)
}

// DefaultKeyFile returns the engine API key path written by `tona setup`, honoring TONA_API_KEY_FILE.
// Matches installer/core/sys.cpp (LOCALAPPDATA\tona\config on Windows; XDG_CONFIG_HOME or ~/.config/tona on Unix/macOS)
// with a fileExists fallback to os.UserConfigDir() on macOS and Windows.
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
	if env.XDGConfigHome != "" {
		candidates = append(candidates, filepath.Join(env.XDGConfigHome, "tona", "api-key"))
	}
	if env.Home != "" {
		candidates = append(candidates, filepath.Join(env.Home, ".config", "tona", "api-key"))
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
