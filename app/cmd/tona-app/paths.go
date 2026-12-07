// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
)

// configPath is a file in the Tona config folder, next to the engine key (~/.config/tona on Linux).
func configPath(name string) string {
	dir, err := os.UserConfigDir()
	if err != nil {
		dir = "."
	}
	return filepath.Join(dir, "tona", name)
}

// defaultKeyFile is the engine key that `tona setup` writes; TONA_API_KEY_FILE moves it, as for the client.
// On macOS, `tona setup` writes ~/.config/tona/api-key (not ~/Library/Application Support), so check XDG / ~/.config
// before falling back to os.UserConfigDir().
func defaultKeyFile() string {
	userCfg, _ := os.UserConfigDir()
	home, _ := os.UserHomeDir()
	return resolveKeyFile(
		runtime.GOOS,
		os.Getenv("TONA_API_KEY_FILE"),
		os.Getenv("XDG_CONFIG_HOME"),
		home,
		userCfg,
		os.Getenv("LocalAppData"),
	)
}

func fileExists(path string) bool {
	if path == "" {
		return false
	}
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

func resolveKeyFile(goos, envKey, xdgConfig, home, userCfg, localAppData string) string {
	if envKey != "" {
		return envKey
	}
	var candidates []string
	if goos == "windows" {
		if localAppData != "" {
			candidates = append(candidates, filepath.Join(localAppData, "tona", "config", "api-key"))
		}
		if userCfg != "" {
			candidates = append(candidates, filepath.Join(userCfg, "tona", "api-key"))
		}
	} else {
		if xdgConfig != "" {
			candidates = append(candidates, filepath.Join(xdgConfig, "tona", "api-key"))
		}
		if home != "" {
			candidates = append(candidates, filepath.Join(home, ".config", "tona", "api-key"))
		}
		if userCfg != "" {
			candidates = append(candidates, filepath.Join(userCfg, "tona", "api-key"))
		}
	}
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

// defaultDataDir is tona/app in the user's data folder: ~/.local/share (or XDG_DATA_HOME) on Linux, Application
// Support on macOS, LocalAppData on Windows.
func defaultDataDir() string {
	var base string
	switch runtime.GOOS {
	case "windows":
		base = os.Getenv("LocalAppData")
	case "darwin":
		if home, err := os.UserHomeDir(); err == nil {
			base = filepath.Join(home, "Library", "Application Support")
		}
	default:
		base = os.Getenv("XDG_DATA_HOME")
		if base == "" {
			if home, err := os.UserHomeDir(); err == nil {
				base = filepath.Join(home, ".local", "share")
			}
		}
	}
	if base == "" {
		base = "."
	}
	return filepath.Join(base, "tona", "app")
}

// openBrowser hands the link to the desktop's opener. The link is an argument of that program for a moment, which
// other local users may see in the process list (SECURITY.md: a hostile local user is out of scope).
func openBrowser(link string) error {
	var cmd *exec.Cmd
	switch runtime.GOOS {
	case "windows":
		cmd = exec.Command("rundll32", "url.dll,FileProtocolHandler", link)
	case "darwin":
		cmd = exec.Command("open", link)
	default:
		cmd = exec.Command("xdg-open", link)
	}
	if err := cmd.Start(); err != nil {
		return err
	}
	go func() { _ = cmd.Wait() }()
	return nil
}
