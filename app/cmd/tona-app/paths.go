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
func defaultKeyFile() string {
	if f := os.Getenv("TONA_API_KEY_FILE"); f != "" {
		return f
	}
	return configPath("api-key")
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
