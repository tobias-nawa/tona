// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"github.com/tobias-nawa/tona/app/internal/browser"
	"github.com/tobias-nawa/tona/app/internal/paths"
)

// configPath is a file in the Tona config folder, next to the engine key (~/.config/tona on Linux).
func configPath(name string) string {
	return paths.ConfigPath(name)
}

// defaultKeyFile is the engine key that `tona setup` writes; TONA_API_KEY_FILE moves it, as for the client.
func defaultKeyFile() string {
	return paths.DefaultKeyFile()
}

// defaultDataDir is tona/app in the user's data folder: ~/.local/share (or XDG_DATA_HOME) on Linux, Application
// Support on macOS, LocalAppData on Windows.
func defaultDataDir() string {
	return paths.DefaultDataDir()
}

// openBrowser hands the link to the desktop's opener. The link is an argument of that program for a moment, which
// other local users may see in the process list (SECURITY.md: a hostile local user is out of scope).
func openBrowser(link string) error {
	return browser.Open(link)
}
