// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
)

// DefaultEngineURL resolves the local engine address from TONA_PORT, tona.conf, or DefaultURL.
func DefaultEngineURL() string {
	home, _ := os.UserHomeDir()
	return resolveEngineURL(
		runtime.GOOS,
		os.Getenv("TONA_PORT"),
		os.Getenv("XDG_CONFIG_HOME"),
		home,
		os.Getenv("LocalAppData"),
	)
}

func resolveEngineURL(goos, envPort, xdgConfig, home, localAppData string) string {
	if port, ok := parseValidPort(envPort); ok {
		return fmt.Sprintf("http://127.0.0.1:%d", port)
	}
	for _, conf := range confCandidates(goos, xdgConfig, home, localAppData) {
		if port, ok := readConfPort(conf); ok {
			return fmt.Sprintf("http://127.0.0.1:%d", port)
		}
	}
	return DefaultURL
}

func confCandidates(goos, xdgConfig, home, localAppData string) []string {
	var paths []string
	if goos == "windows" {
		if localAppData != "" {
			paths = append(paths, filepath.Join(localAppData, "tona", "config", "tona.conf"))
		}
		if home != "" {
			paths = append(paths, filepath.Join(home, ".config", "tona", "tona.conf"))
		}
		return paths
	}
	if xdgConfig != "" {
		paths = append(paths, filepath.Join(xdgConfig, "tona", "tona.conf"))
	}
	if home != "" {
		paths = append(paths, filepath.Join(home, ".config", "tona", "tona.conf"))
	}
	return paths
}

func readConfPort(path string) (int, bool) {
	f, err := os.Open(path)
	if err != nil {
		return 0, false
	}
	defer f.Close()
	sc := bufio.NewScanner(io.LimitReader(f, 64<<10))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok || strings.TrimSpace(k) != "TONA_PORT" {
			continue
		}
		v = strings.TrimSpace(v)
		if len(v) >= 2 && ((v[0] == '\'' && v[len(v)-1] == '\'') || (v[0] == '"' && v[len(v)-1] == '"')) {
			v = v[1 : len(v)-1]
		}
		if port, valid := parseValidPort(v); valid {
			return port, true
		}
	}
	return 0, false
}

func parseValidPort(raw string) (int, bool) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return 0, false
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 1024 || n > 65535 {
		return 0, false
	}
	return n, true
}
