// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
)

var semverPattern = regexp.MustCompile(`^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?$`)

// DefaultVersion is used when no build version or release symlink is present.
const DefaultVersion = "dev"

// UpdateCommand is the CLI command shown in the update banner.
const UpdateCommand = "tona update"

// maxStateFileBytes caps cached state.json reads so malformed files stay bounded.
const maxStateFileBytes = 64 << 10

// UpdateStatus is returned by GET /api/update-status (read-only from local state.json, zero network calls).
type UpdateStatus struct {
	Available bool   `json:"available"`
	Version   string `json:"version"`
	Current   string `json:"current"`
	Command   string `json:"command"`
}

type cachedUpdateState struct {
	Checks           *bool  `json:"checks"`
	Available        *bool  `json:"available"`
	Version          string `json:"version"`
	LatestVersion    string `json:"latest_version"`
	AvailableVersion string `json:"available_version"`
	Current          string `json:"current"`
	CurrentVersion   string `json:"current_version"`
}

func (s *api) updateStatusRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/update-status", s.sessions.require(s.getUpdateStatus))
}

func (s *api) getUpdateStatus(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, readUpdateStatus(s.stateFilePath(), s.cfg.Version))
}

func (s *api) stateFilePath() string {
	if p := strings.TrimSpace(s.cfg.StatePath); p != "" {
		return p
	}
	if p := strings.TrimSpace(os.Getenv("TONA_STATE_FILE")); p != "" {
		return p
	}
	return defaultStateFilePath()
}

func defaultStateFilePath() string {
	if dir := strings.TrimSpace(os.Getenv("TONA_INSTALL_DIR")); dir != "" {
		return filepath.Join(dir, "state.json")
	}
	if runtime.GOOS == "windows" {
		if app := strings.TrimSpace(os.Getenv("LocalAppData")); app != "" {
			return filepath.Join(app, "tona", "state.json")
		}
	}
	if data := strings.TrimSpace(os.Getenv("XDG_DATA_HOME")); data != "" {
		return filepath.Join(data, "tona", "state.json")
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		return filepath.Join(home, ".local", "share", "tona", "state.json")
	}
	return ""
}

func readUpdateStatus(statePath, cfgVersion string) UpdateStatus {
	cur := cleanVersion(cfgVersion)
	if cur == "" {
		cur = detectReleaseVersion(statePath)
	}
	if cur == "" {
		cur = DefaultVersion
	}
	out := UpdateStatus{Current: cur, Command: UpdateCommand}
	if statePath == "" {
		return out
	}
	data, ok := readRegularFile(statePath, maxStateFileBytes)
	if !ok {
		return out
	}
	var st cachedUpdateState
	if json.Unmarshal(data, &st) != nil {
		return out
	}
	if cur == DefaultVersion {
		if c := firstCleanVersion(st.CurrentVersion, st.Current); c != "" {
			out.Current = c
		}
	}
	if st.Checks != nil && !*st.Checks {
		return out
	}
	ver := firstCleanVersion(st.AvailableVersion, st.LatestVersion, st.Version)
	out.Version = ver
	out.Available = isUpdateAvailable(st.Available, ver, out.Current)
	if !out.Available {
		out.Version = ""
	}
	return out
}

func isUpdateAvailable(flag *bool, ver, current string) bool {
	if ver == "" {
		return false
	}
	if flag != nil {
		if !*flag {
			return false
		}
		return ver != current
	}
	if current == "" || current == DefaultVersion {
		return false
	}
	return compareSemver(ver, current) > 0
}

func detectReleaseVersion(statePath string) string {
	if statePath == "" {
		return ""
	}
	target, err := os.Readlink(filepath.Join(filepath.Dir(statePath), "current"))
	if err != nil {
		return ""
	}
	return cleanVersion(filepath.Base(target))
}

func firstCleanVersion(vals ...string) string {
	for _, v := range vals {
		if c := cleanVersion(v); c != "" {
			return c
		}
	}
	return ""
}

func cleanVersion(raw string) string {
	s := strings.TrimSpace(raw)
	s = strings.TrimPrefix(strings.TrimPrefix(s, "v"), "V")
	if len(s) > 48 || !semverPattern.MatchString(s) {
		return ""
	}
	return s
}

func compareSemver(a, b string) int {
	pa, okA := parseSemverCore(a)
	pb, okB := parseSemverCore(b)
	if !okA || !okB {
		return 0
	}
	for i := range 3 {
		if pa[i] != pb[i] {
			if pa[i] > pb[i] {
				return 1
			}
			return -1
		}
	}
	return 0
}

func parseSemverCore(v string) ([3]int, bool) {
	core := strings.SplitN(strings.SplitN(v, "+", 2)[0], "-", 2)[0]
	parts := strings.Split(core, ".")
	if len(parts) < 2 || len(parts) > 3 {
		return [3]int{}, false
	}
	var out [3]int
	for i, p := range parts {
		n, err := strconv.Atoi(p)
		if err != nil || n < 0 {
			return [3]int{}, false
		}
		out[i] = n
	}
	return out, true
}
