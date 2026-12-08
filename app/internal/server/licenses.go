// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
	"os"
	"path/filepath"
	"strings"
)

// LocalWorkspaceNotice is the single quiet notice shown under Settings -> About & Licenses (#606).
const LocalWorkspaceNotice = "Tona runs locally on your PC and connects your chats, notes, and documents so your assistant gets smarter with everything you add. Nothing leaves your machine."

const maxLicenseBytes = 2 << 20

// LicenseInfo is returned by GET /api/licenses.
type LicenseInfo struct {
	Version        string `json:"version"`
	License        string `json:"license"`
	Notice         string `json:"notice"`
	ThirdPartyText string `json:"third_party_text"`
}

func (s *api) licenseRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/licenses", s.sessions.require(s.getLicenses))
}

func (s *api) getLicenses(w http.ResponseWriter, _ *http.Request) {
	statePath := s.stateFilePath()
	ver := cleanVersion(s.cfg.Version)
	if ver == "" {
		ver = detectReleaseVersion(statePath)
	}
	if ver == "" {
		ver = DefaultVersion
	}
	writeJSON(w, http.StatusOK, LicenseInfo{
		Version:        ver,
		License:        "MIT",
		Notice:         LocalWorkspaceNotice,
		ThirdPartyText: loadThirdPartyLicenses(s.cfg.LicensePath, statePath),
	})
}

func loadThirdPartyLicenses(explicitPath, statePath string) string {
	for _, p := range licenseCandidatePaths(explicitPath, statePath) {
		if text := readLicenseFile(p); text != "" {
			return text
		}
	}
	return fallbackThirdPartyLicenses
}

func licenseCandidatePaths(explicitPath, statePath string) []string {
	var paths []string
	if p := strings.TrimSpace(explicitPath); p != "" {
		paths = append(paths, p)
	}
	if exe, err := os.Executable(); err == nil {
		dir := filepath.Dir(exe)
		paths = append(paths,
			filepath.Join(dir, "tona-LICENSES.txt"),
			filepath.Join(dir, "..", "runtime", "tona-LICENSES.txt"),
		)
	}
	if statePath != "" {
		root := filepath.Dir(statePath)
		paths = append(paths,
			filepath.Join(root, "current", "tona-LICENSES.txt"),
			filepath.Join(root, "current", "bin", "tona-LICENSES.txt"),
			filepath.Join(root, "current", "runtime", "tona-LICENSES.txt"),
		)
	}
	if cwd, err := os.Getwd(); err == nil {
		paths = append(paths,
			filepath.Join(cwd, "licenses", "go-app-LICENSES.txt"),
			filepath.Join(cwd, "..", "licenses", "go-app-LICENSES.txt"),
		)
	}
	return paths
}

func readLicenseFile(path string) string {
	info, err := os.Stat(path)
	if err != nil || info.IsDir() || info.Size() == 0 || info.Size() > maxLicenseBytes {
		return ""
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(data))
}

const fallbackThirdPartyLicenses = `Tona
License: MIT
Copyright (c) the Tona contributors.

==============================================================================
Go standard library & compiled Go modules (tona-app)
==============================================================================
- Go standard library (BSD-3-Clause)
- modernc.org/sqlite (BSD-3-Clause)
- modernc.org/libc, modernc.org/mathutil, modernc.org/memory (BSD-3-Clause)
- github.com/dustin/go-humanize (MIT)
- github.com/google/uuid (BSD-3-Clause)
- github.com/mattn/go-isatty (MIT)
- github.com/ncruces/go-strftime (MIT)
- github.com/remyoudompheng/bigfft (BSD-3-Clause)
- golang.org/x/sys (BSD-3-Clause)

==============================================================================
Embedded UI fonts
==============================================================================
- Schibsted Grotesk (SIL Open Font License 1.1)
- JetBrains Mono (SIL Open Font License 1.1)

==============================================================================
Document parsing & engine third-party libraries
==============================================================================
- PDFium (Apache-2.0 / BSD-3-Clause)
- ggml (MIT)
- nlohmann/json (MIT)
- cpp-httplib (MIT)
- OpenSSL (Apache-2.0)
- FTXUI (MIT)
`
