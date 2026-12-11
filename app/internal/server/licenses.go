// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"io"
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
			filepath.Join(dir, "..", "lib", "tona-LICENSES.txt"),
			filepath.Join(dir, "..", "runtime", "tona-LICENSES.txt"),
		)
	}
	if statePath != "" {
		root := filepath.Dir(statePath)
		paths = append(paths,
			filepath.Join(root, "current", "tona-LICENSES.txt"),
			filepath.Join(root, "current", "bin", "tona-LICENSES.txt"),
			filepath.Join(root, "current", "lib", "tona-LICENSES.txt"),
			filepath.Join(root, "current", "runtime", "tona-LICENSES.txt"),
		)
	}
	return paths
}

// readRegularFile rejects non-regular files (directories, FIFOs, devices) and reads at most maxBytes bytes.
func readRegularFile(path string, maxBytes int64) ([]byte, bool) {
	if pre, err := os.Stat(path); err != nil || !pre.Mode().IsRegular() || pre.Size() > maxBytes {
		return nil, false
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, false
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Size() > maxBytes {
		return nil, false
	}
	data, err := io.ReadAll(io.LimitReader(f, maxBytes+1))
	if err != nil || int64(len(data)) > maxBytes {
		return nil, false
	}
	return data, true
}

func readLicenseFile(path string) string {
	data, ok := readRegularFile(path, maxLicenseBytes)
	if !ok || len(data) == 0 {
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
- github.com/gen2brain/gav1d (BSD-2-Clause / AOM Patent License 1.0)
- github.com/google/uuid (BSD-3-Clause)
- github.com/kr/fs (BSD-3-Clause)
- github.com/mattn/go-isatty (MIT)
- github.com/ncruces/go-strftime (MIT)
- github.com/pkg/sftp (BSD-2-Clause)
- github.com/remyoudompheng/bigfft (BSD-3-Clause)
- golang.org/x/crypto (BSD-3-Clause)
- golang.org/x/sys (BSD-3-Clause)

==============================================================================
Embedded UI fonts
==============================================================================
- IBM Plex Sans (SIL Open Font License 1.1)
- JetBrains Mono (SIL Open Font License 1.1)

==============================================================================
Document parsing & engine third-party libraries
==============================================================================
- PDFium (Apache-2.0 / BSD-3-Clause)
- ggml (MIT)
- nlohmann/json (MIT)
- cpp-httplib (MIT)
- OpenSSL (Apache-2.0)
- Opus (BSD-3-Clause)
- FTXUI (MIT)
- stb (stb_image, stb_vorbis) (MIT / Public Domain)
- dr_libs (dr_mp3, dr_flac) (MIT-0 / Public Domain)
`
