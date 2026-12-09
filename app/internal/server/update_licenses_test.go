// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestUpdateStatusEndpoint(t *testing.T) {
	dir := t.TempDir()
	statePath := filepath.Join(dir, "state.json")
	f := newFixture(t, "http://127.0.0.1:1", "")
	f.cfg.Version = "1.0.0"
	f.cfg.StatePath = statePath
	f.h = New(f.cfg)
	f.login(t)

	// 1. Missing state.json -> available: false.
	got := getUpdateStatusJSON(t, f)
	if got.Available || got.Current != "1.0.0" || got.Command != "tona update" {
		t.Fatalf("missing state.json: got %+v", got)
	}

	// 2. Up-to-date state.json -> available: false.
	writeFile(t, statePath, `{"available":false,"version":"1.0.0","current":"1.0.0"}`)
	got = getUpdateStatusJSON(t, f)
	if got.Available || got.Version != "" {
		t.Fatalf("up-to-date state.json: got %+v", got)
	}

	// 3. Explicit available update -> available: true, version: "1.0.1".
	writeFile(t, statePath, `{"available":true,"version":"1.0.1","current":"1.0.0"}`)
	got = getUpdateStatusJSON(t, f)
	if !got.Available || got.Version != "1.0.1" || got.Current != "1.0.0" || got.Command != "tona update" {
		t.Fatalf("available update: got %+v", got)
	}

	// 4. Semver comparison without explicit available flag.
	writeFile(t, statePath, `{"latest_version":"v1.2.0"}`)
	got = getUpdateStatusJSON(t, f)
	if !got.Available || got.Version != "1.2.0" {
		t.Fatalf("semver update: got %+v", got)
	}

	// 5. Corrupt JSON degrades cleanly without error.
	writeFile(t, statePath, `{not-json`)
	got = getUpdateStatusJSON(t, f)
	if got.Available {
		t.Fatalf("corrupt state.json should report available=false: %+v", got)
	}
}

func TestLicensesEndpoint(t *testing.T) {
	dir := t.TempDir()
	licFile := filepath.Join(dir, "tona-LICENSES.txt")
	writeFile(t, licFile, "Tona MIT License\nThird-party: modernc.org/sqlite, IBM Plex Sans (OFL 1.1)\n")

	f := newFixture(t, "http://127.0.0.1:1", "")
	f.cfg.Version = "1.0.0"
	f.cfg.LicensePath = licFile
	f.h = New(f.cfg)
	f.login(t)

	got := getLicensesJSON(t, f)
	if got.Version != "1.0.0" || got.License != "MIT" {
		t.Fatalf("unexpected header fields: %+v", got)
	}
	if got.Notice != LocalWorkspaceNotice {
		t.Fatalf("unexpected notice: %q", got.Notice)
	}
	if !strings.Contains(got.ThirdPartyText, "modernc.org/sqlite") {
		t.Fatalf("expected license file content, got %q", got.ThirdPartyText)
	}

	// Fallback when explicit file does not exist still returns non-empty MIT + third-party text.
	if text := loadThirdPartyLicenses(filepath.Join(dir, "missing.txt"), ""); !strings.Contains(text, "MIT") {
		t.Fatalf("expected non-empty fallback license text, got %q", text)
	}
}

func TestLicensesHardeningNoCwdFallbackAndBoundedReads(t *testing.T) {
	cwdDir := t.TempDir()
	licDir := filepath.Join(cwdDir, "licenses")
	if err := os.MkdirAll(licDir, 0o700); err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(licDir, "go-app-LICENSES.txt"), "POISON-CWD-LICENSE")
	origWD, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(cwdDir); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(origWD) })

	for _, p := range licenseCandidatePaths("", "") {
		if strings.HasPrefix(p, cwdDir) {
			t.Fatalf("licenseCandidatePaths must not include cwd path: %q", p)
		}
	}
	if text := loadThirdPartyLicenses("", ""); strings.Contains(text, "POISON-CWD-LICENSE") {
		t.Fatalf("loadThirdPartyLicenses read untrusted cwd file: %q", text)
	}
	// Directory and oversized files must be rejected by readLicenseFile.
	if text := readLicenseFile(licDir); text != "" {
		t.Fatalf("directory should not be read as license file: %q", text)
	}
	bigFile := filepath.Join(cwdDir, "oversized.txt")
	if err := os.WriteFile(bigFile, make([]byte, maxLicenseBytes+64), 0o600); err != nil {
		t.Fatal(err)
	}
	if text := readLicenseFile(bigFile); text != "" {
		t.Fatalf("oversized license file should be rejected")
	}
}

func TestUpdateStatusHardeningChecksSemverAndStatePath(t *testing.T) {
	dir := t.TempDir()
	statePath := filepath.Join(dir, "state.json")

	// checks: false suppresses update notification even when available_version is newer.
	writeFile(t, statePath, `{"checks":false,"available":true,"available_version":"2.0.0","current":"1.0.0"}`)
	if got := readUpdateStatus(statePath, "1.0.0"); got.Available || got.Version != "" {
		t.Fatalf("checks=false should suppress update banner: %+v", got)
	}
	// checks: true enables update notification.
	writeFile(t, statePath, `{"checks":true,"available_version":"2.1.0-rc.1"}`)
	if got := readUpdateStatus(statePath, "1.0.0"); !got.Available || got.Version != "2.1.0-rc.1" {
		t.Fatalf("checks=true with valid prerelease semver failed: %+v", got)
	}
	// Strict semver validation rejects malformed or injected version strings.
	for _, bad := range []string{"1.2", "<script>1.0.0</script>", "1.0.0;rm", "1.0.0+meta", "../2.0.0", "dev"} {
		if got := cleanVersion(bad); got != "" {
			t.Errorf("cleanVersion(%q) = %q, want empty", bad, got)
		}
		writeFile(t, statePath, `{"available":true,"version":`+jsonString(t, bad)+`}`)
		if st := readUpdateStatus(statePath, "1.0.0"); st.Available || st.Version != "" {
			t.Errorf("bad version %q should not report available update: %+v", bad, st)
		}
	}
	// Non-regular (directory) and oversized state.json degrade cleanly.
	if st := readUpdateStatus(dir, "1.0.0"); st.Available {
		t.Fatalf("directory state path should not report available: %+v", st)
	}
	bigState := filepath.Join(dir, "big.json")
	if err := os.WriteFile(bigState, make([]byte, maxStateFileBytes+64), 0o600); err != nil {
		t.Fatal(err)
	}
	if st := readUpdateStatus(bigState, "1.0.0"); st.Available {
		t.Fatalf("oversized state.json should not report available: %+v", st)
	}
	assertDefaultStateFilePath(t, dir)
}

func assertDefaultStateFilePath(t *testing.T, dir string) {
	t.Helper()
	// defaultStateFilePath honors TONA_INSTALL_DIR and the platform data directory consistently.
	t.Setenv("TONA_INSTALL_DIR", filepath.Join(dir, "install"))
	if got := defaultStateFilePath(); got != filepath.Join(dir, "install", "state.json") {
		t.Fatalf("TONA_INSTALL_DIR ignored: %q", got)
	}
	t.Setenv("TONA_INSTALL_DIR", "")
	if runtime.GOOS == "windows" {
		t.Setenv("LOCALAPPDATA", filepath.Join(dir, "localappdata"))
		if got := defaultStateFilePath(); got != filepath.Join(dir, "localappdata", "tona", "state.json") {
			t.Fatalf("LOCALAPPDATA ignored: %q", got)
		}
		return
	}
	t.Setenv("XDG_DATA_HOME", filepath.Join(dir, "xdg"))
	if got := defaultStateFilePath(); got != filepath.Join(dir, "xdg", "tona", "state.json") {
		t.Fatalf("XDG_DATA_HOME ignored: %q", got)
	}
}

func jsonString(t *testing.T, s string) string {
	t.Helper()
	b, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func getUpdateStatusJSON(t *testing.T, f *fixture) UpdateStatus {
	t.Helper()
	res := f.do(t, f.api(http.MethodGet, "/api/update-status", ""))
	if res.Code != http.StatusOK {
		t.Fatalf("GET /api/update-status: %d %s", res.Code, res.Body)
	}
	var out UpdateStatus
	if err := json.Unmarshal(res.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	return out
}

func getLicensesJSON(t *testing.T, f *fixture) LicenseInfo {
	t.Helper()
	res := f.do(t, f.api(http.MethodGet, "/api/licenses", ""))
	if res.Code != http.StatusOK {
		t.Fatalf("GET /api/licenses: %d %s", res.Code, res.Body)
	}
	var out LicenseInfo
	if err := json.Unmarshal(res.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	return out
}

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}
