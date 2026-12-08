// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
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
	writeFile(t, licFile, "Tona MIT License\nThird-party: modernc.org/sqlite, Schibsted Grotesk (OFL 1.1)\n")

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
