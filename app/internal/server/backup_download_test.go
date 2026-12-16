// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBackupAPIDownloadReportsSkippedFileWarnings(t *testing.T) {
	ts, client, dataDir, _ := newBackupTestServer(t)
	if err := os.WriteFile(filepath.Join(dataDir, "notes", "CON.md"), []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	resp := doJSONReq(t, client, http.MethodPost, ts.URL+"/api/backup/create", []byte(`{"mode":"download"}`))
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || resp.Header.Get("X-Backup-Warnings") != "1" {
		t.Fatalf("status=%d X-Backup-Warnings=%q; want 200 and 1", resp.StatusCode, resp.Header.Get("X-Backup-Warnings"))
	}
	if sum, _ := url.PathUnescape(resp.Header.Get("X-Backup-Warning-Summary")); !strings.Contains(sum, "CON.md") {
		t.Fatalf("warning summary = %q; want it to name CON.md", sum)
	}
}
