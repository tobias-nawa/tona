// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
)

func plaintextZipBytes(t *testing.T) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	w, err := zw.Create("manifest.json")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = w.Write([]byte(`{"version":1,"created_at":"2026-12-10T02:00:00Z","files":[]}`))
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// A storage-side attacker can place a plaintext zip under a .tona-backup name; remote verify and restore
// must refuse it no matter what the passphrase field holds.
func TestBackupRemoteAPIRejectsPlaintextArchiveUnderEncryptedName(t *testing.T) {
	ts, client, dataDir, _ := newBackupTestServer(t)
	dav := startAPIFakeWebDAV(t, "davuser", "dav-secret-999")
	saveAndCheckRemoteWebDAVConfig(t, client, ts.URL, dav.URL, dataDir)

	const name = "tona-backup-2026-12-10-020000.tona-backup"
	put, _ := http.NewRequest(http.MethodPut, dav.URL+"/tona/"+name, bytes.NewReader(plaintextZipBytes(t)))
	put.SetBasicAuth("davuser", "dav-secret-999")
	resp, err := http.DefaultClient.Do(put)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()

	for _, ep := range []string{"/api/backup/remote/verify", "/api/backup/remote/restore"} {
		for _, pass := range []string{"", "archive-secret-pass"} {
			payload, _ := json.Marshal(map[string]any{"filename": name, "passphrase": pass, "confirm": true})
			r := doJSONReq(t, client, http.MethodPost, ts.URL+ep, payload)
			raw, _ := io.ReadAll(r.Body)
			_ = r.Body.Close()
			if r.StatusCode != http.StatusBadRequest || !strings.Contains(string(raw), "remote_encryption_required") {
				t.Fatalf("%s pass=%q = %d %s; want 400 remote_encryption_required", ep, pass, r.StatusCode, raw)
			}
		}
	}

	zipName := "tona-backup-2026-12-10-020000.zip"
	payload, _ := json.Marshal(map[string]any{"filename": zipName, "passphrase": "x", "confirm": true})
	for _, ep := range []string{"/api/backup/remote/verify", "/api/backup/remote/restore"} {
		r := doJSONReq(t, client, http.MethodPost, ts.URL+ep, payload)
		raw, _ := io.ReadAll(r.Body)
		_ = r.Body.Close()
		if r.StatusCode != http.StatusBadRequest || !strings.Contains(string(raw), "remote_encryption_required") {
			t.Fatalf("%s .zip = %d %s; want remote_encryption_required", ep, r.StatusCode, raw)
		}
	}
}
