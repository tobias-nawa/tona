// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/backup"
	"golang.org/x/crypto/ssh"
)

func TestBackupRemoteAPIAuthRequired(t *testing.T) {
	ts, _, _, _ := newBackupTestServer(t)
	for _, tc := range []struct {
		method string
		path   string
	}{
		{http.MethodPut, "/api/backup/config"},
		{http.MethodPost, "/api/backup/run"},
		{http.MethodGet, "/api/backup/archives"},
		{http.MethodPost, "/api/backup/remote/test"},
		{http.MethodPost, "/api/backup/remote/verify"},
		{http.MethodPost, "/api/backup/remote/restore"},
	} {
		req, _ := http.NewRequest(tc.method, ts.URL+tc.path, strings.NewReader(`{}`))
		req.Host = "127.0.0.1:8667"
		req.Header.Set("Origin", "http://127.0.0.1:8667")
		req.Header.Set("X-Tona-App", "1")
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("%s %s: %v", tc.method, tc.path, err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusUnauthorized {
			t.Errorf("%s %s status = %d; want 401", tc.method, tc.path, resp.StatusCode)
		}
	}
}

func startAPIFakeWebDAV(t *testing.T, user, pass string) *httptest.Server {
	t.Helper()
	wantAuth := "Basic " + base64.StdEncoding.EncodeToString([]byte(user+":"+pass))
	var mu sync.Mutex
	files := map[string][]byte{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != wantAuth {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		clean := path.Clean("/" + strings.TrimPrefix(r.URL.Path, "/"))
		switch r.Method {
		case "MKCOL":
			w.WriteHeader(http.StatusCreated)
		case "PROPFIND":
			mu.Lock()
			var b strings.Builder
			b.WriteString(`<?xml version="1.0" encoding="utf-8"?><D:multistatus xmlns:D="DAV:">`)
			fmt.Fprintf(&b, `<D:response><D:href>%s/</D:href><D:propstat><D:prop><D:resourcetype><D:collection/></D:resourcetype></D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response>`, clean)
			for k, v := range files {
				if path.Dir(k) == clean {
					fmt.Fprintf(&b, `<D:response><D:href>%s</D:href><D:propstat><D:prop><D:getcontentlength>%d</D:getcontentlength><D:getlastmodified>%s</D:getlastmodified><D:resourcetype/></D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response>`,
						k, len(v), time.Now().UTC().Format(http.TimeFormat))
				}
			}
			b.WriteString(`</D:multistatus>`)
			mu.Unlock()
			w.WriteHeader(http.StatusMultiStatus)
			_, _ = io.WriteString(w, b.String())
		case http.MethodPut:
			body, _ := io.ReadAll(r.Body)
			mu.Lock()
			files[clean] = body
			mu.Unlock()
			w.WriteHeader(http.StatusCreated)
		case "MOVE":
			dst := strings.TrimSpace(r.Header.Get("Destination"))
			if idx := strings.Index(dst, "://"); idx >= 0 {
				rest := dst[idx+3:]
				if slash := strings.IndexByte(rest, '/'); slash >= 0 {
					dst = rest[slash:]
				}
			}
			dst = path.Clean("/" + strings.TrimPrefix(dst, "/"))
			mu.Lock()
			data, ok := files[clean]
			if ok {
				files[dst] = data
				delete(files, clean)
			}
			mu.Unlock()
			if !ok {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			w.WriteHeader(http.StatusCreated)
		case http.MethodGet:
			mu.Lock()
			data, ok := files[clean]
			mu.Unlock()
			if !ok {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(data)
		case http.MethodDelete:
			mu.Lock()
			delete(files, clean)
			mu.Unlock()
			w.WriteHeader(http.StatusNoContent)
		default:
			w.WriteHeader(http.StatusMethodNotAllowed)
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestBackupRemoteAPISecretsIsolationAndEndToEndRestore(t *testing.T) {
	ts, client, dataDir, _ := newBackupTestServer(t)
	dav := startAPIFakeWebDAV(t, "davuser", "dav-secret-999")
	saveAndCheckRemoteWebDAVConfig(t, client, ts.URL, dav.URL, dataDir)
	runAndRestoreRemoteWebDAV(t, client, ts.URL, dataDir)
}

func saveAndCheckRemoteWebDAVConfig(t *testing.T, client *http.Client, baseURL, davURL, dataDir string) {
	t.Helper()
	noEncPayload, _ := json.Marshal(map[string]any{
		"target_type":     "webdav",
		"encrypt_enabled": false,
		"webdav":          map[string]any{"url": davURL, "username": "davuser", "allow_insecure_http": true},
		"webdav_password": "dav-secret-999",
	})
	resp := doJSONReq(t, client, http.MethodPut, baseURL+"/api/backup/config", noEncPayload)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("remote without encryption status = %d; want 400", resp.StatusCode)
	}

	testPayload, _ := json.Marshal(map[string]any{
		"target_type":     "webdav",
		"webdav":          map[string]any{"url": davURL, "prefix": "tona", "username": "davuser", "allow_insecure_http": true},
		"webdav_password": "dav-secret-999",
	})
	tResp := doJSONReq(t, client, http.MethodPost, baseURL+"/api/backup/remote/test", testPayload)
	tRaw, _ := io.ReadAll(tResp.Body)
	_ = tResp.Body.Close()
	if tResp.StatusCode != http.StatusOK || !strings.Contains(string(tRaw), `"ok":true`) {
		t.Fatalf("remote test = %d %s", tResp.StatusCode, string(tRaw))
	}

	savePayload, _ := json.Marshal(map[string]any{
		"target_type": "webdav", "enabled": true, "schedule": "daily", "hour": 3, "keep_count": 3,
		"encrypt_enabled": true, "passphrase": "archive-secret-pass",
		"webdav":          map[string]any{"url": davURL, "prefix": "tona", "username": "davuser", "allow_insecure_http": true},
		"webdav_password": "dav-secret-999",
	})
	sResp := doJSONReq(t, client, http.MethodPut, baseURL+"/api/backup/config", savePayload)
	sRaw, _ := io.ReadAll(sResp.Body)
	_ = sResp.Body.Close()
	if sResp.StatusCode != http.StatusOK {
		t.Fatalf("PUT config = %d %s", sResp.StatusCode, string(sRaw))
	}
	if strings.Contains(string(sRaw), "dav-secret-999") || strings.Contains(string(sRaw), "archive-secret-pass") {
		t.Fatalf("PUT /api/backup/config leaked secrets: %s", string(sRaw))
	}
	cfgBytes, _ := os.ReadFile(filepath.Join(dataDir, backup.ConfigFilename))
	if strings.Contains(string(cfgBytes), "dav-secret-999") {
		t.Fatalf("backup-config.json leaked remote secret")
	}
	if runtime.GOOS != "windows" {
		fi, err := os.Stat(filepath.Join(dataDir, backup.RemoteSecretsFilename))
		if err != nil || fi.Mode().Perm() != 0o600 {
			t.Fatalf("secrets file mode = %v, err=%v; want 0600", fi.Mode().Perm(), err)
		}
	}
}

func runAndRestoreRemoteWebDAV(t *testing.T, client *http.Client, baseURL, dataDir string) {
	t.Helper()
	rRun := doJSONReq(t, client, http.MethodPost, baseURL+"/api/backup/run", []byte(`{}`))
	var runOut struct {
		OK       bool   `json:"ok"`
		Filename string `json:"filename"`
	}
	_ = json.NewDecoder(rRun.Body).Decode(&runOut)
	_ = rRun.Body.Close()
	if rRun.StatusCode != http.StatusOK || !runOut.OK || !strings.HasSuffix(runOut.Filename, ".tona-backup") {
		t.Fatalf("POST /api/backup/run = %d %+v", rRun.StatusCode, runOut)
	}

	rList, err := client.Get(baseURL + "/api/backup/archives")
	if err != nil {
		t.Fatalf("GET archives: %v", err)
	}
	var listOut struct {
		TargetType string               `json:"target_type"`
		Archives   []backup.ArchiveInfo `json:"archives"`
	}
	_ = json.NewDecoder(rList.Body).Decode(&listOut)
	_ = rList.Body.Close()
	if rList.StatusCode != http.StatusOK || listOut.TargetType != "webdav" || len(listOut.Archives) != 1 {
		t.Fatalf("GET archives = %d %+v", rList.StatusCode, listOut)
	}

	verPayload, _ := json.Marshal(map[string]any{"filename": runOut.Filename, "passphrase": "archive-secret-pass"})
	rVer := doJSONReq(t, client, http.MethodPost, baseURL+"/api/backup/remote/verify", verPayload)
	_ = rVer.Body.Close()
	if rVer.StatusCode != http.StatusOK {
		t.Fatalf("remote verify status = %d; want 200", rVer.StatusCode)
	}

	_ = os.WriteFile(filepath.Join(dataDir, "notes", "hello.md"), []byte("corrupted local state"), 0o600)
	restPayload, _ := json.Marshal(map[string]any{
		"filename": runOut.Filename, "passphrase": "archive-secret-pass", "confirm": true,
	})
	rRest := doJSONReq(t, client, http.MethodPost, baseURL+"/api/backup/remote/restore", restPayload)
	restBody, _ := io.ReadAll(rRest.Body)
	_ = rRest.Body.Close()
	if rRest.StatusCode != http.StatusOK {
		t.Fatalf("remote restore = %d %s", rRest.StatusCode, string(restBody))
	}
	got, _ := os.ReadFile(filepath.Join(dataDir, "notes", "hello.md"))
	if string(got) != "# Hello\nBackup API test.\n" {
		t.Fatalf("restored note = %q", string(got))
	}
}

func TestBackupRemoteAPISFTPHostKeyProbeAndMismatch(t *testing.T) {
	ts, client, _, _ := newBackupTestServer(t)

	_, hostPriv, _ := ed25519.GenerateKey(rand.Reader)
	signer, _ := ssh.NewSignerFromKey(hostPriv)
	wantFP := ssh.FingerprintSHA256(signer.PublicKey())
	srvCfg := &ssh.ServerConfig{NoClientAuth: true}
	srvCfg.AddHostKey(signer)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			go func(conn net.Conn) {
				defer conn.Close()
				_, _, _, _ = ssh.NewServerConn(conn, srvCfg)
			}(c)
		}
	}()
	host, portStr, _ := net.SplitHostPort(ln.Addr().String())
	port, _ := strconv.Atoi(portStr)

	// Unpinned test probes host key and returns needs_host_key_trust=true.
	probeBody, _ := json.Marshal(map[string]any{
		"target_type": "sftp",
		"sftp": map[string]any{
			"host": host, "port": port, "username": "alice", "auth_mode": "password",
		},
		"sftp_password": "secret",
	})
	pResp := doJSONReq(t, client, http.MethodPost, ts.URL+"/api/backup/remote/test", probeBody)
	var probeRes backup.RemoteTestResult
	_ = json.NewDecoder(pResp.Body).Decode(&probeRes)
	_ = pResp.Body.Close()
	if pResp.StatusCode != http.StatusOK || !probeRes.NeedsHostKeyTrust || probeRes.HostKeyFingerprint != wantFP {
		t.Fatalf("SFTP probe = %d %+v; want fp=%q", pResp.StatusCode, probeRes, wantFP)
	}

	// Wrong pinned fingerprint returns 400 host_key_mismatch.
	badBody, _ := json.Marshal(map[string]any{
		"target_type": "sftp",
		"sftp": map[string]any{
			"host": host, "port": port, "username": "alice", "auth_mode": "password",
			"host_key_fingerprint": "SHA256:BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB",
		},
		"sftp_password": "secret",
	})
	bResp := doJSONReq(t, client, http.MethodPost, ts.URL+"/api/backup/remote/test", badBody)
	assertSFTPHostKeyMismatchEnvelope(t, bResp, wantFP)
}

func assertSFTPHostKeyMismatchEnvelope(t *testing.T, resp *http.Response, wantFP string) {
	t.Helper()
	raw, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("SFTP mismatch status = %d %s; want 400", resp.StatusCode, string(raw))
	}
	var body map[string]any
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatalf("decode SFTP mismatch JSON %q: %v", string(raw), err)
	}
	if body["error"] != "host_key_mismatch" {
		t.Fatalf("SFTP mismatch error = %v; want host_key_mismatch (body=%s)", body["error"], string(raw))
	}
	msg, _ := body["message"].(string)
	if !strings.Contains(strings.ToLower(msg), "host key") {
		t.Fatalf("SFTP mismatch message = %q; want non-empty host key mismatch explanation", msg)
	}
	if _, hasLegacyCode := body["code"]; hasLegacyCode {
		t.Fatalf("SFTP mismatch must use standard error/message envelope without legacy code field: %s", string(raw))
	}
	if body["host_key_fingerprint"] != wantFP {
		t.Fatalf("SFTP mismatch host_key_fingerprint = %v; want %q", body["host_key_fingerprint"], wantFP)
	}
	if keyType, _ := body["host_key_type"].(string); keyType == "" {
		t.Fatalf("SFTP mismatch host_key_type is empty: %s", string(raw))
	}
}

type deadlineRecorder struct {
	*httptest.ResponseRecorder
	deadlines []time.Time
}

func (d *deadlineRecorder) SetReadDeadline(t time.Time) error {
	d.deadlines = append(d.deadlines, t)
	return nil
}

func TestBackupRunAndRemoteTestDeadlinesAndStrictJSON(t *testing.T) {
	ts, client, _, targetDir := newBackupTestServer(t)

	// Configure a local target dir so POST /api/backup/run can succeed on an empty body.
	cfgPayload, _ := json.Marshal(map[string]any{
		"target_type": "local",
		"target_dir":  targetDir,
		"keep_count":  3,
	})
	cfgResp := doJSONReq(t, client, http.MethodPut, ts.URL+"/api/backup/config", cfgPayload)
	_ = cfgResp.Body.Close()
	if cfgResp.StatusCode != http.StatusOK {
		t.Fatalf("PUT /api/backup/config = %d; want 200", cfgResp.StatusCode)
	}

	// Empty-body POST /api/backup/run without Content-Type still succeeds.
	emptyReq, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/backup/run", http.NoBody)
	emptyResp, err := client.Do(emptyReq)
	if err != nil {
		t.Fatalf("empty POST /api/backup/run: %v", err)
	}
	emptyBody, _ := io.ReadAll(emptyResp.Body)
	_ = emptyResp.Body.Close()
	if emptyResp.StatusCode != http.StatusOK || !strings.Contains(string(emptyBody), `"ok":true`) {
		t.Fatalf("empty POST /api/backup/run = %d %s; want 200 ok", emptyResp.StatusCode, string(emptyBody))
	}

	// Unknown fields, invalid JSON, and trailing JSON values are rejected on both endpoints.
	for _, tc := range []struct {
		endpoint string
		payload  string
	}{
		{"/api/backup/run", `{"passphrase":"","unknown_field":1}`},
		{"/api/backup/run", `{not json`},
		{"/api/backup/run", `{}{}`},
		{"/api/backup/remote/test", `{"target_type":"webdav","bogus":true}`},
		{"/api/backup/remote/test", `{not json`},
		{"/api/backup/remote/test", `{}{}`},
	} {
		resp := doJSONReq(t, client, http.MethodPost, ts.URL+tc.endpoint, []byte(tc.payload))
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusBadRequest {
			t.Errorf("POST %s body=%s status = %d; want 400", tc.endpoint, tc.payload, resp.StatusCode)
		}
	}

	// Verify both handlers set a bounded read deadline and clear it when reading finishes.
	dataDir := t.TempDir()
	s := &api{cfg: Config{Backup: backup.NewScheduler(dataDir, "1.0.0", nil)}}
	for _, tc := range []struct {
		name string
		fn   http.HandlerFunc
		body string
	}{
		{"backupRun", s.backupRun, `{"passphrase":""}`},
		{"backupRemoteTest", s.backupRemoteTest, `{}`},
	} {
		rec := &deadlineRecorder{ResponseRecorder: httptest.NewRecorder()}
		req := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(tc.body))
		tc.fn(rec, req)
		if len(rec.deadlines) < 2 || rec.deadlines[0].IsZero() || !rec.deadlines[len(rec.deadlines)-1].IsZero() {
			t.Errorf("%s deadlines = %v; want non-zero set followed by zero clear", tc.name, rec.deadlines)
		}
	}
}

func TestBackupConfigPatchRotatesPassphraseWhenClearPassphraseSet(t *testing.T) {
	ts, client, dataDir, targetDir := newBackupTestServer(t)
	store := backup.NewConfigStore(dataDir)
	if err := store.SetPassphrase("initial-passphrase"); err != nil {
		t.Fatalf("seed passphrase: %v", err)
	}

	payload, _ := json.Marshal(map[string]any{
		"target_dir":       targetDir,
		"encrypt_enabled":  true,
		"clear_passphrase": true,
		"passphrase":       "rotated-passphrase",
	})
	resp := doJSONReq(t, client, http.MethodPatch, ts.URL+"/api/backup/config", payload)
	raw, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("PATCH /api/backup/config = %d %s; want 200", resp.StatusCode, string(raw))
	}
	var out backupConfigResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatalf("decode response: %v (%s)", err, string(raw))
	}
	if !out.HasPassphrase {
		t.Fatalf("HasPassphrase = false; want true (body=%s)", string(raw))
	}
	got, err := store.Passphrase()
	if err != nil {
		t.Fatalf("store.Passphrase(): %v", err)
	}
	if got != "rotated-passphrase" {
		t.Fatalf("store.Passphrase() = %q; want %q", got, "rotated-passphrase")
	}
}
