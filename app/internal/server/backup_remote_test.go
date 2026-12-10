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
	bRaw, _ := io.ReadAll(bResp.Body)
	_ = bResp.Body.Close()
	if bResp.StatusCode != http.StatusBadRequest || !strings.Contains(string(bRaw), "host_key_mismatch") {
		t.Fatalf("SFTP mismatch = %d %s; want 400 host_key_mismatch", bResp.StatusCode, string(bRaw))
	}
}
