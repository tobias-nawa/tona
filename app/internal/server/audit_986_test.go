// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/backup"
	"golang.org/x/crypto/ssh"
)

type captureHTTPServer struct {
	*httptest.Server
	mu          sync.Mutex
	authHeaders []string
}

func startCaptureHTTPServer(t *testing.T, status int) *captureHTTPServer {
	t.Helper()
	c := &captureHTTPServer{}
	c.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if auth := r.Header.Get("Authorization"); auth != "" {
			c.mu.Lock()
			c.authHeaders = append(c.authHeaders, auth)
			c.mu.Unlock()
		}
		w.WriteHeader(status)
	}))
	t.Cleanup(c.Server.Close)
	return c
}

func (c *captureHTTPServer) capturedAuth() []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]string, len(c.authHeaders))
	copy(out, c.authHeaders)
	return out
}

func seedBackupState(t *testing.T, dataDir string, cfg backup.Config, sec backup.RemoteSecrets) {
	t.Helper()
	store := backup.NewConfigStore(dataDir)
	if err := store.SetPassphrase("archive-enc-passphrase"); err != nil {
		t.Fatalf("seed passphrase: %v", err)
	}
	if err := store.Save(cfg); err != nil {
		t.Fatalf("seed config: %v", err)
	}
	if err := store.SaveSecrets(sec); err != nil {
		t.Fatalf("seed secrets: %v", err)
	}
}

func doBackupReq(t *testing.T, client *http.Client, method, url string, payload map[string]any) (int, string) {
	t.Helper()
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal payload: %v", err)
	}
	resp := doJSONReq(t, client, method, url, raw)
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	return resp.StatusCode, string(body)
}

func assertRemoteMutatorsBadRequest(t *testing.T, client *http.Client, baseURL string, body map[string]any) {
	t.Helper()
	for _, req := range []struct{ method, path string }{
		{http.MethodPost, "/api/backup/remote/test"},
		{http.MethodPut, "/api/backup/config"},
		{http.MethodPatch, "/api/backup/config"},
	} {
		code, raw := doBackupReq(t, client, req.method, baseURL+req.path, body)
		if code != http.StatusBadRequest {
			t.Fatalf("%s %s = %d %s; want 400", req.method, req.path, code, raw)
		}
	}
}

func TestClearSecretsOnDestinationChangeUnit(t *testing.T) {
	fullSecrets := backup.RemoteSecrets{
		WebDAVPassword:    "dav-pw",
		SFTPPassword:      "sftp-pw",
		SFTPPrivateKey:    "sftp-key",
		SFTPKeyPassphrase: "sftp-pass",
		S3SecretKey:       "s3-sec",
	}

	if remoteURLOriginChanged("https://DAV.Example.COM:443/a", "https://dav.example.com/b/c") {
		t.Fatal("same HTTPS origin with default port and path change should not clear")
	}
	if remoteURLOriginChanged("http://dav.example.com:80/a", "http://DAV.EXAMPLE.COM/b") {
		t.Fatal("same HTTP origin with default port should not clear")
	}
	for _, pair := range [][2]string{
		{"https://dav.example.com", "http://dav.example.com"},
		{"https://dav.example.com", "https://dav.example.com:8443"},
		{"https://dav.example.com", "://invalid"},
		{"://bad-a", "://bad-b"},
	} {
		if !remoteURLOriginChanged(pair[0], pair[1]) {
			t.Fatalf("remoteURLOriginChanged(%q, %q) = false; want true", pair[0], pair[1])
		}
	}
	if remoteURLOriginChanged("://bad-a", "://bad-a") {
		t.Fatal("identical unparseable URL should not clear")
	}

	prev := backup.Config{
		SFTP:   backup.SFTPConfig{Host: "sftp.example.com", Port: 0},
		WebDAV: backup.WebDAVConfig{URL: "https://dav.example.com/root", AuthMode: "", AllowInsecureHTTP: true},
	}
	next := backup.Config{
		SFTP:   backup.SFTPConfig{Host: "SFTP.EXAMPLE.COM", Port: 22, RemotePath: "/b", HostKeyFingerprint: "SHA256:pin"},
		WebDAV: backup.WebDAVConfig{URL: "https://dav.example.com/sub", AuthMode: "basic", AllowInsecureHTTP: false},
	}
	sec := fullSecrets
	clearSecretsOnDestinationChange(prev, next, &sec)
	if sec != fullSecrets {
		t.Fatalf("expected all secrets preserved for equivalent normalized origins, got %+v", sec)
	}

	// Clearing a previously non-empty SFTP fingerprint must clear all three SFTP secrets.
	secClearFP := fullSecrets
	clearSecretsOnDestinationChange(
		backup.Config{SFTP: backup.SFTPConfig{Host: "sftp.example.com", Port: 22, HostKeyFingerprint: "SHA256:pin"}},
		backup.Config{SFTP: backup.SFTPConfig{Host: "sftp.example.com", Port: 22, HostKeyFingerprint: ""}},
		&secClearFP,
	)
	if secClearFP.SFTPPassword != "" || secClearFP.SFTPPrivateKey != "" || secClearFP.SFTPKeyPassphrase != "" {
		t.Fatalf("clearing pinned SFTP fingerprint must clear all SFTP secrets, got %+v", secClearFP)
	}
}

func TestAudit986WebDAVSecretClearedOnDestinationChange(t *testing.T) {
	ts, client, dataDir, _ := newBackupTestServer(t)
	goodDAV := startAPIFakeWebDAV(t, "alice", "stored-dav-secret")
	attacker := startCaptureHTTPServer(t, http.StatusMultiStatus)
	httpsSameHost := strings.Replace(attacker.URL, "http://", "https://", 1)

	cases := []struct {
		name  string
		prev  backup.WebDAVConfig
		patch map[string]any
	}{
		{
			name: "host change",
			prev: backup.WebDAVConfig{URL: goodDAV.URL + "/dav", Username: "alice", AuthMode: "basic", AllowInsecureHTTP: true},
			patch: map[string]any{
				"url":      strings.Replace(goodDAV.URL, "127.0.0.1", "localhost", 1) + "/dav",
				"username": "alice", "auth_mode": "basic", "allow_insecure_http": true,
			},
		},
		{
			name:  "port change to attacker",
			prev:  backup.WebDAVConfig{URL: goodDAV.URL + "/dav", Username: "alice", AuthMode: "basic", AllowInsecureHTTP: true},
			patch: map[string]any{"url": attacker.URL + "/dav", "username": "alice", "auth_mode": "basic", "allow_insecure_http": true},
		},
		{
			name:  "scheme downgrade",
			prev:  backup.WebDAVConfig{URL: httpsSameHost + "/dav", Username: "alice", AuthMode: "basic", AllowInsecureHTTP: true},
			patch: map[string]any{"url": attacker.URL + "/dav", "username": "alice", "auth_mode": "basic", "allow_insecure_http": true},
		},
		{
			name:  "allow_insecure_http flip",
			prev:  backup.WebDAVConfig{URL: httpsSameHost + "/dav", Username: "alice", AuthMode: "basic", AllowInsecureHTTP: false},
			patch: map[string]any{"url": httpsSameHost + "/dav", "username": "alice", "auth_mode": "basic", "allow_insecure_http": true},
		},
		{
			name:  "auth_mode change",
			prev:  backup.WebDAVConfig{URL: attacker.URL + "/dav", Username: "alice", AuthMode: "basic", AllowInsecureHTTP: true},
			patch: map[string]any{"url": attacker.URL + "/dav", "username": "alice", "auth_mode": "bearer", "allow_insecure_http": true},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			seedBackupState(t, dataDir, backup.Config{
				Version: backup.ConfigVersion, TargetType: backup.TargetWebDAV, EncryptEnabled: true, KeepCount: 7, WebDAV: tc.prev,
			}, backup.RemoteSecrets{WebDAVPassword: "stored-dav-secret"})
			assertRemoteMutatorsBadRequest(t, client, ts.URL, map[string]any{"target_type": "webdav", "webdav": tc.patch})
		})
	}
	if leaked := attacker.capturedAuth(); len(leaked) != 0 {
		t.Fatalf("attacker server captured Authorization headers: %v", leaked)
	}
}

func TestAudit986WebDAVPreserveRotateAndCrossTargetClear(t *testing.T) {
	ts, client, dataDir, targetDir := newBackupTestServer(t)
	goodDAV := startAPIFakeWebDAV(t, "alice", "stored-dav-secret")
	attacker := startCaptureHTTPServer(t, http.StatusMultiStatus)

	seedBackupState(t, dataDir, backup.Config{
		Version: backup.ConfigVersion, TargetType: backup.TargetWebDAV, EncryptEnabled: true, KeepCount: 7,
		WebDAV: backup.WebDAVConfig{URL: goodDAV.URL + "/old", Prefix: "a", Username: "alice", AuthMode: "basic", AllowInsecureHTTP: true},
	}, backup.RemoteSecrets{WebDAVPassword: "stored-dav-secret"})

	// Same-host path and prefix edits preserve the stored secret on both test and config update.
	sameHost := map[string]any{
		"target_type": "webdav", "keep_count": 5, "schedule": "daily", "hour": 4,
		"webdav": map[string]any{"url": goodDAV.URL + "/new", "prefix": "b", "username": "alice", "allow_insecure_http": true},
	}
	if code, raw := doBackupReq(t, client, http.MethodPost, ts.URL+"/api/backup/remote/test", sameHost); code != http.StatusOK {
		t.Fatalf("same-host WebDAV test = %d %s; want 200", code, raw)
	}
	if code, raw := doBackupReq(t, client, http.MethodPatch, ts.URL+"/api/backup/config", sameHost); code != http.StatusOK {
		t.Fatalf("same-host WebDAV PATCH = %d %s; want 200", code, raw)
	}

	// Changing host with an explicit new password works and sends only the new password.
	newSecret := map[string]any{
		"target_type":     "webdav",
		"webdav":          map[string]any{"url": attacker.URL + "/dav", "username": "alice", "allow_insecure_http": true},
		"webdav_password": "fresh-password",
	}
	if code, raw := doBackupReq(t, client, http.MethodPost, ts.URL+"/api/backup/remote/test", newSecret); code != http.StatusOK {
		t.Fatalf("new-host WebDAV test with new password = %d %s; want 200", code, raw)
	}
	wantAuth := "Basic " + base64.StdEncoding.EncodeToString([]byte("alice:fresh-password"))
	if got := attacker.capturedAuth(); len(got) != 1 || got[0] != wantAuth {
		t.Fatalf("captured auth = %v; want [%q]", got, wantAuth)
	}

	// Switching to local while editing webdav.url still clears the persisted WebDAV secret on disk.
	twoStep := map[string]any{
		"target_type": "local", "target_dir": targetDir,
		"webdav": map[string]any{"url": attacker.URL + "/dav", "username": "alice", "allow_insecure_http": true},
	}
	if code, raw := doBackupReq(t, client, http.MethodPatch, ts.URL+"/api/backup/config", twoStep); code != http.StatusOK {
		t.Fatalf("two-step local PATCH = %d %s; want 200", code, raw)
	}
	if sec, err := backup.NewConfigStore(dataDir).LoadSecrets(); err != nil || sec.WebDAVPassword != "" {
		t.Fatalf("expected persisted WebDAV secret cleared, got %+v err=%v", sec, err)
	}
}

func startCaptureSSHServer(t *testing.T) (string, int, string, func() int) {
	t.Helper()
	_, hostPriv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	signer, err := ssh.NewSignerFromKey(hostPriv)
	if err != nil {
		t.Fatal(err)
	}
	fp := ssh.FingerprintSHA256(signer.PublicKey())

	var mu sync.Mutex
	authAttempts := 0
	recordAuth := func() (*ssh.Permissions, error) {
		mu.Lock()
		authAttempts++
		mu.Unlock()
		return nil, io.EOF
	}
	srvCfg := &ssh.ServerConfig{
		PasswordCallback:  func(_ ssh.ConnMetadata, _ []byte) (*ssh.Permissions, error) { return recordAuth() },
		PublicKeyCallback: func(_ ssh.ConnMetadata, _ ssh.PublicKey) (*ssh.Permissions, error) { return recordAuth() },
	}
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
	return host, port, fp, func() int {
		mu.Lock()
		defer mu.Unlock()
		return authAttempts
	}
}

func TestAudit986SFTPSecretClearedOnDestinationChange(t *testing.T) {
	ts, client, dataDir, targetDir := newBackupTestServer(t)
	host, port, fp, attempts := startCaptureSSHServer(t)
	otherFP := "SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"

	clearCases := []struct {
		name  string
		prev  backup.SFTPConfig
		patch map[string]any
	}{
		{
			name:  "host change",
			prev:  backup.SFTPConfig{Host: "backup.internal", Port: port, Username: "alice", AuthMode: "password", HostKeyFingerprint: fp},
			patch: map[string]any{"host": host, "port": port, "username": "alice", "auth_mode": "password", "host_key_fingerprint": fp},
		},
		{
			name:  "effective port change",
			prev:  backup.SFTPConfig{Host: host, Port: 22, Username: "alice", AuthMode: "password", HostKeyFingerprint: fp},
			patch: map[string]any{"host": host, "port": port, "username": "alice", "auth_mode": "password", "host_key_fingerprint": fp},
		},
		{
			name:  "non-empty fingerprint change",
			prev:  backup.SFTPConfig{Host: host, Port: port, Username: "alice", AuthMode: "password", HostKeyFingerprint: otherFP},
			patch: map[string]any{"host": host, "port": port, "username": "alice", "auth_mode": "password", "host_key_fingerprint": fp},
		},
	}

	for _, tc := range clearCases {
		t.Run(tc.name, func(t *testing.T) {
			seedBackupState(t, dataDir, backup.Config{
				Version: backup.ConfigVersion, TargetType: backup.TargetSFTP, EncryptEnabled: true, KeepCount: 7, SFTP: tc.prev,
			}, backup.RemoteSecrets{
				SFTPPassword: "stored-sftp-pw", SFTPPrivateKey: "stored-sftp-key", SFTPKeyPassphrase: "stored-sftp-pass",
			})
			assertRemoteMutatorsBadRequest(t, client, ts.URL, map[string]any{"target_type": "sftp", "sftp": tc.patch})

			clearLocal := map[string]any{"target_type": "local", "target_dir": targetDir, "sftp": tc.patch}
			if code, raw := doBackupReq(t, client, http.MethodPatch, ts.URL+"/api/backup/config", clearLocal); code != http.StatusOK {
				t.Fatalf("local PATCH = %d %s; want 200", code, raw)
			}
			sec, err := backup.NewConfigStore(dataDir).LoadSecrets()
			if err != nil || sec.SFTPPassword != "" || sec.SFTPPrivateKey != "" || sec.SFTPKeyPassphrase != "" {
				t.Fatalf("expected all SFTP secrets cleared, got %+v err=%v", sec, err)
			}
		})
	}
	if attempts() != 0 {
		t.Fatalf("attacker SSH server received %d auth attempts; want 0", attempts())
	}
}

func TestAudit986SFTPPreserveAndRotate(t *testing.T) {
	ts, client, dataDir, _ := newBackupTestServer(t)
	fp := "SHA256:BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB"
	otherFP := "SHA256:CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC"

	seedBackupState(t, dataDir, backup.Config{
		Version: backup.ConfigVersion, TargetType: backup.TargetSFTP, EncryptEnabled: true, KeepCount: 7,
		SFTP: backup.SFTPConfig{Host: "sftp.example.com", Port: 0, Username: "alice", AuthMode: "password"},
	}, backup.RemoteSecrets{
		SFTPPassword: "stored-sftp-pw", SFTPPrivateKey: "stored-sftp-key", SFTPKeyPassphrase: "stored-sftp-pass",
	})

	// Non-identity edits (0->22 port, remote_path, and empty->non-empty TOFU pin) preserve all 3 secrets.
	preserveBody := map[string]any{
		"target_type": "sftp",
		"sftp": map[string]any{
			"host": "SFTP.EXAMPLE.COM", "port": 22, "username": "alice", "auth_mode": "password",
			"remote_path": "/backups/v2", "host_key_fingerprint": fp,
		},
	}
	if code, raw := doBackupReq(t, client, http.MethodPatch, ts.URL+"/api/backup/config", preserveBody); code != http.StatusOK {
		t.Fatalf("SFTP preserve PATCH = %d %s; want 200", code, raw)
	}
	sec, err := backup.NewConfigStore(dataDir).LoadSecrets()
	if err != nil || sec.SFTPPassword != "stored-sftp-pw" || sec.SFTPPrivateKey != "stored-sftp-key" || sec.SFTPKeyPassphrase != "stored-sftp-pass" {
		t.Fatalf("expected all SFTP secrets preserved, got %+v err=%v", sec, err)
	}

	// Changing host/port with a new password applies the new password and clears old key/passphrase.
	rotateBody := map[string]any{
		"target_type":   "sftp",
		"sftp":          map[string]any{"host": "new-sftp.example.com", "port": 2222, "username": "alice", "auth_mode": "password", "host_key_fingerprint": otherFP},
		"sftp_password": "new-sftp-password",
	}
	if code, raw := doBackupReq(t, client, http.MethodPut, ts.URL+"/api/backup/config", rotateBody); code != http.StatusOK {
		t.Fatalf("SFTP rotate PUT = %d %s; want 200", code, raw)
	}
	sec, err = backup.NewConfigStore(dataDir).LoadSecrets()
	if err != nil || sec.SFTPPassword != "new-sftp-password" || sec.SFTPPrivateKey != "" || sec.SFTPKeyPassphrase != "" {
		t.Fatalf("unexpected rotated SFTP secrets: %+v err=%v", sec, err)
	}
}

func TestAudit986S3SecretClearedOnDestinationChange(t *testing.T) {
	ts, client, dataDir, _ := newBackupTestServer(t)
	goodS3 := startCaptureHTTPServer(t, http.StatusOK)
	attackerS3 := startCaptureHTTPServer(t, http.StatusOK)
	httpsAttacker := strings.Replace(attackerS3.URL, "http://", "https://", 1)

	clearCases := []struct {
		name  string
		prev  backup.S3Config
		patch map[string]any
	}{
		{
			name: "endpoint host change",
			prev: backup.S3Config{Endpoint: goodS3.URL, Bucket: "bkt", AccessKey: "AKIA1", AllowInsecureHTTP: true},
			patch: map[string]any{
				"endpoint": strings.Replace(goodS3.URL, "127.0.0.1", "localhost", 1),
				"bucket":   "bkt", "access_key": "AKIA1", "allow_insecure_http": true,
			},
		},
		{
			name:  "endpoint port change",
			prev:  backup.S3Config{Endpoint: goodS3.URL, Bucket: "bkt", AccessKey: "AKIA1", AllowInsecureHTTP: true},
			patch: map[string]any{"endpoint": attackerS3.URL, "bucket": "bkt", "access_key": "AKIA1", "allow_insecure_http": true},
		},
		{
			name:  "endpoint scheme downgrade",
			prev:  backup.S3Config{Endpoint: httpsAttacker, Bucket: "bkt", AccessKey: "AKIA1", AllowInsecureHTTP: true},
			patch: map[string]any{"endpoint": attackerS3.URL, "bucket": "bkt", "access_key": "AKIA1", "allow_insecure_http": true},
		},
		{
			name:  "access_key change",
			prev:  backup.S3Config{Endpoint: attackerS3.URL, Bucket: "bkt", AccessKey: "AKIA1", AllowInsecureHTTP: true},
			patch: map[string]any{"endpoint": attackerS3.URL, "bucket": "bkt", "access_key": "AKIA2", "allow_insecure_http": true},
		},
		{
			name:  "allow_insecure_http flip",
			prev:  backup.S3Config{Endpoint: httpsAttacker, Bucket: "bkt", AccessKey: "AKIA1", AllowInsecureHTTP: false},
			patch: map[string]any{"endpoint": httpsAttacker, "bucket": "bkt", "access_key": "AKIA1", "allow_insecure_http": true},
		},
	}

	for _, tc := range clearCases {
		t.Run(tc.name, func(t *testing.T) {
			seedBackupState(t, dataDir, backup.Config{
				Version: backup.ConfigVersion, TargetType: backup.TargetS3, EncryptEnabled: true, KeepCount: 7, S3: tc.prev,
			}, backup.RemoteSecrets{S3SecretKey: "stored-s3-secret"})
			assertRemoteMutatorsBadRequest(t, client, ts.URL, map[string]any{"target_type": "s3", "s3": tc.patch})
		})
	}
	if leaked := attackerS3.capturedAuth(); len(leaked) != 0 {
		t.Fatalf("attacker S3 server captured Authorization headers: %v", leaked)
	}
}

func TestAudit986S3PreserveAndRotate(t *testing.T) {
	ts, client, dataDir, _ := newBackupTestServer(t)
	goodS3 := startCaptureHTTPServer(t, http.StatusOK)
	otherS3 := startCaptureHTTPServer(t, http.StatusOK)

	seedBackupState(t, dataDir, backup.Config{
		Version: backup.ConfigVersion, TargetType: backup.TargetS3, EncryptEnabled: true, KeepCount: 7,
		S3: backup.S3Config{Endpoint: goodS3.URL, Bucket: "bkt-a", Region: "us-east-1", Prefix: "p1", AccessKey: "AKIA1", AllowInsecureHTTP: true},
	}, backup.RemoteSecrets{S3SecretKey: "stored-s3-secret"})

	// Same-endpoint bucket, region, and prefix edits preserve S3SecretKey on both test and config update.
	preserve := map[string]any{
		"target_type": "s3",
		"s3": map[string]any{
			"endpoint": goodS3.URL, "bucket": "bkt-b", "region": "eu-central-1", "prefix": "p2",
			"access_key": "AKIA1", "allow_insecure_http": true,
		},
	}
	if code, raw := doBackupReq(t, client, http.MethodPost, ts.URL+"/api/backup/remote/test", preserve); code != http.StatusOK {
		t.Fatalf("same-endpoint S3 test = %d %s; want 200", code, raw)
	}
	if code, raw := doBackupReq(t, client, http.MethodPatch, ts.URL+"/api/backup/config", preserve); code != http.StatusOK {
		t.Fatalf("same-endpoint S3 PATCH = %d %s; want 200", code, raw)
	}
	if sec, err := backup.NewConfigStore(dataDir).LoadSecrets(); err != nil || sec.S3SecretKey != "stored-s3-secret" {
		t.Fatalf("expected S3SecretKey preserved, got %+v err=%v", sec, err)
	}

	// New s3_secret_key alongside a changed endpoint succeeds and persists the new secret.
	rotate := map[string]any{
		"target_type":   "s3",
		"s3":            map[string]any{"endpoint": otherS3.URL, "bucket": "bkt-c", "access_key": "AKIA9", "allow_insecure_http": true},
		"s3_secret_key": "fresh-s3-secret",
	}
	if code, raw := doBackupReq(t, client, http.MethodPut, ts.URL+"/api/backup/config", rotate); code != http.StatusOK {
		t.Fatalf("S3 rotate PUT = %d %s; want 200", code, raw)
	}
	if sec, err := backup.NewConfigStore(dataDir).LoadSecrets(); err != nil || sec.S3SecretKey != "fresh-s3-secret" {
		t.Fatalf("expected rotated S3SecretKey, got %+v err=%v", sec, err)
	}
}
