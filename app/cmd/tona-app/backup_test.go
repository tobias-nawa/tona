// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"bytes"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/server"
)

func TestBackupCLICreateVerifyRestore(t *testing.T) {
	parent := t.TempDir()
	dataDir := filepath.Join(parent, "data")
	outDir := filepath.Join(parent, "backups")
	if err := os.MkdirAll(filepath.Join(dataDir, "notes"), 0o700); err != nil {
		t.Fatalf("mkdir notes: %v", err)
	}
	if err := os.MkdirAll(outDir, 0o700); err != nil {
		t.Fatalf("mkdir out: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dataDir, "notes", "cli.md"), []byte("cli backup content"), 0o600); err != nil {
		t.Fatalf("write note: %v", err)
	}
	passFile := filepath.Join(parent, "pass.txt")
	if err := os.WriteFile(passFile, []byte("cli-passphrase\n"), 0o600); err != nil {
		t.Fatalf("write passfile: %v", err)
	}

	archivePath := filepath.Join(outDir, "manual.tona-backup")
	var buf bytes.Buffer
	if err := runBackupCLI([]string{"create", "--data-dir", dataDir, "--out", archivePath, "--passphrase-file", passFile}, &buf); err != nil {
		t.Fatalf("backup create CLI: %v", err)
	}
	if !strings.Contains(buf.String(), "encrypted") {
		t.Fatalf("expected encrypted output summary, got %q", buf.String())
	}

	buf.Reset()
	if err := runBackupCLI([]string{"verify", archivePath, "--passphrase-file", passFile}, &buf); err != nil {
		t.Fatalf("backup verify CLI: %v", err)
	}
	if !strings.Contains(buf.String(), "verified") {
		t.Fatalf("expected verified output, got %q", buf.String())
	}

	// Mutate workspace and restore via CLI.
	if err := os.WriteFile(filepath.Join(dataDir, "notes", "cli.md"), []byte("mutated"), 0o600); err != nil {
		t.Fatalf("mutate note: %v", err)
	}
	buf.Reset()
	if err := runBackupCLI([]string{"restore", archivePath, "--data-dir", dataDir, "--passphrase-file", passFile}, &buf); err != nil {
		t.Fatalf("backup restore CLI: %v", err)
	}
	if !strings.Contains(buf.String(), "safety copy:") {
		t.Fatalf("expected safety copy in restore output, got %q", buf.String())
	}
	got, err := os.ReadFile(filepath.Join(dataDir, "notes", "cli.md"))
	if err != nil || string(got) != "cli backup content" {
		t.Fatalf("restored file = %q, err=%v", string(got), err)
	}
}

type testAuthTripper struct {
	base    http.RoundTripper
	cookies []*http.Cookie
}

func (a *testAuthTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	clone := req.Clone(req.Context())
	clone.Host = "127.0.0.1:8667"
	clone.Header.Set("Origin", "http://127.0.0.1:8667")
	clone.Header.Set("X-Tona-App", "1")
	for _, c := range a.cookies {
		clone.AddCookie(c)
	}
	return a.base.RoundTrip(clone)
}

func loginTestApp(t *testing.T, ts *httptest.Server, tok string) *http.Client {
	t.Helper()
	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/session", strings.NewReader(`{"token":"`+tok+`"}`))
	req.Host = "127.0.0.1:8667"
	req.Header.Set("Origin", "http://127.0.0.1:8667")
	req.Header.Set("X-Tona-App", "1")
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil || resp.StatusCode != http.StatusNoContent {
		t.Fatalf("login failed: resp=%v err=%v", resp, err)
	}
	cookies := resp.Cookies()
	_ = resp.Body.Close()
	return &http.Client{Transport: &testAuthTripper{base: http.DefaultTransport, cookies: cookies}}
}

func mustHTTPJSON(t *testing.T, client *http.Client, method, url, body string, wantStatus int) string {
	t.Helper()
	var rdr io.Reader
	if body != "" {
		rdr = strings.NewReader(body)
	}
	req, _ := http.NewRequest(method, url, rdr)
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("%s %s: %v", method, url, err)
	}
	raw, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != wantStatus {
		t.Fatalf("%s %s status = %d (want %d): %s", method, url, resp.StatusCode, wantStatus, string(raw))
	}
	return string(raw)
}

func postBackupMultipart(t *testing.T, client *http.Client, url string, archive []byte) *http.Response {
	t.Helper()
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	fw, _ := mw.CreateFormFile("file", "backup.zip")
	_, _ = fw.Write(archive)
	_ = mw.WriteField("confirm", "true")
	_ = mw.Close()
	req, _ := http.NewRequest(http.MethodPost, url, &buf)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("POST %s: %v", url, err)
	}
	return resp
}

func pairTestDevice(t *testing.T, client *http.Client, baseURL, name, platform string) string {
	t.Helper()
	pairRaw := mustHTTPJSON(t, client, http.MethodPost, baseURL+"/api/pair/create", `{}`, http.StatusOK)
	var pairPayload struct {
		URL string `json:"url"`
	}
	if err := json.Unmarshal([]byte(pairRaw), &pairPayload); err != nil {
		t.Fatalf("parse pair response: %v", err)
	}
	pairTok := strings.SplitN(pairPayload.URL, "#token=", 2)[1]
	authBody, _ := json.Marshal(map[string]string{"token": pairTok, "device_name": name, "platform": platform})
	authRaw := mustHTTPJSON(t, client, http.MethodPost, baseURL+"/api/auth", string(authBody), http.StatusOK)
	var out struct {
		DeviceToken string `json:"device_token"`
	}
	if err := json.Unmarshal([]byte(authRaw), &out); err != nil || out.DeviceToken == "" {
		t.Fatalf("parse device auth %q: %v", authRaw, err)
	}
	return out.DeviceToken
}

// TestLiveServerWorkspaceRestore verifies full workspaceRuntime lifecycle (all SQLite WAL DBs including
// devices.db + notes os.Root + background workers) across POST /api/backup/restore so Windows atomic rename
// succeeds and the running server immediately serves restored data.
func TestLiveServerWorkspaceRestore(t *testing.T) {
	parent := t.TempDir()
	dataDir := filepath.Join(parent, "data")
	eng, err := engine.New("http://127.0.0.1:1", "")
	if err != nil {
		t.Fatalf("engine.New: %v", err)
	}
	rt, err := newWorkspaceRuntime(workspaceDeps{
		dataDir: dataDir, eng: eng, schedApprovals: &schedule.Approvals{},
	})
	if err != nil {
		t.Fatalf("newWorkspaceRuntime: %v", err)
	}
	t.Cleanup(rt.close)

	cfg := server.Config{
		Port: "8667", Token: "runtime-restore-tok", Engine: eng,
		ScheduleApprovals: &schedule.Approvals{}, WithClosedStores: rt.withClosedStores,
		Web: os.DirFS(t.TempDir()),
	}
	rt.applyToConfig(&cfg)
	ts := httptest.NewServer(server.New(cfg))
	t.Cleanup(ts.Close)
	client := loginTestApp(t, ts, "runtime-restore-tok")

	// Seed a paired device, note, and SQLite todo; create a backup archive, then mutate.
	preTok := pairTestDevice(t, client, ts.URL, "Pre-restore iPhone", "ios")
	noteRaw := mustHTTPJSON(t, client, http.MethodPost, ts.URL+"/api/notes/pages", `{"name":"work","text":"Before backup"}`, http.StatusCreated)
	var createdNote struct {
		Rev string `json:"rev"`
	}
	if err := json.Unmarshal([]byte(noteRaw), &createdNote); err != nil || createdNote.Rev == "" {
		t.Fatalf("parse created note %q: %v", noteRaw, err)
	}
	mustHTTPJSON(t, client, http.MethodPost, ts.URL+"/api/todos", `{"title":"Keep original task"}`, http.StatusCreated)
	archive := []byte(mustHTTPJSON(t, client, http.MethodPost, ts.URL+"/api/backup/create", `{"mode":"download"}`, http.StatusOK))

	mutPayload, _ := json.Marshal(map[string]string{"path": "work", "rev": createdNote.Rev, "text": "After mutation"})
	mustHTTPJSON(t, client, http.MethodPut, ts.URL+"/api/notes/page", string(mutPayload), http.StatusOK)
	mustHTTPJSON(t, client, http.MethodPost, ts.URL+"/api/todos", `{"title":"Mutated extra task"}`, http.StatusCreated)

	resp := postBackupMultipart(t, client, ts.URL+"/api/backup/restore", archive)
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("live restore status = %d: %s", resp.StatusCode, string(body))
	}

	gotNote := mustHTTPJSON(t, client, http.MethodGet, ts.URL+"/api/notes/page?path=work", "", http.StatusOK)
	if !strings.Contains(gotNote, "Before backup") {
		t.Fatalf("restored note = %s; want Before backup", gotNote)
	}
	gotTodos := mustHTTPJSON(t, client, http.MethodGet, ts.URL+"/api/todos?view=all", "", http.StatusOK)
	if !strings.Contains(gotTodos, "Keep original task") || strings.Contains(gotTodos, "Mutated extra task") {
		t.Fatalf("restored todos = %s; want only Keep original task", gotTodos)
	}
	// Machine-local files (devices.db, backup-passphrase, backup-remote-secrets.json) are excluded from portable
	// archives, yet preserved across a same-machine live restore so paired devices and backup credentials stay intact (#759).
	if got := mustHTTPJSON(t, client, http.MethodGet, ts.URL+"/api/devices", "", http.StatusOK); !strings.Contains(got, "Pre-restore iPhone") {
		t.Fatalf("pre-restore device lost across live restore: %s", got)
	}
	mustHTTPJSON(t, client, http.MethodPost, ts.URL+"/api/auth", `{"token":"`+preTok+`"}`, http.StatusOK)
	pairTestDevice(t, client, ts.URL, "Post-restore Pixel", "android")
	if got := mustHTTPJSON(t, client, http.MethodGet, ts.URL+"/api/devices", "", http.StatusOK); !strings.Contains(got, "Post-restore Pixel") {
		t.Fatalf("post-restore device not persisted on reopened devices.db: %s", got)
	}
}

func TestBackupCLICreatePrintsWarnings(t *testing.T) {
	parent := t.TempDir()
	dataDir := filepath.Join(parent, "data")
	if err := os.MkdirAll(filepath.Join(dataDir, "notes"), 0o700); err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{"ok.md", "CON.md"} {
		if err := os.WriteFile(filepath.Join(dataDir, "notes", n), []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	var buf bytes.Buffer
	if err := runBackupCLI([]string{"create", "--data-dir", dataDir, "--out", filepath.Join(parent, "a.zip")}, &buf); err != nil {
		t.Fatalf("backup create CLI: %v", err)
	}
	if !strings.Contains(buf.String(), "verified") || !strings.Contains(buf.String(), "warning: skipped") {
		t.Fatalf("output = %q; want verified summary and a skipped-file warning", buf.String())
	}
}
