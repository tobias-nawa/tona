// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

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
	"sync"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/backup"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

func newBackupTestServer(t *testing.T) (*httptest.Server, *http.Client, string, string) {
	t.Helper()
	dataDir := t.TempDir()
	targetDir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dataDir, "notes"), 0o700); err != nil {
		t.Fatalf("mkdir notes: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dataDir, "notes", "hello.md"), []byte("# Hello\nBackup API test.\n"), 0o600); err != nil {
		t.Fatalf("write note: %v", err)
	}
	sched := backup.NewScheduler(dataDir, "1.0.0", nil)
	h := New(Config{
		Port:    "8667",
		Token:   "test-backup-token",
		Backup:  sched,
		Version: "1.0.0",
		Web:     os.DirFS(t.TempDir()),
	})
	ts := httptest.NewServer(h)
	t.Cleanup(ts.Close)
	client := signedInClient(t, ts, "test-backup-token")
	return ts, client, dataDir, targetDir
}

func signedInClient(t *testing.T, ts *httptest.Server, token string) *http.Client {
	t.Helper()
	origin := "http://127.0.0.1:8667"
	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/session", strings.NewReader(`{"token":"`+token+`"}`))
	req.Host = "127.0.0.1:8667"
	req.Header.Set("Origin", origin)
	req.Header.Set("X-Tona-App", "1")
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil || resp.StatusCode != http.StatusNoContent {
		t.Fatalf("login failed: resp=%v err=%v", resp, err)
	}
	defer resp.Body.Close()
	cookies := resp.Cookies()
	return &http.Client{
		Transport: &authTripper{base: http.DefaultTransport, host: "127.0.0.1:8667", origin: origin, cookies: cookies},
	}
}

type authTripper struct {
	base    http.RoundTripper
	host    string
	origin  string
	cookies []*http.Cookie
}

func (a *authTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	clone := req.Clone(req.Context())
	clone.Host = a.host
	clone.Header.Set("Origin", a.origin)
	clone.Header.Set("X-Tona-App", "1")
	for _, c := range a.cookies {
		clone.AddCookie(c)
	}
	return a.base.RoundTrip(clone)
}

func TestBackupAPIAuthRequired(t *testing.T) {
	ts, _, _, _ := newBackupTestServer(t)
	for _, tc := range []struct {
		method string
		path   string
	}{
		{http.MethodGet, "/api/backup/config"},
		{http.MethodPatch, "/api/backup/config"},
		{http.MethodPost, "/api/backup/create"},
		{http.MethodPost, "/api/backup/verify"},
		{http.MethodPost, "/api/backup/restore"},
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

func TestBackupAPIConfigNeverReturnsPassphraseAndBlocksRecursiveTarget(t *testing.T) {
	ts, client, dataDir, targetDir := newBackupTestServer(t)

	// Reject nested target_dir inside dataDir.
	badPayload, _ := json.Marshal(map[string]any{
		"enabled":    true,
		"schedule":   "daily",
		"target_dir": filepath.Join(dataDir, "nested-backups"),
		"keep_count": 7,
	})
	resp := doJSONReq(t, client, http.MethodPatch, ts.URL+"/api/backup/config", badPayload)
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("recursive target status = %d; want 400", resp.StatusCode)
	}
	_ = resp.Body.Close()

	// Valid config with encryption passphrase.
	secret := "super-secret-passphrase-999"
	goodPayload, _ := json.Marshal(map[string]any{
		"enabled":         true,
		"schedule":        "daily",
		"hour":            4,
		"target_dir":      targetDir,
		"keep_count":      5,
		"encrypt_enabled": true,
		"passphrase":      secret,
	})
	resp = doJSONReq(t, client, http.MethodPatch, ts.URL+"/api/backup/config", goodPayload)
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("PATCH config status = %d: %s", resp.StatusCode, string(body))
	}
	_ = resp.Body.Close()

	// GET config must NEVER include the passphrase.
	getResp, err := client.Get(ts.URL + "/api/backup/config")
	if err != nil {
		t.Fatalf("GET config: %v", err)
	}
	raw, _ := io.ReadAll(getResp.Body)
	_ = getResp.Body.Close()
	if strings.Contains(string(raw), secret) {
		t.Fatalf("GET /api/backup/config leaked passphrase: %s", string(raw))
	}
	var parsed map[string]any
	if err := json.Unmarshal(raw, &parsed); err != nil {
		t.Fatalf("parse GET config: %v", err)
	}
	if parsed["has_passphrase"] != true {
		t.Fatalf("has_passphrase = %v; want true", parsed["has_passphrase"])
	}
}

func TestBackupAPIDownloadAndMultipartVerify(t *testing.T) {
	ts, client, _, _ := newBackupTestServer(t)

	dlPass := "download-pass-123"
	dlBody, _ := json.Marshal(map[string]any{"mode": "download", "passphrase": dlPass})
	dlResp := doJSONReq(t, client, http.MethodPost, ts.URL+"/api/backup/create", dlBody)
	if dlResp.StatusCode != http.StatusOK {
		t.Fatalf("download create status = %d", dlResp.StatusCode)
	}
	archiveBytes, _ := io.ReadAll(dlResp.Body)
	_ = dlResp.Body.Close()
	if !backup.IsEncryptedBytes(archiveBytes) {
		t.Fatalf("downloaded backup missing TONABKP1 header")
	}

	badVer := postMultipart(t, client, ts.URL+"/api/backup/verify", archiveBytes, "wrong", "")
	_ = badVer.Body.Close()
	if badVer.StatusCode != http.StatusBadRequest {
		t.Fatalf("verify wrong pass status = %d; want 400", badVer.StatusCode)
	}

	okVer := postMultipart(t, client, ts.URL+"/api/backup/verify", archiveBytes, dlPass, "")
	if okVer.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(okVer.Body)
		t.Fatalf("verify ok status = %d: %s", okVer.StatusCode, string(b))
	}
	var verRes backup.VerifyResult
	_ = json.NewDecoder(okVer.Body).Decode(&verRes)
	_ = okVer.Body.Close()
	if !verRes.Valid || !verRes.Encrypted || !verRes.DBChecksOK || verRes.FileCount < 1 {
		t.Fatalf("unexpected verify response: %+v", verRes)
	}
}

func TestBackupAPIFolderCreateAndRestore(t *testing.T) {
	ts, client, dataDir, targetDir := newBackupTestServer(t)

	cfgBody, _ := json.Marshal(map[string]any{
		"enabled":    true,
		"schedule":   "weekly",
		"target_dir": targetDir,
		"keep_count": 3,
	})
	rCfg := doJSONReq(t, client, http.MethodPatch, ts.URL+"/api/backup/config", cfgBody)
	_ = rCfg.Body.Close()
	if rCfg.StatusCode != http.StatusOK {
		t.Fatalf("save folder cfg status = %d", rCfg.StatusCode)
	}

	rFold := doJSONReq(t, client, http.MethodPost, ts.URL+"/api/backup/create", []byte(`{"mode":"folder"}`))
	if rFold.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(rFold.Body)
		t.Fatalf("folder create status = %d: %s", rFold.StatusCode, string(b))
	}
	var foldRes struct {
		OK       bool   `json:"ok"`
		Filename string `json:"filename"`
	}
	_ = json.NewDecoder(rFold.Body).Decode(&foldRes)
	_ = rFold.Body.Close()
	if !foldRes.OK || !backup.ArchiveNamePattern.MatchString(foldRes.Filename) {
		t.Fatalf("unexpected folder backup response: %+v", foldRes)
	}

	trav := doJSONReq(t, client, http.MethodPost, ts.URL+"/api/backup/verify", []byte(`{"filename":"../evil.zip"}`))
	_ = trav.Body.Close()
	if trav.StatusCode != http.StatusBadRequest {
		t.Fatalf("traversal verify status = %d; want 400", trav.StatusCode)
	}

	noConfirm := doJSONReq(t, client, http.MethodPost, ts.URL+"/api/backup/restore", []byte(`{"filename":"`+foldRes.Filename+`"}`))
	_ = noConfirm.Body.Close()
	if noConfirm.StatusCode != http.StatusBadRequest {
		t.Fatalf("restore without confirm status = %d; want 400", noConfirm.StatusCode)
	}

	_ = os.WriteFile(filepath.Join(dataDir, "notes", "hello.md"), []byte("changed after backup"), 0o600)
	restBody, _ := json.Marshal(map[string]any{"filename": foldRes.Filename, "confirm": true})
	rRest := doJSONReq(t, client, http.MethodPost, ts.URL+"/api/backup/restore", restBody)
	if rRest.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(rRest.Body)
		t.Fatalf("restore status = %d: %s", rRest.StatusCode, string(b))
	}
	var restRes struct {
		OK                 bool   `json:"ok"`
		SafetyBackup       string `json:"safety_backup"`
		RestartRecommended bool   `json:"restart_recommended"`
	}
	_ = json.NewDecoder(rRest.Body).Decode(&restRes)
	_ = rRest.Body.Close()
	if !restRes.OK || !restRes.RestartRecommended || restRes.SafetyBackup == "" {
		t.Fatalf("unexpected restore response: %+v", restRes)
	}
	got, _ := os.ReadFile(filepath.Join(dataDir, "notes", "hello.md"))
	if string(got) != "# Hello\nBackup API test.\n" {
		t.Fatalf("restored note = %q", string(got))
	}
}

func doJSONReq(t *testing.T, client *http.Client, method, url string, body []byte) *http.Response {
	t.Helper()
	req, err := http.NewRequest(method, url, bytes.NewReader(body))
	if err != nil {
		t.Fatalf("new req: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("%s %s: %v", method, url, err)
	}
	return resp
}

func postMultipart(t *testing.T, client *http.Client, url string, fileBytes []byte, pass, confirm string) *http.Response {
	t.Helper()
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	fw, _ := mw.CreateFormFile("file", "archive.tona-backup")
	_, _ = fw.Write(fileBytes)
	if pass != "" {
		_ = mw.WriteField("passphrase", pass)
	}
	if confirm != "" {
		_ = mw.WriteField("confirm", confirm)
	}
	_ = mw.Close()
	req, _ := http.NewRequest(http.MethodPost, url, &buf)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("multipart POST %s: %v", url, err)
	}
	return resp
}

type liveBackupHarness struct {
	dataDir string
	mu      sync.Mutex
	pages   *notes.Store
	todos   *todos.Store
	closed  int
	opened  int
}

func (h *liveBackupHarness) openStores() (*notes.Store, *todos.Store, error) {
	p, err := notes.Open(filepath.Join(h.dataDir, "notes"))
	if err != nil {
		return nil, nil, err
	}
	td, err := todos.Open(filepath.Join(h.dataDir, "todos.db"))
	if err != nil {
		_ = p.Close()
		return nil, nil, err
	}
	td.SetSources(p, nil)
	return p, td, nil
}

func (h *liveBackupHarness) closeCurrent() {
	if h.todos != nil {
		_ = h.todos.Close()
		h.todos = nil
	}
	if h.pages != nil {
		_ = h.pages.Close()
		h.pages = nil
	}
}

func (h *liveBackupHarness) withClosedStores(fn func() (func() error, error)) (func(*Config), error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.closeCurrent()
	h.closed++
	rollback, fnErr := fn()
	p, td, openErr := h.openStores()
	if openErr != nil {
		if fnErr == nil && rollback != nil {
			_ = rollback()
			if rp, rtd, rErr := h.openStores(); rErr == nil {
				h.pages = rp
				h.todos = rtd
				h.opened++
				return func(cfg *Config) {
					cfg.Notes = rp
					cfg.Todos = rtd
				}, openErr
			}
		}
		return nil, openErr
	}
	h.pages = p
	h.todos = td
	h.opened++
	return func(cfg *Config) {
		cfg.Notes = p
		cfg.Todos = td
	}, fnErr
}

func assertLiveNoteAndTodo(t *testing.T, client *http.Client, baseURL, wantNote, wantTodo string) {
	t.Helper()
	nResp, err := client.Get(baseURL + "/api/notes/page?path=hello")
	if err != nil {
		t.Fatalf("GET note: %v", err)
	}
	nBody, _ := io.ReadAll(nResp.Body)
	_ = nResp.Body.Close()
	if nResp.StatusCode != http.StatusOK || !strings.Contains(string(nBody), wantNote) {
		t.Fatalf("GET note = %d %s; want %q", nResp.StatusCode, string(nBody), wantNote)
	}
	tResp, err := client.Get(baseURL + "/api/todos?view=all")
	if err != nil {
		t.Fatalf("GET todos: %v", err)
	}
	tBody, _ := io.ReadAll(tResp.Body)
	_ = tResp.Body.Close()
	if tResp.StatusCode != http.StatusOK || !strings.Contains(string(tBody), wantTodo) {
		t.Fatalf("GET todos = %d %s; want %q", tResp.StatusCode, string(tBody), wantTodo)
	}
}

func seedAndDownloadLiveBackup(t *testing.T, client *http.Client, baseURL string) ([]byte, string) {
	t.Helper()
	rNote := doJSONReq(t, client, http.MethodPost, baseURL+"/api/notes/pages", []byte(`{"name":"hello","text":"Original live note"}`))
	var createdNote struct {
		Rev string `json:"rev"`
	}
	_ = json.NewDecoder(rNote.Body).Decode(&createdNote)
	_ = rNote.Body.Close()
	if rNote.StatusCode != http.StatusCreated || createdNote.Rev == "" {
		t.Fatalf("create note status = %d rev=%q", rNote.StatusCode, createdNote.Rev)
	}
	rTodo := doJSONReq(t, client, http.MethodPost, baseURL+"/api/todos", []byte(`{"title":"Original live todo"}`))
	_ = rTodo.Body.Close()
	if rTodo.StatusCode != http.StatusCreated {
		t.Fatalf("create todo status = %d", rTodo.StatusCode)
	}
	dlResp := doJSONReq(t, client, http.MethodPost, baseURL+"/api/backup/create", []byte(`{"mode":"download"}`))
	archiveBytes, _ := io.ReadAll(dlResp.Body)
	_ = dlResp.Body.Close()
	if dlResp.StatusCode != http.StatusOK {
		t.Fatalf("download backup status = %d", dlResp.StatusCode)
	}
	return archiveBytes, createdNote.Rev
}

func TestBackupAPILiveRestoreWithClosedStores(t *testing.T) {
	parent := t.TempDir()
	h := &liveBackupHarness{dataDir: filepath.Join(parent, "data")}
	p, td, err := h.openStores()
	if err != nil {
		t.Fatalf("open initial stores: %v", err)
	}
	h.pages, h.todos = p, td
	t.Cleanup(func() {
		h.mu.Lock()
		h.closeCurrent()
		h.mu.Unlock()
	})
	ts := httptest.NewServer(New(Config{
		Port: "8667", Token: "live-tok", Notes: p, Todos: td,
		Backup: backup.NewScheduler(h.dataDir, "1.0.0", nil), WithClosedStores: h.withClosedStores,
		Web: os.DirFS(t.TempDir()),
	}))
	t.Cleanup(ts.Close)
	client := signedInClient(t, ts, "live-tok")

	archiveBytes, rev := seedAndDownloadLiveBackup(t, client, ts.URL)
	mutNotePayload, _ := json.Marshal(map[string]string{"path": "hello", "rev": rev, "text": "Mutated note after backup"})
	rMutNote := doJSONReq(t, client, http.MethodPut, ts.URL+"/api/notes/page", mutNotePayload)
	_ = rMutNote.Body.Close()
	if rMutNote.StatusCode != http.StatusOK {
		t.Fatalf("mutate note status = %d", rMutNote.StatusCode)
	}
	rMutTodo := doJSONReq(t, client, http.MethodPost, ts.URL+"/api/todos", []byte(`{"title":"Extra todo after backup"}`))
	_ = rMutTodo.Body.Close()
	assertLiveNoteAndTodo(t, client, ts.URL, "Mutated note after backup", "Extra todo after backup")

	// Fire concurrent reads while restoring to verify RWMutex serialization under -race.
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp, err := client.Get(ts.URL + "/api/todos")
			if err == nil {
				_, _ = io.Copy(io.Discard, resp.Body)
				_ = resp.Body.Close()
			}
		}()
	}
	restResp := postMultipart(t, client, ts.URL+"/api/backup/restore", archiveBytes, "", "true")
	restBody, _ := io.ReadAll(restResp.Body)
	_ = restResp.Body.Close()
	wg.Wait()
	if restResp.StatusCode != http.StatusOK {
		t.Fatalf("live restore status = %d: %s", restResp.StatusCode, string(restBody))
	}
	assertLiveNoteAndTodo(t, client, ts.URL, "Original live note", "Original live todo")

	// A failed restore (corrupt upload) must still reopen stores so the server remains healthy.
	badResp := postMultipart(t, client, ts.URL+"/api/backup/restore", []byte("not-a-valid-zip"), "", "true")
	_ = badResp.Body.Close()
	if badResp.StatusCode != http.StatusBadRequest {
		t.Fatalf("corrupt restore status = %d; want 400", badResp.StatusCode)
	}
	assertLiveNoteAndTodo(t, client, ts.URL, "Original live note", "Original live todo")
	if !strings.Contains(string(restBody), `"restart_recommended":false`) {
		t.Fatalf("a live restore must not ask for a restart: %s", restBody)
	}
	if h.closed != 2 || h.opened != 2 {
		t.Fatalf("lifecycle counts closed=%d opened=%d; want 2, 2", h.closed, h.opened)
	}
}

func TestBackupAPIError500DoesNotLeakPaths(t *testing.T) {
	rec := httptest.NewRecorder()
	writeBackupError(rec, os.ErrNotExist)
	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("status = %d; want 500", rec.Code)
	}
	rec2 := httptest.NewRecorder()
	writeBackupError(rec2, &os.PathError{Op: "rename", Path: "/private/home/alice/tona-data", Err: os.ErrPermission})
	body := rec2.Body.String()
	if rec2.Code != http.StatusInternalServerError {
		t.Fatalf("status = %d; want 500", rec2.Code)
	}
	if strings.Contains(body, "/private/home/alice") {
		t.Fatalf("500 response leaked local path: %s", body)
	}
}
