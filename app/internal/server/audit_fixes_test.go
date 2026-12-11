// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/cookiejar"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/backup"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/devices"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

func startBlockingStreamEngine(t *testing.T) (*httptest.Server, chan struct{}, func()) {
	t.Helper()
	started := make(chan struct{})
	releaseCh := make(chan struct{})
	var once sync.Once
	release := func() { once.Do(func() { close(releaseCh) }) }
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, `{"data":[{"id":"m"}]}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		close(started)
		<-releaseCh
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(func() {
		release()
		srv.Close()
	})
	return srv, started, release
}

func TestRestoreReturnsConflictDuringActiveStreamWithoutFreezingServer(t *testing.T) {
	engSrv, streamStarted, release := startBlockingStreamEngine(t)
	eng, err := engine.New(engSrv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	dataDir, archiveDir := filepath.Join(dir, "data"), filepath.Join(dir, "backups")
	if err := os.MkdirAll(archiveDir, 0o700); err != nil {
		t.Fatal(err)
	}
	chatStore, err := chats.Open(filepath.Join(dataDir, "chats"))
	if err != nil {
		t.Fatal(err)
	}
	c, err := chatStore.Create("Stream test")
	if err != nil {
		t.Fatal(err)
	}
	created, err := backup.Create(backup.CreateOptions{DataDir: dataDir, OutPath: archiveDir})
	if err != nil {
		t.Fatal(err)
	}
	sched := backup.NewScheduler(dataDir, "1.0.0", nil)
	if err := sched.Store().Save(backup.Config{TargetDir: archiveDir, KeepCount: 5}); err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(New(Config{
		Port: "8667", Token: "stream-restore-tok", Engine: eng, Chats: chatStore, Backup: sched, Web: os.DirFS(t.TempDir()),
	}))
	t.Cleanup(func() { release(); ts.Close() })
	client := loginAuditClient(t, ts.URL, "stream-restore-tok")

	streamDone := make(chan error, 1)
	go func() {
		req, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/chats/"+c.ID+"/messages", strings.NewReader(`{"content":"hello"}`))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Tona-App", "1")
		resp, err := client.Do(req)
		if err != nil {
			streamDone <- err
			return
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		streamDone <- nil
	}()
	<-streamStarted

	restoreBody, _ := json.Marshal(map[string]any{"filename": created.Filename, "confirm": true})
	rReq, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/backup/restore", bytes.NewReader(restoreBody))
	rReq.Header.Set("Content-Type", "application/json")
	rReq.Header.Set("X-Tona-App", "1")
	rResp, err := client.Do(rReq)
	if err != nil {
		t.Fatalf("POST /api/backup/restore: %v", err)
	}
	rBody, _ := io.ReadAll(rResp.Body)
	_ = rResp.Body.Close()
	if rResp.StatusCode != http.StatusConflict {
		t.Fatalf("restore during active stream status = %d body=%s; want 409", rResp.StatusCode, string(rBody))
	}

	getCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	gReq, _ := http.NewRequestWithContext(getCtx, http.MethodGet, ts.URL+"/api/chats", nil)
	gReq.Header.Set("X-Tona-App", "1")
	gResp, err := client.Do(gReq)
	if err != nil || gResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /api/chats during stream: resp=%v err=%v; want 200", gResp, err)
	}
	_ = gResp.Body.Close()
	release()
	if err := <-streamDone; err != nil {
		t.Fatalf("stream error: %v", err)
	}
}

type auditSyncHarness struct {
	ts        *httptest.Server
	client    *http.Client
	chatStore *chats.Store
	docStore  *documents.Store
}

func newAuditSyncHarness(t *testing.T) *auditSyncHarness {
	t.Helper()
	dir := t.TempDir()
	chatStore, err := chats.Open(filepath.Join(dir, "chats"))
	if err != nil {
		t.Fatal(err)
	}
	noteStore, err := notes.Open(filepath.Join(dir, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = noteStore.Close() })
	docStore, err := documents.Open(filepath.Join(dir, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = docStore.Close() })
	syncStore, err := syncstore.Open(filepath.Join(dir, "sync.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = syncStore.Close() })
	todoStore, err := todos.Open(filepath.Join(dir, "todos.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = todoStore.Close() })
	todoStore.SetSyncStore(syncStore)
	ts := httptest.NewServer(New(Config{
		Port: "8667", Token: "sync-audit-tok", Chats: chatStore, Notes: noteStore,
		Documents: docStore, Todos: todoStore, Sync: syncStore, Web: os.DirFS(t.TempDir()),
	}))
	t.Cleanup(ts.Close)
	return &auditSyncHarness{
		ts: ts, client: loginAuditClient(t, ts.URL, "sync-audit-tok"),
		chatStore: chatStore, docStore: docStore,
	}
}

func (h *auditSyncHarness) pull(t *testing.T, query string) syncpkg.PullResponse {
	t.Helper()
	req, _ := http.NewRequest(http.MethodGet, h.ts.URL+"/api/sync"+query, nil)
	req.Header.Set("X-Tona-App", "1")
	resp, err := h.client.Do(req)
	if err != nil {
		t.Fatalf("GET /api/sync: %v", err)
	}
	defer resp.Body.Close()
	var out syncpkg.PullResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatalf("decode pull: %v", err)
	}
	return out
}

func TestSyncEmitsDeletedDocumentAndChatTombstones(t *testing.T) {
	h := newAuditSyncHarness(t)
	c, err := h.chatStore.Create("Chat to delete")
	if err != nil {
		t.Fatal(err)
	}
	d, err := h.docStore.Ingest(context.Background(), "invoice.txt", []byte("hello invoice"), nil)
	if err != nil {
		t.Fatal(err)
	}
	snap := h.pull(t, "")
	if len(snap.Documents) != 1 || len(snap.Chats) != 1 {
		t.Fatalf("initial snapshot docs=%d chats=%d; want 1, 1", len(snap.Documents), len(snap.Chats))
	}
	if err := h.docStore.Delete(d.ID); err != nil {
		t.Fatal(err)
	}
	if err := h.chatStore.Delete(c.ID); err != nil {
		t.Fatal(err)
	}
	delta := h.pull(t, "?since="+jsonNumber(snap.Cursor))
	if len(delta.Documents) != 1 || delta.Documents[0].ID != d.ID || !delta.Documents[0].Deleted {
		t.Fatalf("expected deleted document tombstone, got %+v", delta.Documents)
	}
	if len(delta.Chats) != 1 || delta.Chats[0].ID != c.ID || !delta.Chats[0].Deleted {
		t.Fatalf("expected deleted chat tombstone, got %+v", delta.Chats)
	}
}

func TestSyncPushConcurrentIdempotency(t *testing.T) {
	h := newAuditSyncHarness(t)
	payload := `{"client_id":"m1","ops":[{"op_id":"same-op-1","kind":"todo.upsert","entity_id":"t-12345678","client_ts":"2026-12-10T10:00:00.000000000Z","payload":{"title":"Concurrent once"}}]}`
	const workers = 6
	statuses := make([]string, workers)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			req, _ := http.NewRequest(http.MethodPost, h.ts.URL+"/api/sync/push", strings.NewReader(payload))
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("X-Tona-App", "1")
			resp, err := h.client.Do(req)
			if err != nil {
				t.Errorf("push %d: %v", idx, err)
				return
			}
			defer resp.Body.Close()
			var out syncpkg.PushResponse
			if err := json.NewDecoder(resp.Body).Decode(&out); err == nil && len(out.Results) == 1 {
				statuses[idx] = out.Results[0].Status
			}
		}(i)
	}
	wg.Wait()
	applied, dup := 0, 0
	for _, st := range statuses {
		if st == syncpkg.StatusApplied {
			applied++
		} else if st == syncpkg.StatusDuplicate {
			dup++
		}
	}
	if applied != 1 || dup != workers-1 {
		t.Fatalf("concurrent push statuses = %v; want 1 applied and %d duplicate", statuses, workers-1)
	}
}

func TestRevokedDeviceCookieRejectedImmediately(t *testing.T) {
	devStore, err := devices.Open(filepath.Join(t.TempDir(), "devices.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer devStore.Close()
	dev, rawTok, err := devStore.Create("Phone", devices.PlatformIOS)
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(New(Config{
		Port: "8667", Token: "dev-audit-tok", Devices: devStore, Web: os.DirFS(t.TempDir()),
	}))
	defer ts.Close()
	client := loginAuditClient(t, ts.URL, rawTok)

	req, _ := http.NewRequest(http.MethodGet, ts.URL+"/api/session", nil)
	req.Header.Set("X-Tona-App", "1")
	resp, err := client.Do(req)
	if err != nil || resp.StatusCode != http.StatusNoContent {
		t.Fatalf("pre-revoke GET /api/session status=%v err=%v; want 204", resp, err)
	}
	_ = resp.Body.Close()

	if _, err := devStore.Revoke(dev.ID); err != nil {
		t.Fatal(err)
	}
	req2, _ := http.NewRequest(http.MethodGet, ts.URL+"/api/session", nil)
	req2.Header.Set("X-Tona-App", "1")
	resp2, err := client.Do(req2)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp2.Body.Close()
	if resp2.StatusCode != http.StatusUnauthorized {
		t.Fatalf("post-revoke cookie status = %d; want 401", resp2.StatusCode)
	}
}

func loginAuditClient(t *testing.T, baseURL, token string) *http.Client {
	t.Helper()
	jar, err := cookiejar.New(nil)
	if err != nil {
		t.Fatal(err)
	}
	client := &http.Client{
		Jar:       jar,
		Transport: &auditHostTransport{base: http.DefaultTransport},
	}
	body, _ := json.Marshal(map[string]string{"token": token})
	req, _ := http.NewRequest(http.MethodPost, baseURL+"/api/session", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Tona-App", "1")
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("login POST /api/session: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusNoContent && resp.StatusCode != http.StatusOK {
		t.Fatalf("login status = %d; want 204 or 200", resp.StatusCode)
	}
	return client
}

type auditHostTransport struct{ base http.RoundTripper }

func (tr *auditHostTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	clone := req.Clone(req.Context())
	clone.Host = "127.0.0.1:8667"
	clone.Header.Set("Origin", "http://127.0.0.1:8667")
	return tr.base.RoundTrip(clone)
}

func jsonNumber(v int64) string {
	b, _ := json.Marshal(v)
	return string(b)
}
