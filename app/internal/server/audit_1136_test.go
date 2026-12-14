// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/charts"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
)

func TestCanvasChartInsertNoteBlocksInlineInLocalChatAndInlineEditedLocalChart(t *testing.T) {
	fx := setupCanvasChartScopeFixture(t)
	if _, err := fx.f.notes.Create("", "SharedNote", "# SharedNote\n"); err != nil {
		t.Fatal(err)
	}

	// 1) Inline chart created inside a chat that has local content.
	localChat, err := fx.f.store.Create("Local Inline Chat")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := fx.f.store.Append(localChat.ID, chats.Message{Role: "user", Content: "Private numbers", Scope: chats.ScopeLocal}); err != nil {
		t.Fatal(err)
	}
	inlineComputed, err := charts.ComputeInline(charts.InlineSpec{
		Kind:       "bar",
		Title:      "Private Inline Chart",
		Categories: []string{"Q1", "Q2"},
		Series:     []charts.InlineSeries{{Name: "Salary", Values: []float64{100, 120}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	inlineWgt, err := fx.f.cfg.Canvas.Add(localChat.ID, canvas.Model, canvas.Chart, "Private Inline Chart", canvas.Content{Chart: inlineComputed}, "")
	if err != nil {
		t.Fatal(err)
	}
	inlineEndpoint := "/api/chats/" + localChat.ID + "/canvas/" + inlineWgt.ID + "/insert-note"
	assertSourceRestricted(t, fx.f, http.MethodPost, inlineEndpoint, `{"path":"SharedNote"}`)

	out := noteCall(t, fx.f, http.MethodPost, inlineEndpoint, `{"name":"Local Inline Export"}`, http.StatusOK)
	assertChartExportIsLocal(t, fx.f, localChat.ID, out)

	// 2) Chart from local source edited inline via agent update_chart must stay local on insert-note.
	cTools := &agent.Canvas{
		Store: fx.f.cfg.Canvas, Sources: fx.f.files, Documents: fx.f.cfg.Documents, Chat: fx.chatA,
	}
	createArgs, _ := json.Marshal(map[string]any{
		"source": fx.localSrc.ID, "kind": "bar", "title": "Local Workbook", "x": "Region", "y": []string{"Revenue"},
	})
	if res := cTools.Call("create_chart", string(createArgs)); res.Failed {
		t.Fatalf("create_chart failed: %s", res.Text)
	}
	widgets, err := fx.f.cfg.Canvas.List(fx.chatA)
	if err != nil || len(widgets) == 0 {
		t.Fatalf("list canvas: %v", err)
	}
	wid := widgets[len(widgets)-1].ID
	updArgs, _ := json.Marshal(map[string]any{
		"id":         wid,
		"categories": []string{"North", "South"},
		"series":     []map[string]any{{"name": "Revenue", "values": []float64{99, 101}}},
	})
	if res := cTools.Call("update_chart", string(updArgs)); res.Failed {
		t.Fatalf("update_chart inline failed: %s", res.Text)
	}
	updEndpoint := "/api/chats/" + fx.chatA + "/canvas/" + wid + "/insert-note"
	assertSourceRestricted(t, fx.f, http.MethodPost, updEndpoint, `{"path":"SharedNote"}`)
	out2 := noteCall(t, fx.f, http.MethodPost, updEndpoint, `{"name":"Edited Local Export"}`, http.StatusOK)
	assertChartExportIsLocal(t, fx.f, fx.chatA, out2)
}

func assertChartExportIsLocal(t *testing.T, f *fixture, ownerChat string, out map[string]any) {
	t.Helper()
	notePath, _ := out["path"].(string)
	imgID, _ := out["image_source"].(string)
	if notePath == "" || imgID == "" {
		t.Fatalf("expected path and image_source, got %+v", out)
	}
	pg, err := f.notes.Page(notePath)
	if err != nil || pg.Scope != notes.ScopeLocal || !notes.HasLocalFrontmatter(pg.Text) {
		t.Fatalf("exported note must be local: err=%v scope=%q text=%q", err, pg.Scope, pg.Text)
	}
	src, err := f.files.Get(imgID)
	if err != nil || !src.IsLocal() || src.ScopeOwner != ownerChat {
		t.Fatalf("exported PNG source must be local to %s: err=%v src=%+v", ownerChat, err, src)
	}
}

func TestCreateChartPNGSourceLocalHasNoSharedRaceWindow(t *testing.T) {
	fx := setupCanvasChartScopeFixture(t)
	wid := postChartWidget(t, fx.f, fx.chatA, chartWidgetContent(fx.localSrc.ID, fx.localSrc.ID))
	wgt, err := fx.f.cfg.Canvas.Get(fx.chatA, wid)
	if err != nil {
		t.Fatal(err)
	}
	srv := &api{cfg: fx.f.cfg, sync: newSyncState()}

	var stop atomic.Bool
	var leaks atomic.Int64
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for !stop.Load() {
			list, err := fx.f.files.List(sources.Filter{SharedOnly: true})
			if err != nil {
				continue
			}
			for _, src := range list {
				if strings.HasSuffix(src.Name, ".png") {
					leaks.Add(1)
				}
			}
		}
	}()

	for range 8 {
		id, err := srv.createChartPNGSource(wgt, "light", true, fx.chatA)
		if err != nil || id == "" {
			stop.Store(true)
			wg.Wait()
			t.Fatalf("createChartPNGSource: id=%q err=%v", id, err)
		}
	}
	stop.Store(true)
	wg.Wait()
	if leaks.Load() > 0 {
		t.Fatalf("observed %d transient shared PNG leaks during local chart export", leaks.Load())
	}
}

func TestNotesChatResetReturnsConflictDuringActiveRun(t *testing.T) {
	entered := make(chan struct{})
	release := make(chan struct{})
	eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		close(entered)
		<-release
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Streamed answer.\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	defer eng.Close()

	f := newFixture(t, eng.URL, "")
	chatDone := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		chatDone <- f.do(t, f.api(http.MethodPost, "/api/notes/chat", `{"page":"","content":"Long question"}`))
	}()
	<-entered

	resetRes := f.do(t, f.api(http.MethodPost, "/api/notes/chat/reset", `{}`))
	if resetRes.Code != http.StatusConflict {
		close(release)
		<-chatDone
		t.Fatalf("POST /api/notes/chat/reset while busy = %d %s; want 409", resetRes.Code, resetRes.Body.String())
	}

	close(release)
	chatRes := <-chatDone
	if chatRes.Code != http.StatusOK {
		t.Fatalf("notes chat stream = %d %s; want 200", chatRes.Code, chatRes.Body.String())
	}
	msgs := noteCall(t, f, http.MethodGet, "/api/notes/chat", "", http.StatusOK)["messages"].([]any)
	if len(msgs) != 2 {
		t.Fatalf("expected 2 messages after busy reset rejection, got %d: %+v", len(msgs), msgs)
	}

	idleReset := f.do(t, f.api(http.MethodPost, "/api/notes/chat/reset", `{}`))
	if idleReset.Code != http.StatusNoContent {
		t.Fatalf("idle reset = %d %s; want 204", idleReset.Code, idleReset.Body.String())
	}
	msgsAfter := noteCall(t, f, http.MethodGet, "/api/notes/chat", "", http.StatusOK)["messages"].([]any)
	if len(msgsAfter) != 0 {
		t.Fatalf("expected 0 messages after idle reset, got %d", len(msgsAfter))
	}
}

func setupExternalSyncFixture(t *testing.T) (*fixture, *notes.Store, string, func(time.Duration)) {
	t.Helper()
	eng := newTodoStreamEngine(t)
	f, ts, _ := newTodoFixture(t, eng.URL)
	notesDir := filepath.Join(t.TempDir(), "notes-disk")
	ns, err := notes.Open(notesDir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ns.Close() })
	ss, err := syncstore.Open(filepath.Join(t.TempDir(), "sync-disk.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ss.Close() })

	var mu sync.Mutex
	curTime := time.Date(2026, 6, 1, 10, 0, 0, 0, time.UTC)
	nowFn := func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return curTime
	}
	advance := func(d time.Duration) {
		mu.Lock()
		curTime = curTime.Add(d)
		mu.Unlock()
	}

	ts.SetNow(nowFn)
	ts.SetSources(ns, f.cfg.Documents)
	ts.SetSyncStore(ss)
	f.notes = ns
	f.cfg.Notes = ns
	f.cfg.Sync = ss
	srv, handler := newServer(f.cfg)
	srv.sync.now = nowFn
	f.h = handler
	f.login(t)
	return f, ns, notesDir, advance
}

func TestSyncReconcilesExternalNoteDiskLocalFrontmatter(t *testing.T) {
	f, ns, notesDir, advance := setupExternalSyncFixture(t)

	if _, err := ns.Create("", "TTLNote", "# TTLNote\n\n- [ ] TTL task\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := ns.Create("", "SnapNote", "# SnapNote\n\n- [ ] Snap task\n"); err != nil {
		t.Fatal(err)
	}

	pull1 := doSyncPull(t, f, 0)
	if len(pull1.Notes) != 2 || len(pull1.Todos) != 2 {
		t.Fatalf("initial pull: notes=%d todos=%d, want 2 and 2", len(pull1.Notes), len(pull1.Todos))
	}

	// Case A: external disk edit adds scope: local frontmatter; incremental pull after TTL emits tombstones.
	genBefore := ns.Gen()
	ttlFile := filepath.Join(notesDir, "TTLNote.md")
	if err := os.WriteFile(ttlFile, []byte("---\nscope: local\n---\n\n# TTLNote\n\n- [ ] TTL task\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if ns.Gen() != genBefore {
		t.Fatalf("expected external disk edit to leave notes.Gen() unchanged")
	}

	advance(31 * time.Second)
	pull2 := doSyncPull(t, f, pull1.Cursor)
	assertNoteTombstone(t, pull2, "TTLNote")
	assertVirtualTodoTombstone(t, pull2)

	// Case B: external disk edit adds scope: local frontmatter; since=0 snapshot rescans immediately without waiting for TTL.
	snapFile := filepath.Join(notesDir, "SnapNote.md")
	if err := os.WriteFile(snapFile, []byte("---\nscope: local\n---\n\n# SnapNote\n\n- [ ] Snap task\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	pullSnap := doSyncPull(t, f, 0)
	if len(pullSnap.Notes) != 0 || len(pullSnap.Todos) != 0 {
		t.Fatalf("since=0 snapshot leaked externally local note or todo: notes=%+v todos=%+v", pullSnap.Notes, pullSnap.Todos)
	}
	pullDelta := doSyncPull(t, f, pull2.Cursor)
	assertNoteTombstone(t, pullDelta, "SnapNote")
	assertVirtualTodoTombstone(t, pullDelta)
}

func assertNoteTombstone(t *testing.T, resp pullRespDecoded, path string) {
	t.Helper()
	for _, n := range resp.Notes {
		if n.Path == path && n.Deleted {
			return
		}
	}
	t.Fatalf("expected deleted tombstone for note %q, got notes=%+v", path, resp.Notes)
}

func assertVirtualTodoTombstone(t *testing.T, resp pullRespDecoded) {
	t.Helper()
	for _, td := range resp.Todos {
		if strings.HasPrefix(td.ID, "note:") && td.DeletedAt != "" {
			return
		}
	}
	t.Fatalf("expected virtual note-todo tombstone, got todos=%+v", resp.Todos)
}
