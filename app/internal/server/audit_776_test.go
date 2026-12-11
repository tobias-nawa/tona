// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/agentd"
	"github.com/tobias-nawa/tona/app/internal/backup"
	"github.com/tobias-nawa/tona/app/internal/notes"
	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

type pullRespWithEpoch struct {
	Cursor     int64                      `json:"cursor"`
	Epoch      string                     `json:"epoch"`
	Reset      bool                       `json:"reset"`
	ServerTime string                     `json:"server_time"`
	Todos      []todos.Todo               `json:"todos"`
	Notes      []syncpkg.NoteSyncItem     `json:"notes"`
	Documents  []syncpkg.DocumentSyncItem `json:"documents"`
	Chats      []syncpkg.ChatSyncItem     `json:"chats"`
}

func doSyncPullEpoch(t *testing.T, f *fixture, query string) pullRespWithEpoch {
	t.Helper()
	res := f.do(t, f.api(http.MethodGet, "/api/sync?"+query, ""))
	if res.Code != http.StatusOK {
		t.Fatalf("GET /api/sync?%s: %d %s", query, res.Code, res.Body)
	}
	var out pullRespWithEpoch
	if err := json.Unmarshal(res.Body.Bytes(), &out); err != nil {
		t.Fatalf("decode GET /api/sync?%s: %v", query, err)
	}
	return out
}

func TestNotePageSyncRevAndContentRevPushFallback(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, _, _ := newTodoFixture(t, eng.URL)

	cRes := f.do(t, f.api(http.MethodPost, "/api/notes/pages", `{"parent":"","name":"Roadmap","text":"v1"}`))
	if cRes.Code != http.StatusCreated {
		t.Fatalf("POST /api/notes/pages = %d %s", cRes.Code, cRes.Body)
	}
	gRes := f.do(t, f.api(http.MethodGet, "/api/notes/page?path=Roadmap", ""))
	if gRes.Code != http.StatusOK {
		t.Fatalf("GET /api/notes/page = %d %s", gRes.Code, gRes.Body)
	}
	var pg notes.Page
	if err := json.Unmarshal(gRes.Body.Bytes(), &pg); err != nil {
		t.Fatal(err)
	}
	if pg.Rev == "" || pg.SyncRev < 1 {
		t.Fatalf("GET /api/notes/page missing rev/sync_rev: rev=%q sync_rev=%d", pg.Rev, pg.SyncRev)
	}

	// base_rev == 0 with matching content_rev must apply cleanly without conflict copy.
	push1 := doSyncPush(t, f, syncpkg.PushRequest{
		ClientID: "ios-1",
		Ops: []syncpkg.PushOp{{
			OpID:     "op-note-content-rev",
			Kind:     syncpkg.OpNoteSave,
			EntityID: "Roadmap",
			BaseRev:  0,
			Payload:  json.RawMessage(`{"text":"v2 via content_rev","content_rev":"` + pg.Rev + `"}`),
		}},
	})
	if len(push1.Results) != 1 || push1.Results[0].Status != syncpkg.StatusApplied || push1.Results[0].NoteRev <= pg.SyncRev {
		t.Fatalf("content_rev push = %+v; want applied with incremented note_rev", push1.Results)
	}
	nextRev := push1.Results[0].NoteRev

	// Integer base_rev == sync_rev must also apply cleanly.
	push2 := doSyncPush(t, f, syncpkg.PushRequest{
		ClientID: "android-1",
		Ops: []syncpkg.PushOp{{
			OpID:     "op-note-sync-rev",
			Kind:     syncpkg.OpNoteSave,
			EntityID: "Roadmap",
			BaseRev:  nextRev,
			Payload:  json.RawMessage(`{"text":"v3 via sync_rev"}`),
		}},
	})
	if len(push2.Results) != 1 || push2.Results[0].Status != syncpkg.StatusApplied {
		t.Fatalf("sync_rev push = %+v; want applied", push2.Results)
	}

	// Mismatched content_rev with base_rev == 0 must create a conflict copy.
	push3 := doSyncPush(t, f, syncpkg.PushRequest{
		ClientID: "ios-2",
		Ops: []syncpkg.PushOp{{
			OpID:     "op-note-conflict",
			Kind:     syncpkg.OpNoteSave,
			EntityID: "Roadmap",
			BaseRev:  0,
			Payload:  json.RawMessage(`{"text":"stale edit","content_rev":"0000000000000000"}`),
		}},
	})
	if len(push3.Results) != 1 || push3.Results[0].Status != syncpkg.StatusConflictCopy {
		t.Fatalf("mismatched content_rev push = %+v; want conflict_copy", push3.Results)
	}
}

func TestSyncPullEpochAndResetOnCursorOrEpochMismatch(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, todoStore, _ := newTodoFixture(t, eng.URL)

	if _, err := todoStore.Create(todos.CreateInput{Title: "Buy milk"}); err != nil {
		t.Fatal(err)
	}
	initPull := doSyncPullEpoch(t, f, "since=0")
	if initPull.Epoch == "" || initPull.Reset || len(initPull.Todos) != 1 || initPull.Cursor < 1 {
		t.Fatalf("initial pull = %+v", initPull)
	}

	// Matching epoch and up-to-date since -> no reset, empty delta.
	delta := doSyncPullEpoch(t, f, "since=1&epoch="+initPull.Epoch)
	if delta.Reset || delta.Epoch != initPull.Epoch {
		t.Fatalf("matching epoch delta = %+v", delta)
	}

	// Future since > cursor -> reset: true with full snapshot.
	future := doSyncPullEpoch(t, f, "since=9999&epoch="+initPull.Epoch)
	if !future.Reset || len(future.Todos) != 1 || future.Cursor != initPull.Cursor {
		t.Fatalf("since > cursor pull = %+v; want reset=true + full snapshot", future)
	}

	// Mismatched epoch (e.g. after backup restore) -> reset: true with full snapshot.
	if _, err := f.cfg.Sync.RotateWorkspaceEpoch(); err != nil {
		t.Fatal(err)
	}
	mismatch := doSyncPullEpoch(t, f, "since=1&epoch="+initPull.Epoch)
	if !mismatch.Reset || mismatch.Epoch == initPull.Epoch || len(mismatch.Todos) != 1 {
		t.Fatalf("epoch mismatch pull = %+v; want reset=true + new epoch + full snapshot", mismatch)
	}
}

func TestAudioTranscriptionsTreatedAsStreamingRequest(t *testing.T) {
	fe := newFakeEngine(t, "")
	f := newFixture(t, fe.URL, "")
	s, h := newServer(f.cfg)
	f.h = h
	f.login(t)

	found := false
	for _, rm := range s.routes {
		if rm.Pattern == "POST /api/audio/transcriptions" {
			found = rm.Streaming
		}
	}
	if !found {
		t.Fatal("POST /api/audio/transcriptions must be declaratively registered as a streaming route")
	}

	if !s.beginRestore() {
		t.Fatal("expected beginRestore to succeed")
	}
	defer s.endRestore()

	res := f.do(t, f.api(http.MethodPost, "/api/audio/transcriptions", ""))
	if res.Code != http.StatusConflict {
		t.Fatalf("POST /api/audio/transcriptions during restore = %d %s; want 409 Conflict", res.Code, res.Body)
	}
}

func TestLiveRestorePausesAgentAndReloadsSettings(t *testing.T) {
	parent := t.TempDir()
	dataDir := filepath.Join(parent, "data")
	if err := os.MkdirAll(dataDir, 0o700); err != nil {
		t.Fatal(err)
	}
	settingsPath := filepath.Join(dataDir, "settings.json")
	if err := os.WriteFile(settingsPath, []byte(`{"locale":"de","onboarded":true}`), 0o600); err != nil {
		t.Fatal(err)
	}
	archivePath := filepath.Join(parent, "snap.zip")
	if _, err := backup.Create(backup.CreateOptions{DataDir: dataDir, OutPath: archivePath}); err != nil {
		t.Fatal(err)
	}
	// Mutate live settings to en before restore.
	if err := os.WriteFile(settingsPath, []byte(`{"locale":"en","onboarded":false}`), 0o600); err != nil {
		t.Fatal(err)
	}

	var paused, resumed atomic.Int32
	agentSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/agent/v1/stores/pause":
			paused.Add(1)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"paused":true}`))
		case "/agent/v1/stores/resume":
			resumed.Add(1)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"paused":false}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer agentSrv.Close()

	sched := backup.NewScheduler(dataDir, "1.0.0", nil)
	s := &api{
		cfg: Config{
			Backup:      sched,
			AgentDaemon: agentd.NewClientDirect(agentSrv.URL, "tok"),
		},
		settings: newSettingsStore(settingsPath, nil),
	}
	if got := s.settings.get().Locale; got != "en" {
		t.Fatalf("pre-restore locale = %q; want en", got)
	}
	if _, err := s.runRestoreLocked(archivePath, ""); err != nil {
		t.Fatalf("runRestoreLocked: %v", err)
	}
	if paused.Load() != 1 || resumed.Load() != 1 {
		t.Fatalf("agent pause/resume counts = (%d, %d); want (1, 1)", paused.Load(), resumed.Load())
	}
	if got := s.settings.get(); got.Locale != "de" || !got.Onboarded {
		t.Fatalf("post-restore settings = %+v; want {Locale:de Onboarded:true}", got)
	}
}
