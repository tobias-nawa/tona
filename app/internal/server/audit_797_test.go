// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agentd"
	"github.com/tobias-nawa/tona/app/internal/backup"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

func makeRestoreFixture(t *testing.T) (dataDir, settingsPath, archivePath string) {
	t.Helper()
	parent := t.TempDir()
	dataDir = filepath.Join(parent, "data")
	if err := os.MkdirAll(dataDir, 0o700); err != nil {
		t.Fatal(err)
	}
	settingsPath = filepath.Join(dataDir, "settings.json")
	if err := os.WriteFile(settingsPath, []byte(`{"locale":"de","onboarded":true}`), 0o600); err != nil {
		t.Fatal(err)
	}
	archivePath = filepath.Join(parent, "snap.zip")
	if _, err := backup.Create(backup.CreateOptions{DataDir: dataDir, OutPath: archivePath}); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(settingsPath, []byte(`{"locale":"en","onboarded":false}`), 0o600); err != nil {
		t.Fatal(err)
	}
	return dataDir, settingsPath, archivePath
}

func TestLiveRestoreAbortsOnAgentPauseTimeoutAndResumes(t *testing.T) {
	dataDir, settingsPath, archivePath := makeRestoreFixture(t)
	var resumed atomic.Int32
	unblock := make(chan struct{})
	defer close(unblock)
	agentSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/agent/v1/stores/pause":
			select {
			case <-r.Context().Done():
			case <-unblock:
			}
		case "/agent/v1/stores/resume":
			resumed.Add(1)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"paused":false}`))
		}
	}))
	defer agentSrv.Close()

	s := &api{
		cfg: Config{
			Backup:      backup.NewScheduler(dataDir, "1.0.0", nil),
			AgentDaemon: agentd.NewClientDirect(agentSrv.URL, "tok"),
		},
		settings:          newSettingsStore(settingsPath, nil),
		agentPauseTimeout: 80 * time.Millisecond,
	}
	_, err := s.runRestoreLocked(archivePath, "")
	if !errors.Is(err, errAgentPauseFailed) {
		t.Fatalf("runRestoreLocked err = %v; want errAgentPauseFailed", err)
	}
	if resumed.Load() != 1 {
		t.Fatalf("best-effort ResumeStores calls = %d; want 1", resumed.Load())
	}
	// Workspace must NOT have been restored while tona-agent held databases open.
	if got := s.settings.get().Locale; got != "en" {
		t.Fatalf("locale changed to %q despite aborted restore; want en", got)
	}
}

func TestLiveRestoreProceedsWhenAgentUnavailable(t *testing.T) {
	dataDir, settingsPath, archivePath := makeRestoreFixture(t)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	deadAddr := ln.Addr().String()
	_ = ln.Close()

	s := &api{
		cfg: Config{
			Backup:      backup.NewScheduler(dataDir, "1.0.0", nil),
			AgentDaemon: agentd.NewClientDirect("http://"+deadAddr, "tok"),
		},
		settings: newSettingsStore(settingsPath, nil),
	}
	if _, err := s.runRestoreLocked(archivePath, ""); err != nil {
		t.Fatalf("runRestoreLocked with stopped agent failed: %v", err)
	}
	if got := s.settings.get().Locale; got != "de" {
		t.Fatalf("post-restore locale = %q; want de", got)
	}
}

func mustOK(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func TestSyncPullBoundedQueriesRespectUpperCursor(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, todoStore, _ := newTodoFixture(t, eng.URL)
	syncStore := f.cfg.Sync

	t1, err := todoStore.Create(todos.CreateInput{Title: "First"})
	mustOK(t, err)
	curAfterFirst, err := syncStore.SyncCursor()
	mustOK(t, err)
	_, err = syncStore.SyncNoteRev(syncstore.NoteLiveState{
		Path: "NoteA", ContentHash: "h1", VersionCount: 1, UpdatedAt: time.Now().UTC().Format(time.RFC3339),
	})
	mustOK(t, err)
	t2, err := todoStore.Create(todos.CreateInput{Title: "Second"})
	mustOK(t, err)
	curAfterAll, err := syncStore.SyncCursor()
	mustOK(t, err)

	earlyTodos, err := todoStore.SyncTodosBounded(0, curAfterFirst)
	mustOK(t, err)
	if len(earlyTodos) != 1 || earlyTodos[0].ID != t1.ID {
		t.Fatalf("SyncTodosBounded(0, %d) = %+v; want only %s", curAfterFirst, earlyTodos, t1.ID)
	}
	earlyNotes, err := syncStore.NotesSinceBounded(0, curAfterFirst)
	mustOK(t, err)
	if len(earlyNotes) != 0 {
		t.Fatalf("NotesSinceBounded(0, %d) = %+v; want empty", curAfterFirst, earlyNotes)
	}
	laterTodos, err := todoStore.SyncTodosBounded(curAfterFirst, curAfterAll)
	mustOK(t, err)
	if len(laterTodos) != 1 || laterTodos[0].ID != t2.ID {
		t.Fatalf("SyncTodosBounded(%d, %d) = %+v; want %s", curAfterFirst, curAfterAll, laterTodos, t2.ID)
	}
	laterNotes, err := syncStore.NotesSinceBounded(curAfterFirst, curAfterAll)
	mustOK(t, err)
	if len(laterNotes) != 1 || laterNotes[0].Path != "NoteA" {
		t.Fatalf("NotesSinceBounded(%d, %d) = %+v; want NoteA", curAfterFirst, curAfterAll, laterNotes)
	}
}

func TestSyncPullConcurrentWritesNeverSkipped(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, todoStore, _ := newTodoFixture(t, eng.URL)

	seenNotes := map[string]bool{}
	seenTodos := map[string]bool{}
	initPull := doSyncPullEpoch(t, f, "since=0")
	cursor, epoch := initPull.Cursor, initPull.Epoch

	const totalWrites = 15
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := range totalWrites {
			name := fmt.Sprintf("RaceNote-%02d", i)
			f.do(t, f.api(http.MethodPost, "/api/notes/pages", fmt.Sprintf(`{"parent":"","name":%q,"text":"v1"}`, name)))
			_, _ = todoStore.Create(todos.CreateInput{Title: fmt.Sprintf("RaceTodo-%02d", i)})
		}
	}()
	recordPull := func() {
		p := doSyncPullEpoch(t, f, fmt.Sprintf("since=%d&epoch=%s", cursor, epoch))
		for _, n := range p.Notes {
			seenNotes[n.Path] = true
		}
		for _, td := range p.Todos {
			seenTodos[td.Title] = true
		}
		cursor = p.Cursor
	}
	for range 12 {
		recordPull()
	}
	wg.Wait()
	recordPull()
	for i := range totalWrites {
		if !seenNotes[fmt.Sprintf("RaceNote-%02d", i)] {
			t.Errorf("concurrent pull skipped RaceNote-%02d", i)
		}
		if !seenTodos[fmt.Sprintf("RaceTodo-%02d", i)] {
			t.Errorf("concurrent pull skipped RaceTodo-%02d", i)
		}
	}
}

func TestNoteRestoreAttachesSyncRev(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, _, _ := newTodoFixture(t, eng.URL)

	cRes := f.do(t, f.api(http.MethodPost, "/api/notes/pages", `{"parent":"","name":"RestoreMe","text":"v1"}`))
	if cRes.Code != http.StatusCreated {
		t.Fatalf("create note = %d %s", cRes.Code, cRes.Body)
	}
	var created notes.Page
	if err := json.Unmarshal(cRes.Body.Bytes(), &created); err != nil {
		t.Fatal(err)
	}
	sRes := f.do(t, f.api(http.MethodPut, "/api/notes/page", fmt.Sprintf(`{"path":"RestoreMe","text":"v2","rev":%q}`, created.Rev)))
	if sRes.Code != http.StatusOK {
		t.Fatalf("save note = %d %s", sRes.Code, sRes.Body)
	}
	vRes := f.do(t, f.api(http.MethodGet, "/api/notes/versions?path=RestoreMe", ""))
	if vRes.Code != http.StatusOK {
		t.Fatalf("versions = %d %s", vRes.Code, vRes.Body)
	}
	var vBody struct {
		Versions []notes.Version `json:"versions"`
	}
	if err := json.Unmarshal(vRes.Body.Bytes(), &vBody); err != nil || len(vBody.Versions) == 0 {
		t.Fatalf("versions decode = (%+v, %v)", vBody, err)
	}
	rRes := f.do(t, f.api(http.MethodPost, "/api/notes/restore", fmt.Sprintf(`{"path":"RestoreMe","version":%q}`, vBody.Versions[0].ID)))
	if rRes.Code != http.StatusOK {
		t.Fatalf("restore = %d %s", rRes.Code, rRes.Body)
	}
	var restored notes.Page
	if err := json.Unmarshal(rRes.Body.Bytes(), &restored); err != nil {
		t.Fatal(err)
	}
	if restored.SyncRev <= created.SyncRev {
		t.Fatalf("noteRestore sync_rev = %d; want > %d", restored.SyncRev, created.SyncRev)
	}
}

func TestFallbackThirdPartyLicensesIncludeMediaLibs(t *testing.T) {
	for _, want := range []string{"github.com/gen2brain/gav1d", "stb_image", "stb_vorbis", "dr_mp3", "dr_flac"} {
		if !strings.Contains(fallbackThirdPartyLicenses, want) {
			t.Errorf("fallbackThirdPartyLicenses missing %q", want)
		}
	}
}
