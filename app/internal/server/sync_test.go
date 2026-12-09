// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

type pullRespDecoded struct {
	Cursor     int64                      `json:"cursor"`
	ServerTime string                     `json:"server_time"`
	Todos      []todos.Todo               `json:"todos"`
	Notes      []syncpkg.NoteSyncItem     `json:"notes"`
	Documents  []syncpkg.DocumentSyncItem `json:"documents"`
	Chats      []syncpkg.ChatSyncItem     `json:"chats"`
}

func doSyncPull(t *testing.T, f *fixture, since int64) pullRespDecoded {
	t.Helper()
	path := fmt.Sprintf("/api/sync?since=%d", since)
	res := f.do(t, f.api(http.MethodGet, path, ""))
	if res.Code != http.StatusOK {
		t.Fatalf("GET %s: %d %s", path, res.Code, res.Body)
	}
	var out pullRespDecoded
	if err := json.Unmarshal(res.Body.Bytes(), &out); err != nil {
		t.Fatalf("decode GET %s: %v (%s)", path, err, res.Body)
	}
	return out
}

func doSyncPush(t *testing.T, f *fixture, req syncpkg.PushRequest) syncpkg.PushResponse {
	t.Helper()
	body, err := json.Marshal(req)
	if err != nil {
		t.Fatal(err)
	}
	res := f.do(t, f.api(http.MethodPost, "/api/sync/push", string(body)))
	if res.Code != http.StatusOK {
		t.Fatalf("POST /api/sync/push: %d %s", res.Code, res.Body)
	}
	var out syncpkg.PushResponse
	if err := json.Unmarshal(res.Body.Bytes(), &out); err != nil {
		t.Fatalf("decode POST /api/sync/push: %v (%s)", err, res.Body)
	}
	return out
}

func TestSyncAuthGuardAndValidation(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, _, _ := newTodoFixture(t, eng.URL)

	// Unauthenticated requests must be rejected.
	saved := f.cookie
	f.cookie = nil
	if res := f.do(t, f.api(http.MethodGet, "/api/sync?since=0", "")); res.Code != http.StatusUnauthorized {
		t.Fatalf("unauthenticated GET /api/sync = %d, want 401", res.Code)
	}
	if res := f.do(t, f.api(http.MethodPost, "/api/sync/push", `{"client_id":"ios","ops":[]}`)); res.Code != http.StatusUnauthorized {
		t.Fatalf("unauthenticated POST /api/sync/push = %d, want 401", res.Code)
	}
	f.cookie = saved

	if res := f.do(t, f.api(http.MethodGet, "/api/sync?since=-5", "")); res.Code != http.StatusBadRequest {
		t.Fatalf("negative since = %d, want 400", res.Code)
	}
	if res := f.do(t, f.api(http.MethodGet, "/api/sync?since=abc", "")); res.Code != http.StatusBadRequest {
		t.Fatalf("invalid since = %d, want 400", res.Code)
	}
}

func seedSharedAndLocalEntities(t *testing.T, f *fixture, ds *documents.Store) {
	t.Helper()
	if _, err := f.store.Create("Sync test chat"); err != nil {
		t.Fatal(err)
	}
	if _, err := ds.Ingest(context.Background(), "invoice.txt", []byte("Shared Invoice\nDate: 2026-04-01\n"), nil); err != nil {
		t.Fatal(err)
	}
	privDoc, err := ds.Ingest(context.Background(), "secret.txt", []byte("Private Doc\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ds.SetScope(privDoc.ID, documents.ScopeLocal, "chat1"); err != nil {
		t.Fatal(err)
	}
}

func TestSyncOfflineTodoLifecycleDeltaAndReorder(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, _, ds := newTodoFixture(t, eng.URL)
	seedSharedAndLocalEntities(t, f, ds)

	id1 := "0194f100-0001-7000-8000-000000000001"
	id2 := "0194f100-0002-7000-8000-000000000002"
	push1 := doSyncPush(t, f, syncpkg.PushRequest{
		ClientID: "ios-device-1",
		Ops: []syncpkg.PushOp{
			{
				OpID: "op-create-1", Kind: syncpkg.OpTodoUpsert, EntityID: id1,
				ClientTS: "2026-12-09T14:00:00.000000Z",
				Payload:  json.RawMessage(`{"title":"Buy milk","list_name":"Personal","priority":2,"notes":"oat milk"}`),
			},
			{
				OpID: "op-create-2", Kind: syncpkg.OpTodoUpsert, EntityID: id2,
				ClientTS: "2026-12-09T14:00:01.000000Z",
				Payload:  json.RawMessage(`{"title":"Ship offline sync","list_name":"Work"}`),
			},
		},
	})
	assertAllApplied(t, push1.Results, 2)

	snap := doSyncPull(t, f, 0)
	if len(snap.Todos) != 2 || len(snap.Documents) != 1 || len(snap.Chats) != 1 || snap.Cursor == 0 {
		t.Fatalf("unexpected snapshot: cursor=%d todos=%d docs=%d chats=%d", snap.Cursor, len(snap.Todos), len(snap.Documents), len(snap.Chats))
	}
	reRes := f.do(t, f.api(http.MethodPost, "/api/todos/"+id2+"/reorder", `{"before_id":"`+id1+`"}`))
	if reRes.Code != http.StatusOK {
		t.Fatalf("POST reorder: %d %s", reRes.Code, reRes.Body)
	}
	pushDel := doSyncPush(t, f, syncpkg.PushRequest{
		ClientID: "ios-device-1",
		Ops:      []syncpkg.PushOp{{OpID: "op-del-1", Kind: syncpkg.OpTodoDelete, EntityID: id1, ClientTS: "2026-12-09T14:05:00.000000Z"}},
	})
	assertAllApplied(t, pushDel.Results, 1)

	assertDeltaHasTombstone(t, f, snap.Cursor, id1, id2)
}

func assertAllApplied(t *testing.T, results []syncpkg.OpResult, want int) {
	t.Helper()
	if len(results) != want {
		t.Fatalf("got %d results, want %d (%+v)", len(results), want, results)
	}
	for i, r := range results {
		if r.Status != syncpkg.StatusApplied {
			t.Fatalf("result[%d] = %+v, want applied", i, r)
		}
	}
}

func assertDeltaHasTombstone(t *testing.T, f *fixture, since int64, deletedID, activeID string) {
	t.Helper()
	delta := doSyncPull(t, f, since)
	if delta.Cursor <= since || len(delta.Todos) != 2 {
		t.Fatalf("expected 2 delta todos (reordered + tombstone), got cursor=%d todos=%+v", delta.Cursor, delta.Todos)
	}
	foundTombstone := false
	for _, td := range delta.Todos {
		if td.ID == deletedID && td.DeletedAt != "" {
			foundTombstone = true
		}
	}
	if !foundTombstone {
		t.Fatalf("expected tombstone for %s in delta: %+v", deletedID, delta.Todos)
	}
	snap2 := doSyncPull(t, f, 0)
	if len(snap2.Todos) != 1 || snap2.Todos[0].ID != activeID {
		t.Fatalf("expected only active todo %s in since=0 snapshot, got %+v", activeID, snap2.Todos)
	}
}

func TestSyncConcurrentLWWFieldMergeAndIdempotency(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, _, _ := newTodoFixture(t, eng.URL)
	id := "0194f200-0001-7000-8000-000000000001"

	initPush := doSyncPush(t, f, syncpkg.PushRequest{
		ClientID: "ios-1",
		Ops: []syncpkg.PushOp{{
			OpID: "op-init", Kind: syncpkg.OpTodoUpsert, EntityID: id,
			ClientTS: "2026-12-09T14:00:00.000000Z",
			Payload:  json.RawMessage(`{"title":"Draft proposal","done":false,"priority":1}`),
		}},
	})
	assertAllApplied(t, initPush.Results, 1)

	desktopPush := doSyncPush(t, f, syncpkg.PushRequest{
		ClientID: "desktop-1",
		Ops: []syncpkg.PushOp{{
			OpID: "op-desktop-title", Kind: syncpkg.OpTodoPatch, EntityID: id,
			ClientTS: "2026-12-09T14:02:00.000000Z",
			Payload:  json.RawMessage(`{"title":"Final proposal"}`),
		}},
	})
	assertAllApplied(t, desktopPush.Results, 1)

	// Mobile offline toggled done=true and edited title at T1 (T0 < T1 < T2): both fields merge cleanly.
	mobilePush := doSyncPush(t, f, syncpkg.PushRequest{
		ClientID: "ios-1",
		Ops: []syncpkg.PushOp{{
			OpID: "op-mobile-toggle", Kind: syncpkg.OpTodoPatch, EntityID: id,
			ClientTS: "2026-12-09T14:01:00.000000Z",
			Payload:  json.RawMessage(`{"title":"Offline title","done":true}`),
		}},
	})
	var merged todos.Todo
	_ = json.Unmarshal(mobilePush.Results[0].Todo, &merged)
	if merged.Title != "Final proposal" || !merged.Done {
		t.Fatalf("expected merged title='Final proposal' done=true, got title=%q done=%v", merged.Title, merged.Done)
	}

	newerPush := doSyncPush(t, f, syncpkg.PushRequest{
		ClientID: "android-1",
		Ops: []syncpkg.PushOp{{
			OpID: "op-android-title-t3", Kind: syncpkg.OpTodoPatch, EntityID: id,
			ClientTS: "2026-12-09T14:03:00.000000Z",
			Payload:  json.RawMessage(`{"title":"Reviewed proposal"}`),
		}},
	})
	var merged2 todos.Todo
	_ = json.Unmarshal(newerPush.Results[0].Todo, &merged2)
	if merged2.Title != "Reviewed proposal" {
		t.Fatalf("expected T3 title to win, got %q", merged2.Title)
	}
	assertReplayIdempotent(t, f, id, newerPush.Cursor)
}

func assertReplayIdempotent(t *testing.T, f *fixture, id string, cursorBefore int64) {
	t.Helper()
	replay := doSyncPush(t, f, syncpkg.PushRequest{
		ClientID: "ios-1",
		Ops: []syncpkg.PushOp{
			{
				OpID: "op-init", Kind: syncpkg.OpTodoUpsert, EntityID: id,
				ClientTS: "2026-12-09T14:00:00.000000Z",
				Payload:  json.RawMessage(`{"title":"Draft proposal","done":false}`),
			},
			{
				OpID: "op-mobile-toggle", Kind: syncpkg.OpTodoPatch, EntityID: id,
				ClientTS: "2026-12-09T14:01:00.000000Z",
				Payload:  json.RawMessage(`{"done":false}`),
			},
		},
	})
	if replay.Cursor != cursorBefore {
		t.Fatalf("replay bumped cursor: %d -> %d", cursorBefore, replay.Cursor)
	}
	for i, r := range replay.Results {
		if r.Status != syncpkg.StatusDuplicate {
			t.Fatalf("replay[%d].Status = %q, want duplicate", i, r.Status)
		}
	}
	snap := doSyncPull(t, f, 0)
	if len(snap.Todos) != 1 || snap.Todos[0].Title != "Reviewed proposal" || !snap.Todos[0].Done {
		t.Fatalf("replay mutated state: %+v", snap.Todos)
	}
}

func seedSyncNotes(t *testing.T, f *fixture) int64 {
	t.Helper()
	if _, err := f.notes.Create("", "Projects", "# Projects\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("Projects", "Roadmap", "# Roadmap v1\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "PrivateSecret", "# Local only\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.SetScope("PrivateSecret", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	snap := doSyncPull(t, f, 0)
	var rev int64
	for _, n := range snap.Notes {
		if n.Path == "PrivateSecret" {
			t.Fatal("local note leaked into /api/sync")
		}
		if n.Path == "Projects/Roadmap" {
			rev = n.Rev
		}
	}
	if rev != 1 {
		t.Fatalf("expected Projects/Roadmap rev=1, got %d", rev)
	}
	return rev
}

func TestSyncNoteCleanApplyConflictCopyAndSecurity(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, _, _ := newTodoFixture(t, eng.URL)
	roadmapRev := seedSyncNotes(t, f)

	cleanRes := doSyncPush(t, f, syncpkg.PushRequest{
		ClientID: "ios-1",
		Ops: []syncpkg.PushOp{{
			OpID: "op-note-clean", Kind: syncpkg.OpNoteSave, EntityID: "Projects/Roadmap",
			ClientTS: "2026-12-09T14:10:00Z", BaseRev: roadmapRev,
			Payload: json.RawMessage(`{"text":"# Roadmap v2 from mobile\n"}`),
		}},
	})
	if cleanRes.Results[0].Status != syncpkg.StatusApplied || cleanRes.Results[0].NoteRev != 2 {
		t.Fatalf("clean note save failed: %+v", cleanRes.Results[0])
	}
	pg2, err := f.notes.Page("Projects/Roadmap")
	if err != nil || pg2.Text != "# Roadmap v2 from mobile\n" {
		t.Fatalf("note content not updated: err=%v text=%q", err, pg2.Text)
	}

	// Desktop edits note offline to v3; mobile stale push (base_rev=2) creates lossless conflict copy.
	if _, err := f.notes.Save("Projects/Roadmap", "# Roadmap v3 from desktop\n", pg2.Rev); err != nil {
		t.Fatal(err)
	}
	assertNoteConflictCopyAndReplay(t, f)
	assertNoteSyncSecurityRejects(t, f)
}

func assertNoteConflictCopyAndReplay(t *testing.T, f *fixture) {
	t.Helper()
	conflictOp := syncpkg.PushOp{
		OpID: "op-note-conflict", Kind: syncpkg.OpNoteSave, EntityID: "Projects/Roadmap",
		ClientTS: "2026-12-09T14:15:00Z", BaseRev: 2,
		Payload: json.RawMessage(`{"text":"# Roadmap offline mobile edits\n"}`),
	}
	cr := doSyncPush(t, f, syncpkg.PushRequest{ClientID: "android-1", Ops: []syncpkg.PushOp{conflictOp}}).Results[0]
	if cr.Status != syncpkg.StatusConflictCopy || !strings.HasPrefix(cr.ConflictPath, "Projects/Roadmap (Offline conflict ") {
		t.Fatalf("expected conflict_copy, got %+v", cr)
	}
	if orig, err := f.notes.Page("Projects/Roadmap"); err != nil || orig.Text != "# Roadmap v3 from desktop\n" {
		t.Fatalf("desktop note was overwritten on conflict: err=%v text=%q", err, orig.Text)
	}
	if copyPg, err := f.notes.Page(cr.ConflictPath); err != nil || copyPg.Text != "# Roadmap offline mobile edits\n" {
		t.Fatalf("conflict copy wrong: err=%v text=%q", err, copyPg.Text)
	}
	replay := doSyncPush(t, f, syncpkg.PushRequest{ClientID: "android-1", Ops: []syncpkg.PushOp{conflictOp}}).Results[0]
	if replay.Status != syncpkg.StatusDuplicate || replay.ConflictPath != cr.ConflictPath {
		t.Fatalf("conflict replay mismatch: %+v", replay)
	}
}

func assertNoteSyncSecurityRejects(t *testing.T, f *fixture) {
	t.Helper()
	secRes := doSyncPush(t, f, syncpkg.PushRequest{
		ClientID: "ios-1",
		Ops: []syncpkg.PushOp{
			{OpID: "op-note-traversal", Kind: syncpkg.OpNoteSave, EntityID: "../outside", Payload: json.RawMessage(`{"text":"pwn"}`)},
			{OpID: "op-note-local", Kind: syncpkg.OpNoteSave, EntityID: "PrivateSecret", BaseRev: 1, Payload: json.RawMessage(`{"text":"overwrite"}`)},
		},
	})
	for i, r := range secRes.Results {
		if r.Status != syncpkg.StatusRejected {
			t.Fatalf("security op[%d] should be rejected, got %+v", i, r)
		}
	}
}

func TestSyncConcurrentClientsRace(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, _, _ := newTodoFixture(t, eng.URL)

	var wg sync.WaitGroup
	for g := range 6 {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			id := fmt.Sprintf("0194f900-0000-7000-8000-%012d", worker)
			doSyncPush(t, f, syncpkg.PushRequest{
				ClientID: fmt.Sprintf("client-%d", worker),
				Ops: []syncpkg.PushOp{{
					OpID:     fmt.Sprintf("race-op-%d", worker),
					Kind:     syncpkg.OpTodoUpsert,
					EntityID: id,
					ClientTS: fmt.Sprintf("2026-12-09T14:20:%02dZ", worker),
					Payload:  json.RawMessage(fmt.Sprintf(`{"title":"Concurrent task %d"}`, worker)),
				}},
			})
			_ = doSyncPull(t, f, 0)
		}(g)
	}
	wg.Wait()

	snap := doSyncPull(t, f, 0)
	if len(snap.Todos) != 6 {
		t.Fatalf("expected 6 concurrent todos, got %d", len(snap.Todos))
	}
}
