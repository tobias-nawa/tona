// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"time"

	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

func TestHTTPCreateTodoRejectsCollidingIDs(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, ts, _ := newTodoFixture(t, eng.URL)

	sharedID := "0194f0a0-7c1b-7000-8000-000000005001"
	localID := "0194f0a0-7c1b-7000-8000-000000005002"
	tombID := "0194f0a0-7c1b-7000-8000-000000005003"
	seedCollisionFixtures(t, f, ts, sharedID, localID, tombID)

	for _, id := range []string{sharedID, localID, tombID} {
		r := f.do(t, f.api(http.MethodPost, "/api/todos", `{"id":"`+id+`","title":"Overwrite attempt"}`))
		if r.Code != http.StatusConflict || !strings.Contains(r.Body.String(), `"exists"`) {
			t.Fatalf("POST colliding id=%s: got %d %s, want 409 exists", id, r.Code, r.Body)
		}
	}

	assertCollisionStateUntouched(t, f, sharedID, tombID)
}

func seedCollisionFixtures(t *testing.T, f *fixture, ts *todos.Store, sharedID, localID, tombID string) {
	t.Helper()
	res := f.do(t, f.api(http.MethodPost, "/api/todos", `{"id":"`+sharedID+`","title":"Shared original"}`))
	if res.Code != http.StatusCreated {
		t.Fatalf("POST /api/todos shared: %d %s", res.Code, res.Body)
	}
	if _, err := ts.Create(todos.CreateInput{
		ID:         localID,
		Title:      "Local secret",
		Scope:      todos.ScopeLocal,
		ScopeOwner: "chat-1",
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := ts.Create(todos.CreateInput{ID: tombID, Title: "Tombstoned original"}); err != nil {
		t.Fatal(err)
	}
	if err := ts.Delete(tombID); err != nil {
		t.Fatal(err)
	}
}

func assertCollisionStateUntouched(t *testing.T, f *fixture, sharedID, tombID string) {
	t.Helper()
	listRes := f.do(t, f.api(http.MethodGet, "/api/todos?view=all", ""))
	if listRes.Code != http.StatusOK {
		t.Fatalf("GET /api/todos: %d %s", listRes.Code, listRes.Body)
	}
	var listed todos.ListResponse
	if err := json.Unmarshal(listRes.Body.Bytes(), &listed); err != nil {
		t.Fatal(err)
	}
	if len(listed.Todos) != 1 || listed.Todos[0].ID != sharedID || listed.Todos[0].Title != "Shared original" {
		t.Fatalf("unexpected visible todos after 409 collisions: %+v", listed.Todos)
	}

	restoredRes := f.do(t, f.api(http.MethodPost, "/api/todos/restore", `{"id":"`+tombID+`"}`))
	if restoredRes.Code != http.StatusOK {
		t.Fatalf("POST /api/todos/restore tombID: %d %s", restoredRes.Code, restoredRes.Body)
	}
	var restored todos.Todo
	if err := json.Unmarshal(restoredRes.Body.Bytes(), &restored); err != nil {
		t.Fatal(err)
	}
	if restored.Title != "Tombstoned original" {
		t.Fatalf("tombstone was altered: got title %q, want %q", restored.Title, "Tombstoned original")
	}
}

func TestHTTPCreateAndSyncUpsertRejectInvalidSourceKind(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, _, _ := newTodoFixture(t, eng.URL)

	for _, kind := range []string{"", "manual", "ai"} {
		body := `{"title":"Valid todo","source_kind":"` + kind + `"}`
		r := f.do(t, f.api(http.MethodPost, "/api/todos", body))
		if r.Code != http.StatusCreated {
			t.Fatalf("POST /api/todos source_kind=%q: got %d %s, want 201", kind, r.Code, r.Body)
		}
	}
	for _, bad := range []string{"note", "doc", "bogus"} {
		body := `{"title":"Ghost todo","source_kind":"` + bad + `"}`
		r := f.do(t, f.api(http.MethodPost, "/api/todos", body))
		if r.Code != http.StatusBadRequest || !strings.Contains(r.Body.String(), `"invalid"`) {
			t.Fatalf("POST /api/todos source_kind=%q: got %d %s, want 400 invalid", bad, r.Code, r.Body)
		}
	}

	ops := []syncpkg.PushOp{
		{
			OpID: "valid-empty", Kind: syncpkg.OpTodoUpsert,
			EntityID: "0194f0a0-7c1b-7000-8000-000000006001",
			ClientTS: "2026-04-15T12:00:00.000000000Z",
			Payload:  json.RawMessage(`{"title":"Sync empty","source_kind":""}`),
		},
		{
			OpID: "valid-manual", Kind: syncpkg.OpTodoUpsert,
			EntityID: "0194f0a0-7c1b-7000-8000-000000006002",
			ClientTS: "2026-04-15T12:00:00.000000000Z",
			Payload:  json.RawMessage(`{"title":"Sync manual","source_kind":"manual"}`),
		},
		{
			OpID: "valid-ai", Kind: syncpkg.OpTodoUpsert,
			EntityID: "0194f0a0-7c1b-7000-8000-000000006003",
			ClientTS: "2026-04-15T12:00:00.000000000Z",
			Payload:  json.RawMessage(`{"title":"Sync ai","source_kind":"ai"}`),
		},
		{
			OpID: "bad-note", Kind: syncpkg.OpTodoUpsert,
			EntityID: "0194f0a0-7c1b-7000-8000-000000006004",
			ClientTS: "2026-04-15T12:00:00.000000000Z",
			Payload:  json.RawMessage(`{"title":"Ghost note","source_kind":"note"}`),
		},
		{
			OpID: "bad-doc", Kind: syncpkg.OpTodoUpsert,
			EntityID: "0194f0a0-7c1b-7000-8000-000000006005",
			ClientTS: "2026-04-15T12:00:00.000000000Z",
			Payload:  json.RawMessage(`{"title":"Ghost doc","source_kind":"doc"}`),
		},
		{
			OpID: "bad-bogus", Kind: syncpkg.OpTodoUpsert,
			EntityID: "0194f0a0-7c1b-7000-8000-000000006006",
			ClientTS: "2026-04-15T12:00:00.000000000Z",
			Payload:  json.RawMessage(`{"title":"Ghost bogus","source_kind":"bogus"}`),
		},
	}
	pushRes := doSyncPush(t, f, syncpkg.PushRequest{ClientID: "ios-1025-kind", Ops: ops})
	for i, r := range pushRes.Results {
		if i < 3 {
			if r.Status != syncpkg.StatusApplied {
				t.Fatalf("op %s = %+v, want applied", r.OpID, r)
			}
			continue
		}
		if r.Status != syncpkg.StatusRejected || r.Error != "invalid todo data" {
			t.Fatalf("op %s = %+v, want rejected with invalid todo data", r.OpID, r)
		}
	}
}

func TestHTTPSyncUpsertEnforcesMaxTodos(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, ts, _ := newTodoFixture(t, eng.URL)
	ts.SetMaxTodos(2)

	id1 := "0194f0a0-7c1b-7000-8000-000000007001"
	id2 := "0194f0a0-7c1b-7000-8000-000000007002"
	id3 := "0194f0a0-7c1b-7000-8000-000000007003"

	if _, err := ts.Create(todos.CreateInput{ID: id1, Title: "Slot 1"}); err != nil {
		t.Fatal(err)
	}
	if _, err := ts.Create(todos.CreateInput{ID: id2, Title: "Slot 2"}); err != nil {
		t.Fatal(err)
	}

	// Pushing a new todo at quota returns structured rejection error.
	pushCreate := doSyncPush(t, f, syncpkg.PushRequest{
		ClientID: "ios-1025-cap",
		Ops: []syncpkg.PushOp{{
			OpID:     "cap-new",
			Kind:     syncpkg.OpTodoUpsert,
			EntityID: id3,
			ClientTS: "2026-04-15T12:00:00.000000000Z",
			Payload:  json.RawMessage(`{"title":"Over quota"}`),
		}},
	})
	if len(pushCreate.Results) != 1 || pushCreate.Results[0].Status != syncpkg.StatusRejected ||
		pushCreate.Results[0].Error != "maximum number of todos reached" {
		t.Fatalf("new sync upsert over quota = %+v", pushCreate.Results)
	}

	// Free slot via delete, refill with id3, then attempt revive of id1 via sync upsert.
	if err := ts.Delete(id1); err != nil {
		t.Fatal(err)
	}
	if _, err := ts.Create(todos.CreateInput{ID: id3, Title: "Slot 3"}); err != nil {
		t.Fatal(err)
	}
	futureTS := time.Now().UTC().Add(time.Hour).Format(time.RFC3339Nano)
	pushRevive := doSyncPush(t, f, syncpkg.PushRequest{
		ClientID: "ios-1025-cap",
		Ops: []syncpkg.PushOp{{
			OpID:     "cap-revive",
			Kind:     syncpkg.OpTodoUpsert,
			EntityID: id1,
			ClientTS: futureTS,
			Payload:  json.RawMessage(`{"title":"Revived over quota"}`),
		}},
	})
	if len(pushRevive.Results) != 1 || pushRevive.Results[0].Status != syncpkg.StatusRejected ||
		pushRevive.Results[0].Error != "maximum number of todos reached" {
		t.Fatalf("revive sync upsert over quota = %+v", pushRevive.Results)
	}
}
