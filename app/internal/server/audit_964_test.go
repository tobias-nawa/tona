// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

func seedHTTPVirtualTodos(t *testing.T, f *fixture, ts *todos.Store) (ids []string, frontRev, docID string) {
	t.Helper()
	if _, err := f.notes.Create("", "Board", "# Board\n- [ ] Board secret task\n"); err != nil {
		t.Fatal(err)
	}
	frontPg, err := f.notes.Create("", "Front", "# Front\n- [ ] Front secret task\n")
	if err != nil {
		t.Fatal(err)
	}
	doc, err := f.cfg.Documents.Ingest(context.Background(), "tax.txt", []byte("Tax Bill\nDate: 2026-04-01\nDue by: 2026-04-20\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	listed, err := ts.List("all", "")
	if err != nil || len(listed.Todos) != 3 {
		t.Fatalf("expected 3 virtual todos, got %+v err=%v", listed.Todos, err)
	}
	for _, item := range listed.Todos {
		ids = append(ids, item.ID)
		res := f.do(t, f.api(http.MethodPatch, "/api/todos/"+item.ID, `{"priority":3,"notes":"Private detail"}`))
		if res.Code != http.StatusOK {
			t.Fatalf("PATCH %s: %d %s", item.ID, res.Code, res.Body)
		}
	}
	return ids, frontPg.Rev, doc.ID
}

func assertHTTPSyncPushRejectsIDs(t *testing.T, f *fixture, ids []string) {
	t.Helper()
	var ops []syncpkg.PushOp
	for i, id := range ids {
		s := string(rune('a' + i))
		ops = append(ops,
			syncpkg.PushOp{OpID: "patch-" + s, Kind: syncpkg.OpTodoPatch, EntityID: id, ClientTS: "2026-04-15T12:00:00.000000000Z", Payload: json.RawMessage(`{"priority":4}`)},
			syncpkg.PushOp{OpID: "upsert-" + s, Kind: syncpkg.OpTodoUpsert, EntityID: id, ClientTS: "2026-04-15T12:00:00.000000000Z", Payload: json.RawMessage(`{"title":"Leak"}`)},
			syncpkg.PushOp{OpID: "reorder-" + s, Kind: syncpkg.OpTodoReorder, EntityID: id, ClientTS: "2026-04-15T12:00:00.000000000Z", Payload: json.RawMessage(`{"sort_key":"a5"}`)},
			syncpkg.PushOp{OpID: "delete-" + s, Kind: syncpkg.OpTodoDelete, EntityID: id, ClientTS: "2026-04-15T12:00:00.000000000Z"},
		)
	}
	pushRes := doSyncPush(t, f, syncpkg.PushRequest{ClientID: "ios-964", Ops: ops})
	for _, r := range pushRes.Results {
		if r.Status != syncpkg.StatusRejected || len(r.Todo) > 0 {
			t.Fatalf("expected rejected op without todo body, got %+v", r)
		}
	}
}

func TestHTTPScopeSwitchPurgesVirtualTodosAndBlocksSyncPush(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, ts, _ := newTodoFixture(t, eng.URL)
	ids, frontRev, docID := seedHTTPVirtualTodos(t, f, ts)
	snap0 := doSyncPull(t, f, 0)

	// Switch all 3 sources to local via HTTP endpoints (scope API + frontmatter save).
	if res := f.do(t, f.api(http.MethodPatch, "/api/notes/scope", `{"path":"Board","scope":"local"}`)); res.Code != http.StatusOK {
		t.Fatalf("PATCH /api/notes/scope: %d %s", res.Code, res.Body)
	}
	saveBody, _ := json.Marshal(map[string]string{
		"path": "Front", "rev": frontRev, "text": "---\nscope: local\n---\n# Front\n- [ ] Front secret task\n",
	})
	if res := f.do(t, f.api(http.MethodPut, "/api/notes/page", string(saveBody))); res.Code != http.StatusOK {
		t.Fatalf("PUT /api/notes/page: %d %s", res.Code, res.Body)
	}
	if res := f.do(t, f.api(http.MethodPatch, "/api/documents/"+docID+"/scope", `{"scope":"local"}`)); res.Code != http.StatusOK {
		t.Fatalf("PATCH /api/documents/{id}/scope: %d %s", res.Code, res.Body)
	}

	assertHTTPSyncPushRejectsIDs(t, f, ids)

	// Trigger sort-key rebalance and verify delta pull emits clean tombstones only.
	if _, err := ts.Create(todos.CreateInput{Title: "Max key", SortKey: strings.Repeat("z", 4096)}); err != nil {
		t.Fatal(err)
	}
	if _, err := ts.Create(todos.CreateInput{Title: "Rebalance trigger"}); err != nil {
		t.Fatal(err)
	}
	assertHTTPSyncTombstonesOnly(t, doSyncPull(t, f, snap0.Cursor).Todos, ids)
}

func assertHTTPSyncTombstonesOnly(t *testing.T, items []todos.Todo, ids []string) {
	t.Helper()
	for _, id := range ids {
		found := false
		for _, td := range items {
			if td.ID != id {
				continue
			}
			found = true
			if td.DeletedAt == "" || td.Title != "" || td.Notes != "" || td.Excerpt != "" || td.SourceRef != "" {
				t.Fatalf("local-backed virtual todo %s leaked in sync pull: %+v", id, td)
			}
		}
		if !found {
			t.Fatalf("expected tombstone for %s in sync pull delta: %+v", id, items)
		}
	}
}

func TestHTTPRestoreTodoHardening(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, _, _ := newTodoFixture(t, eng.URL)

	res := f.do(t, f.api(http.MethodPost, "/api/todos", `{"title":"Undo me","due_date":"2026-04-20"}`))
	if res.Code != http.StatusCreated {
		t.Fatalf("POST /api/todos: %d %s", res.Code, res.Body)
	}
	var created todos.Todo
	_ = json.Unmarshal(res.Body.Bytes(), &created)

	// Active todo cannot be restored.
	rawCreated, _ := json.Marshal(created)
	if r := f.do(t, f.api(http.MethodPost, "/api/todos/restore", string(rawCreated))); r.Code != http.StatusNotFound {
		t.Fatalf("restore active todo: got %d, want 404 (%s)", r.Code, r.Body)
	}

	// Delete then restore succeeds.
	if r := f.do(t, f.api(http.MethodDelete, "/api/todos/"+created.ID, "")); r.Code != http.StatusNoContent {
		t.Fatalf("DELETE: %d %s", r.Code, r.Body)
	}
	if r := f.do(t, f.api(http.MethodPost, "/api/todos/restore", string(rawCreated))); r.Code != http.StatusOK {
		t.Fatalf("restore deleted todo: got %d, want 200 (%s)", r.Code, r.Body)
	}

	// Unknown ID rejected with 404.
	if r := f.do(t, f.api(http.MethodPost, "/api/todos/restore", `{"id":"t_injected_999","title":"Injected"}`)); r.Code != http.StatusNotFound {
		t.Fatalf("restore unknown ID: got %d, want 404 (%s)", r.Code, r.Body)
	}

	// Malformed fields rejected with 400.
	if r := f.do(t, f.api(http.MethodPost, "/api/todos/restore", `{"id":"`+created.ID+`","due_date":"not-a-date"}`)); r.Code != http.StatusBadRequest {
		t.Fatalf("restore malformed due_date: got %d, want 400 (%s)", r.Code, r.Body)
	}
	if r := f.do(t, f.api(http.MethodPost, "/api/todos/restore", `{"id":"`+created.ID+`","scope":"bogus"}`)); r.Code != http.StatusBadRequest {
		t.Fatalf("restore malformed scope: got %d, want 400 (%s)", r.Code, r.Body)
	}
}

func TestHTTPNotesChatViewsFilterLocalPage(t *testing.T) {
	fe := newFakeEngine(t, "data: {\"choices\":[{\"delta\":{\"content\":\"Secret summary 964.\"}}]}\n\ndata: [DONE]\n\n")
	f := newFixture(t, fe.URL, "")
	if _, err := f.notes.Create("", "PrivateNote", "---\nscope: local\n---\n# Secret\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "PublicNote", "# Public\n"); err != nil {
		t.Fatal(err)
	}
	res := f.do(t, f.api(http.MethodPost, "/api/notes/chat", `{"page":"PrivateNote","content":"Summarize secret"}`))
	if res.Code != http.StatusOK {
		t.Fatalf("POST /api/notes/chat: %d %s", res.Code, res.Body)
	}
	if msgs := noteCall(t, f, http.MethodGet, "/api/notes/chat?page=PublicNote", "", http.StatusOK)["messages"].([]any); len(msgs) != 0 {
		t.Fatalf("local notes chat leaked into PublicNote views: %v", msgs)
	}
	if msgs := noteCall(t, f, http.MethodGet, "/api/notes/chat", "", http.StatusOK)["messages"].([]any); len(msgs) != 0 {
		t.Fatalf("local notes chat leaked into empty-page views: %v", msgs)
	}
	if msgs := noteCall(t, f, http.MethodGet, "/api/notes/chat?page=PrivateNote", "", http.StatusOK)["messages"].([]any); len(msgs) != 2 {
		t.Fatalf("expected 2 messages on PrivateNote views, got %v", msgs)
	}
}
