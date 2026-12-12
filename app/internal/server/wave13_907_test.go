// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"path/filepath"
	"testing"
	"testing/fstest"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

func newCrossProcessNotesFixture(t *testing.T) (*fixture, *notes.Store, *notes.Store) {
	t.Helper()
	dir := t.TempDir()
	notesDir := filepath.Join(dir, "notes")
	appNotes, err := notes.Open(notesDir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = appNotes.Close() })
	agentNotes, err := notes.Open(notesDir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = agentNotes.Close() })

	chatStore, err := chats.Open(filepath.Join(dir, "chats"))
	if err != nil {
		t.Fatal(err)
	}
	docStore, err := documents.Open(filepath.Join(dir, "documents"))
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
	todoStore.SetSources(appNotes, docStore)
	todoStore.SetSyncStore(syncStore)

	f := &fixture{
		store: chatStore,
		notes: appNotes,
		cfg: Config{
			Port:      testPort,
			Token:     testToken,
			Chats:     chatStore,
			Notes:     appNotes,
			Documents: docStore,
			Todos:     todoStore,
			Sync:      syncStore,
			Web:       fstest.MapFS{"index.html": {Data: []byte("<!doctype html>")}},
		},
	}
	f.h = New(f.cfg)
	f.login(t)
	return f, appNotes, agentNotes
}

func TestCrossProcessNotesRefreshTodosAndSync(t *testing.T) {
	f, appNotes, agentNotes := newCrossProcessNotesFixture(t)

	// Warm both noteTodoCache and syncState with initial appNotes.Gen().
	genBefore := appNotes.Gen()
	warmTodos := f.do(t, f.api(http.MethodGet, "/api/todos?view=all", ""))
	if warmTodos.Code != http.StatusOK {
		t.Fatalf("warm GET /api/todos: %d %s", warmTodos.Code, warmTodos.Body)
	}
	initialSync := doSyncPull(t, f, 0)

	actor := notes.Actor{By: "model", Task: "agent-1", Label: "Create note"}
	if _, err := agentNotes.CreateAs(actor, "", "AgentPlan", "# Plan\n\n- [ ] Ship wave 13 fix\n"); err != nil {
		t.Fatal(err)
	}
	if genAfter := appNotes.Gen(); genAfter <= genBefore {
		t.Fatalf("appNotes.Gen() did not advance: before=%d after=%d", genBefore, genAfter)
	}

	todoRes := f.do(t, f.api(http.MethodGet, "/api/todos?view=all", ""))
	if todoRes.Code != http.StatusOK {
		t.Fatalf("GET /api/todos: %d %s", todoRes.Code, todoRes.Body)
	}
	var todoList struct {
		Todos []todos.Todo `json:"todos"`
	}
	if err := json.Unmarshal(todoRes.Body.Bytes(), &todoList); err != nil {
		t.Fatal(err)
	}
	if !hasTodoTitle(todoList.Todos, "Ship wave 13 fix") {
		t.Fatalf("GET /api/todos missing cross-process note task: %+v", todoList.Todos)
	}

	delta := doSyncPull(t, f, initialSync.Cursor)
	if !hasTodoTitle(delta.Todos, "Ship wave 13 fix") {
		t.Fatalf("GET /api/sync missing cross-process note checkbox todo: %+v", delta.Todos)
	}
	foundNote := false
	for _, n := range delta.Notes {
		if n.Path == "AgentPlan" && !n.Deleted {
			foundNote = true
		}
	}
	if !foundNote {
		t.Fatalf("GET /api/sync missing cross-process note AgentPlan: %+v", delta.Notes)
	}
}

func hasTodoTitle(items []todos.Todo, want string) bool {
	for _, it := range items {
		if it.Title == want {
			return true
		}
	}
	return false
}

func TestDeleteChatWithNilCanvasReturnsNoContent(t *testing.T) {
	store, err := chats.Open(filepath.Join(t.TempDir(), "chats"))
	if err != nil {
		t.Fatal(err)
	}
	f := &fixture{
		store: store,
		cfg: Config{
			Port:   testPort,
			Token:  testToken,
			Chats:  store,
			Canvas: nil,
			Web:    fstest.MapFS{"index.html": {Data: []byte("<!doctype html>")}},
		},
	}
	f.h = New(f.cfg)
	f.login(t)

	created, err := store.Create("Disposable chat")
	if err != nil {
		t.Fatal(err)
	}
	res := f.do(t, f.api(http.MethodDelete, "/api/chats/"+created.ID, ""))
	if res.Code != http.StatusNoContent {
		t.Fatalf("DELETE /api/chats/%s = %d %s, want 204", created.ID, res.Code, res.Body)
	}
	if store.Has(created.ID) {
		t.Fatalf("chat %s still exists after DELETE", created.ID)
	}
}
