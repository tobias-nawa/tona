// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

func newTodoFixture(t *testing.T, engURL string) (*fixture, *todos.Store, *documents.Store) {
	t.Helper()
	f := newFixture(t, engURL, "")
	dir := t.TempDir()
	ds, err := documents.Open(filepath.Join(dir, "documents"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ds.Close() })
	ss, err := syncstore.Open(filepath.Join(dir, "sync.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ss.Close() })
	ts, err := todos.Open(filepath.Join(dir, "todos.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ts.Close() })
	ts.SetSources(f.notes, ds)
	ts.SetSyncStore(ss)

	f.cfg.Documents = ds
	f.cfg.Todos = ts
	f.cfg.Sync = ss
	f.cfg.ChatAgent.Documents = ds
	f.cfg.ChatAgent.Todos = ts
	f.h = New(f.cfg)
	f.login(t)
	return f, ts, ds
}

func newTodoStreamEngine(t *testing.T) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Start with the client email first.\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestTodosHTTPCrudSyncAndIsolation(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, ts, ds := newTodoFixture(t, eng.URL)

	if _, err := f.notes.Create("", "Sprint", "# Sprint\n\n- [ ] Ship unified todos\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "PrivateNote", "# Private\n\n- [ ] Hidden private task\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.SetScope("PrivateNote", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if _, err := ds.Ingest(context.Background(), "bill.txt", []byte("Electric Bill\nDate: 2026-04-01\nDue by: 2026-04-15\n"), nil); err != nil {
		t.Fatal(err)
	}

	res := f.do(t, f.api(http.MethodPost, "/api/todos", `{"raw":"Call tax advisor tomorrow #Personal"}`))
	if res.Code != http.StatusCreated {
		t.Fatalf("POST /api/todos: %d %s", res.Code, res.Body)
	}
	var created todos.Todo
	_ = json.Unmarshal(res.Body.Bytes(), &created)
	if created.Title != "Call tax advisor" || created.ListName != "Personal" || created.DueBucket != todos.BucketTomorrow {
		t.Fatalf("unexpected created todo: %+v", created)
	}

	listRes := f.do(t, f.api(http.MethodGet, "/api/todos?view=all", ""))
	var listed todos.ListResponse
	_ = json.Unmarshal(listRes.Body.Bytes(), &listed)
	noteTodoID := findNoteTodoID(t, listed.Todos)
	if noteTodoID == "" || len(listed.Todos) != 3 {
		t.Fatalf("expected 3 shared todos, got %+v", listed.Todos)
	}

	togRes := f.do(t, f.api(http.MethodPost, "/api/todos/"+noteTodoID+"/toggle", `{}`))
	if togRes.Code != http.StatusOK {
		t.Fatalf("POST toggle: %d %s", togRes.Code, togRes.Body)
	}
	pg, _ := f.notes.Page("Sprint")
	if !strings.Contains(pg.Text, "- [x] Ship unified todos") {
		t.Fatalf("note markdown not synced over HTTP: %q", pg.Text)
	}

	delRes := f.do(t, f.api(http.MethodDelete, "/api/todos/"+created.ID, ""))
	if delRes.Code != http.StatusNoContent {
		t.Fatalf("DELETE todo: %d %s", delRes.Code, delRes.Body)
	}
	if _, err := ts.Get(created.ID); !todos.IsNotFound(err) {
		t.Fatalf("expected deleted todo to be gone, err=%v", err)
	}
}

func findNoteTodoID(t *testing.T, items []todos.Todo) string {
	t.Helper()
	var id string
	for _, item := range items {
		if strings.Contains(item.Title, "Hidden private") {
			t.Fatalf("local note leaked into /api/todos: %+v", item)
		}
		if item.SourceKind == todos.SourceNote {
			id = item.ID
		}
	}
	return id
}

func TestTodosHTTPAskAndPlan(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, _, _ := newTodoFixture(t, eng.URL)

	res := f.do(t, f.api(http.MethodPost, "/api/todos", `{"raw":"Send invoice tomorrow #Finance"}`))
	var created todos.Todo
	_ = json.Unmarshal(res.Body.Bytes(), &created)

	askList := f.do(t, f.api(http.MethodPost, "/api/todos/ask", `{"view":"all","content":"What should I do first?"}`))
	if askList.Code != http.StatusOK || !strings.Contains(askList.Body.String(), "Start with the client email first.") {
		t.Fatalf("POST /api/todos/ask: %d %s", askList.Code, askList.Body)
	}
	askOne := f.do(t, f.api(http.MethodPost, "/api/todos/"+created.ID+"/ask", `{"content":"Draft a reminder"}`))
	if askOne.Code != http.StatusOK || !strings.Contains(askOne.Body.String(), "Start with the client email first.") {
		t.Fatalf("POST /api/todos/{id}/ask: %d %s", askOne.Code, askOne.Body)
	}

	propRes := f.do(t, f.api(http.MethodPost, "/api/todos/plan/propose", `{}`))
	if propRes.Code != http.StatusOK {
		t.Fatalf("POST /api/todos/plan/propose: %d %s", propRes.Code, propRes.Body)
	}
	var prop todos.PlanProposal
	_ = json.Unmarshal(propRes.Body.Bytes(), &prop)
	applyBody, _ := json.Marshal(map[string]any{"focus_ids": prop.FocusIDs, "defer_ids": prop.DeferIDs})
	applyRes := f.do(t, f.api(http.MethodPost, "/api/todos/plan/apply", string(applyBody)))
	if applyRes.Code != http.StatusOK {
		t.Fatalf("POST /api/todos/plan/apply: %d %s", applyRes.Code, applyRes.Body)
	}
}

func TestTodoAgentTools(t *testing.T) {
	dir := t.TempDir()
	ts, err := todos.Open(filepath.Join(dir, "todos.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer ts.Close()

	ns, err := notes.Open(filepath.Join(dir, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	defer ns.Close()
	_, _ = ns.Create("", "Secret", "- [ ] Private secret checkbox\n")
	_, _ = ns.SetScope("Secret", notes.ScopeLocal)
	ts.SetSources(ns, nil)

	c := &agent.Canvas{Todos: ts}
	addRes := c.Call("add_todo", `{"title":"Book dentist","due":"today","list":"Personal"}`)
	if addRes.Failed || !addRes.HasChanged(agent.DomainTodo) {
		t.Fatalf("add_todo failed: %+v", addRes)
	}
	listRes := c.Call("list_todos", `{"view":"all"}`)
	if listRes.Failed || !strings.Contains(listRes.Text, "Book dentist") || strings.Contains(listRes.Text, "Private secret") {
		t.Fatalf("list_todos unexpected output: %+v", listRes)
	}
	doneRes := c.Call("complete_todo", `{"title":"Book dentist"}`)
	if doneRes.Failed || !doneRes.HasChanged(agent.DomainTodo) {
		t.Fatalf("complete_todo failed: %+v", doneRes)
	}
	comp, _ := ts.List("completed", "")
	if len(comp.Todos) != 1 || comp.Todos[0].Title != "Book dentist" {
		t.Fatalf("expected completed todo, got %+v", comp.Todos)
	}
}

func TestTodoLinkedSourceContextClipsUTF8OnBoundary(t *testing.T) {
	dir := t.TempDir()
	ns, err := notes.Open(filepath.Join(dir, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	defer ns.Close()
	ds, err := documents.Open(filepath.Join(dir, "documents"))
	if err != nil {
		t.Fatal(err)
	}
	defer ds.Close()

	notePrefix := strings.Repeat("a", 2999)
	if _, err := ns.Create("", "Budget", notePrefix+"€tail"); err != nil {
		t.Fatal(err)
	}
	docPrefix := strings.Repeat("b", 2998)
	ingested, err := ds.Ingest(context.Background(), "spec.txt", []byte(docPrefix+"😀tail"), nil)
	if err != nil {
		t.Fatal(err)
	}

	s := &api{cfg: Config{Notes: ns, Documents: ds}}
	noteOut := s.todoLinkedSourceContext(todos.Todo{SourceKind: todos.SourceNote, SourceRef: "Budget#1"})
	if len(noteOut) > 3000 || !utf8.ValidString(noteOut) || strings.ContainsRune(noteOut, '\uFFFD') || noteOut != notePrefix {
		t.Fatalf("note context invalid UTF-8 len=%d valid=%v", len(noteOut), utf8.ValidString(noteOut))
	}

	docOut := s.todoLinkedSourceContext(todos.Todo{SourceKind: todos.SourceDoc, SourceRef: ingested.ID})
	if len(docOut) > 3000 || !utf8.ValidString(docOut) || strings.ContainsRune(docOut, '\uFFFD') || docOut != docPrefix {
		t.Fatalf("doc context invalid UTF-8 len=%d valid=%v", len(docOut), utf8.ValidString(docOut))
	}
}
