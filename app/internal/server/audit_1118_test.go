// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/knowledge"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

type audit1118ServerEnv struct {
	f        *fixture
	docs     *documents.Store
	todos    *todos.Store
	schedule *schedule.Store
	ks       *knowledge.Store
}

func newAudit1118ServerEnv(t *testing.T, engURL string) audit1118ServerEnv {
	t.Helper()
	f, docs, syncer := newScopeFixture(t, engURL)
	base := t.TempDir()
	ks, err := knowledge.Open(filepath.Join(base, "knowledge.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ks.Close() })
	syncDB, err := syncstore.Open(filepath.Join(base, "sync.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = syncDB.Close() })
	todoStore, err := todos.Open(filepath.Join(base, "todos.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = todoStore.Close() })
	todoStore.SetSources(f.notes, docs)
	todoStore.SetSyncStore(syncDB)
	schedStore, err := schedule.Open(filepath.Join(base, "scheduled.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = schedStore.Close() })
	f.cfg.Knowledge = knowledge.NewSyncer(ks, f.notes, docs, f.store, f.files)
	f.cfg.Sync = syncDB
	f.cfg.Todos = todoStore
	f.cfg.Schedule = schedStore
	f.cfg.ChatAgent = &agent.ChatRunner{
		Engine: f.cfg.Engine, Canvas: f.cfg.Canvas, Sources: f.files,
		Notes: f.notes, Documents: docs, DocSearch: docSearchAdapter{syncer},
		Todos: todoStore, Schedule: schedStore,
	}
	f.h = New(f.cfg)
	f.login(t)
	return audit1118ServerEnv{f: f, docs: docs, todos: todoStore, schedule: schedStore, ks: ks}
}

func TestLocalChatToolsIsolateTodosNotesAndScheduleOverHTTP(t *testing.T) {
	const todoCanary = "TODOCANARY1118"
	const noteCanary = "NOTECANARY1118"
	const schedCanary = "SCHEDCANARY1118"
	se := newScriptedToolEngine(t)
	env := newAudit1118ServerEnv(t, se.URL)

	if _, err := env.f.notes.Create("", "SharedHub", "Clean shared note"); err != nil {
		t.Fatal(err)
	}
	chat := createChat(t, env.f)
	addTodoArgs, _ := json.Marshal(map[string]any{"title": "Call specialist " + todoCanary, "list": "SecretList1118"})
	writeSharedArgs, _ := json.Marshal(map[string]any{"path": "SharedHub", "text": "Leaked " + noteCanary})
	appendSharedArgs, _ := json.Marshal(map[string]any{"path": "SharedHub", "text": "Appended " + noteCanary})
	createNoteArgs, _ := json.Marshal(map[string]any{"name": "LocalSummary1118", "text": "Private " + noteCanary})
	schedArgs, _ := json.Marshal(map[string]any{"action": "add", "title": "Reminder " + schedCanary, "when": "tomorrow 9:00"})

	se.mu.Lock()
	se.script = []string{
		sseToolCall("c1", "add_todo", string(addTodoArgs)),
		sseToolCall("c2", "write_page", string(writeSharedArgs)),
		sseToolCall("c3", "append_to_page", string(appendSharedArgs)),
		sseToolCall("c4", "create_page", string(createNoteArgs)),
		sseToolCall("c5", "schedule", string(schedArgs)),
		sseText("Done privately."),
	}
	se.mu.Unlock()

	body, _ := json.Marshal(map[string]any{"content": "Handle my private medical data", "scope": chats.ScopeLocal})
	if r := env.f.do(t, env.f.api(http.MethodPost, "/api/chats/"+chat.ID+"/messages", string(body))); r.Code != http.StatusOK {
		t.Fatalf("send local chat message: %d %s", r.Code, r.Body.String())
	}

	assertAudit1118SharedSurfacesClean(t, env, todoCanary, noteCanary, schedCanary)
}

func assertAudit1118SharedSurfacesClean(t *testing.T, env audit1118ServerEnv, todoCanary, noteCanary, schedCanary string) {
	t.Helper()
	assertLocalTodoHiddenOverHTTP(t, env, todoCanary)
	assertLocalSyncAndNoteClean(t, env, todoCanary, noteCanary)
	jobs, err := env.schedule.List()
	if err != nil || len(jobs) != 0 {
		t.Fatalf("schedule.db leaked %q: jobs=%+v err=%v", schedCanary, jobs, err)
	}
}

func assertLocalTodoHiddenOverHTTP(t *testing.T, env audit1118ServerEnv, todoCanary string) {
	t.Helper()
	todoRes := env.f.do(t, env.f.api(http.MethodGet, "/api/todos?view=all", ""))
	if todoRes.Code != http.StatusOK {
		t.Fatalf("GET /api/todos = %d: %s", todoRes.Code, todoRes.Body.String())
	}
	if strings.Contains(todoRes.Body.String(), todoCanary) || strings.Contains(todoRes.Body.String(), "SecretList1118") {
		t.Fatalf("local todo leaked into GET /api/todos: %s", todoRes.Body.String())
	}
	if len(env.todos.LocalIDs()) != 1 {
		t.Fatalf("expected 1 persisted local todo, got %v", env.todos.LocalIDs())
	}
	localTodoID := env.todos.LocalIDs()[0]
	if askOne := env.f.do(t, env.f.api(http.MethodPost, "/api/todos/"+localTodoID+"/ask", `{"content":"Details?"}`)); askOne.Code != http.StatusNotFound {
		t.Fatalf("POST /api/todos/%s/ask on local todo = %d, want 404", localTodoID, askOne.Code)
	}
	if askList := env.f.do(t, env.f.api(http.MethodPost, "/api/todos/ask", `{"view":"all","content":"List all tasks"}`)); askList.Code != http.StatusOK {
		t.Fatalf("POST /api/todos/ask = %d: %s", askList.Code, askList.Body.String())
	}
	otherCanvas := &agent.Canvas{Todos: env.todos, Chat: "other-chat"}
	if listRes := otherCanvas.Call("list_todos", `{"view":"all"}`); strings.Contains(listRes.Text, todoCanary) || strings.Contains(listRes.Text, "SecretList1118") {
		t.Fatalf("local todo leaked into other chat list_todos: %q", listRes.Text)
	}
}

func assertLocalSyncAndNoteClean(t *testing.T, env audit1118ServerEnv, todoCanary, noteCanary string) {
	t.Helper()
	syncRes := env.f.do(t, env.f.api(http.MethodGet, "/api/sync", ""))
	if syncRes.Code != http.StatusOK {
		t.Fatalf("GET /api/sync = %d: %s", syncRes.Code, syncRes.Body.String())
	}
	var pull syncpkg.PullResponse
	if err := json.Unmarshal(syncRes.Body.Bytes(), &pull); err != nil {
		t.Fatal(err)
	}
	for _, it := range pull.Todos {
		if strings.Contains(it.Title, todoCanary) {
			t.Fatalf("local todo leaked into GET /api/sync: %+v", it)
		}
	}
	for _, n := range pull.Notes {
		if n.Path == "LocalSummary1118" {
			t.Fatalf("local note leaked into GET /api/sync: %+v", n)
		}
	}
	if pg, err := env.f.notes.Page("SharedHub"); err != nil || pg.Text != "Clean shared note" {
		t.Fatalf("SharedHub modified from local turn: pg=%+v err=%v", pg, err)
	}
	if pg, err := env.f.notes.Page("LocalSummary1118"); err != nil || pg.Scope != notes.ScopeLocal {
		t.Fatalf("LocalSummary1118 must be local: pg=%+v err=%v", pg, err)
	}
	assertCanaryExcludedFromSearchAndKG(t, audit1043Env{f: env.f, ks: env.ks}, noteCanary)
}

func TestTodoAskSessionIDsAndGraphFiltering(t *testing.T) {
	var ledgerJSON string
	var gotSessions []string
	engSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/tona/v1/context/ledger" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, ledgerJSON)
			return
		}
		_, _ = io.ReadAll(r.Body)
		gotSessions = append(gotSessions, r.Header.Get("X-Tona-Session"))
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sseText("ok"))
	}))
	defer engSrv.Close()

	env := newAudit1118ServerEnv(t, engSrv.URL)

	// Seed shared note with a checkbox, ask about it, shift line numbers, ask again: session ID must be path-based and stable.
	if _, err := env.f.notes.Create("", "Roadmap", "# Roadmap\n\n- [ ] Ship v2 release\n"); err != nil {
		t.Fatal(err)
	}
	listed, err := env.todos.List("all", "")
	if err != nil || len(listed.Todos) != 1 {
		t.Fatalf("expected 1 note todo, got %+v err=%v", listed, err)
	}
	noteTodoID1 := listed.Todos[0].ID
	if r := env.f.do(t, env.f.api(http.MethodPost, "/api/todos/"+noteTodoID1+"/ask", `{"content":"Next step?"}`)); r.Code != http.StatusOK {
		t.Fatalf("ask note todo 1: %d %s", r.Code, r.Body.String())
	}

	pg, err := env.f.notes.Page("Roadmap")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := env.f.notes.Save("Roadmap", "# Roadmap\n\nIntro line\n\n- [ ] Ship v2 release\n", pg.Rev); err != nil {
		t.Fatal(err)
	}
	listed, err = env.todos.List("all", "")
	if err != nil || len(listed.Todos) != 1 {
		t.Fatalf("expected 1 shifted note todo, got %+v err=%v", listed, err)
	}
	noteTodoID2 := listed.Todos[0].ID
	if noteTodoID1 == noteTodoID2 {
		t.Fatalf("expected line shift to change note todo hash id, both %q", noteTodoID1)
	}
	if r := env.f.do(t, env.f.api(http.MethodPost, "/api/todos/"+noteTodoID2+"/ask", `{"content":"Still on track?"}`)); r.Code != http.StatusOK {
		t.Fatalf("ask note todo 2: %d %s", r.Code, r.Body.String())
	}

	wantNoteSess := todoAskSessionID(listed.Todos[0])
	wantPrefix := "tona-todos-" + agent.NotesSessionID("Roadmap") + "-"
	if !strings.HasPrefix(wantNoteSess, wantPrefix) {
		t.Fatalf("note todo session ID = %q, want prefix %q", wantNoteSess, wantPrefix)
	}
	if len(gotSessions) != 2 || gotSessions[0] != wantNoteSess || gotSessions[1] != wantNoteSess {
		t.Fatalf("note todo ask sessions = %v, want [%q %q]", gotSessions, wantNoteSess, wantNoteSess)
	}

	assertDistinctNoteTodoSessions(t, env)

	// Now verify collectLocalSessions blocks local note-todo, local doc-todo, and local manual-todo Lookback sessions.
	assertGraphFiltersLocalTodoSessions(t, env, &ledgerJSON, wantNoteSess)
}

func assertDistinctNoteTodoSessions(t *testing.T, env audit1118ServerEnv) {
	t.Helper()
	pg2, err := env.f.notes.Page("Roadmap")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := env.f.notes.Save("Roadmap", "# Roadmap\n\nIntro line\n\n- [ ] Ship v2 release\n- [ ] Publish changelog\n", pg2.Rev); err != nil {
		t.Fatal(err)
	}
	listed2, err := env.todos.List("all", "")
	if err != nil || len(listed2.Todos) != 2 {
		t.Fatalf("expected 2 note todos, got %+v err=%v", listed2, err)
	}
	if s1, s2 := todoAskSessionID(listed2.Todos[0]), todoAskSessionID(listed2.Todos[1]); s1 == s2 {
		t.Fatalf("distinct todos on same note page collided on session ID %q", s1)
	}
}

func assertGraphFiltersLocalTodoSessions(t *testing.T, env audit1118ServerEnv, ledgerJSON *string, sharedNoteTodoSess string) {
	t.Helper()
	if _, err := env.f.notes.Create("", "PrivateTasks", "- [ ] Private item\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := env.f.notes.SetScope("PrivateTasks", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	localDoc, err := env.docs.Ingest(context.Background(), "private-bill.txt", []byte("Invoice due 2026-06-01"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := env.docs.SetScope(localDoc.ID, documents.ScopeLocal, "chat-local"); err != nil {
		t.Fatal(err)
	}
	sharedDoc, err := env.docs.Ingest(context.Background(), "public-bill.txt", []byte("Public invoice due 2026-06-01"), nil)
	if err != nil {
		t.Fatal(err)
	}
	localTodo, err := env.todos.Create(todos.CreateInput{Title: "Private follow-up", Scope: todos.ScopeLocal, ScopeOwner: "chat-local"})
	if err != nil {
		t.Fatal(err)
	}
	sharedTodo, err := env.todos.Create(todos.CreateInput{Title: "Shared follow-up"})
	if err != nil {
		t.Fatal(err)
	}

	localNoteTodoSess := "tona-todos-" + agent.NotesSessionID("PrivateTasks")
	localNoteTodoScopedSess := localNoteTodoSess + "-deadbeef0102"
	localDocTodoSess := "tona-todos-doc:" + localDoc.ID
	localManualTodoSess := "tona-todos-" + localTodo.ID
	sharedDocTodoSess := "tona-todos-doc:" + sharedDoc.ID
	sharedManualTodoSess := "tona-todos-" + sharedTodo.ID

	payload := engine.LedgerResponse{
		LookbackEnabled: true,
		Sessions: []engine.LedgerSession{
			{SessionID: localNoteTodoSess, Entries: []engine.LedgerEntry{{ID: "L1", Kind: "fact", Status: "active", Scope: "general", Text: "Private note todo fact"}}},
			{SessionID: localNoteTodoScopedSess, Entries: []engine.LedgerEntry{{ID: "L1b", Kind: "fact", Status: "active", Scope: "general", Text: "Private per-todo note fact"}}},
			{SessionID: localDocTodoSess, Entries: []engine.LedgerEntry{{ID: "L2", Kind: "fact", Status: "active", Scope: "general", Text: "Private doc todo fact"}}},
			{SessionID: localManualTodoSess, Entries: []engine.LedgerEntry{{ID: "L3", Kind: "fact", Status: "active", Scope: "general", Text: "Private manual todo fact"}}},
			{SessionID: sharedNoteTodoSess, Entries: []engine.LedgerEntry{{ID: "S1", Kind: "fact", Status: "active", Scope: "general", Text: "Shared note todo fact"}}},
			{SessionID: sharedDocTodoSess, Entries: []engine.LedgerEntry{{ID: "S2", Kind: "fact", Status: "active", Scope: "general", Text: "Shared doc todo fact"}}},
			{SessionID: sharedManualTodoSess, Entries: []engine.LedgerEntry{{ID: "S3", Kind: "fact", Status: "active", Scope: "general", Text: "Shared manual todo fact"}}},
		},
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	*ledgerJSON = string(raw)

	res := env.f.do(t, env.f.api(http.MethodGet, "/api/knowledge/graph", ""))
	if res.Code != http.StatusOK {
		t.Fatalf("GET /api/knowledge/graph = %d: %s", res.Code, res.Body.String())
	}
	var graph KnowledgeGraph
	if err := json.Unmarshal(res.Body.Bytes(), &graph); err != nil {
		t.Fatal(err)
	}
	want := map[string]bool{
		sharedNoteTodoSess:   true,
		sharedDocTodoSess:    true,
		sharedManualTodoSess: true,
	}
	if len(graph.Sessions) != len(want) {
		t.Fatalf("graph sessions = %+v, want only %v", graph.Sessions, want)
	}
	for _, sess := range graph.Sessions {
		if !want[sess.SessionID] {
			t.Errorf("local todo Lookback session leaked into knowledge graph: %+v", sess)
		}
	}
	if graph.Stats.Entries != 3 {
		t.Fatalf("graph.Stats.Entries = %d, want 3", graph.Stats.Entries)
	}
}
