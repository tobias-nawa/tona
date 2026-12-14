// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/todos"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

func setupTodoToolsFixture(t *testing.T) (*Canvas, *todos.Store, *notes.Store, todos.Todo, todos.Todo) {
	t.Helper()
	dir := t.TempDir()
	ns, err := notes.Open(filepath.Join(dir, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ns.Close() })
	if _, err := ns.Create("", "Sprint", "# Sprint\n\n- [ ] Ship release\n"); err != nil {
		t.Fatal(err)
	}
	ts, err := todos.Open(filepath.Join(dir, "todos.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ts.Close() })
	ts.SetSources(ns, nil)

	manual, err := ts.Create(todos.CreateInput{Raw: "File quarterly taxes"})
	if err != nil {
		t.Fatal(err)
	}
	listed, err := ts.List("all", "")
	if err != nil {
		t.Fatal(err)
	}
	var noteTodo todos.Todo
	for _, item := range listed.Todos {
		if item.SourceKind == todos.SourceNote && item.Title == "Ship release" {
			noteTodo = item
			break
		}
	}
	if noteTodo.ID == "" {
		t.Fatalf("expected note-backed todo in List, got %+v", listed.Todos)
	}
	return &Canvas{Todos: ts, Notes: ns, Chat: testChat}, ts, ns, manual, noteTodo
}

func TestCompleteTodoBlockedInLocalScope(t *testing.T) {
	c, ts, ns, manual, noteTodo := setupTodoToolsFixture(t)
	localCtx := websearch.WithLocalScope(context.Background(), true)

	blockedCalls := []map[string]any{
		{"id": manual.ID, "done": true},
		{"title": manual.Title, "done": true},
		{"id": noteTodo.ID, "done": true},
		{"title": noteTodo.Title, "done": true},
	}
	for _, args := range blockedCalls {
		res := c.CallWithContext(localCtx, "complete_todo", js(args), nil)
		if !res.Failed {
			t.Fatalf("complete_todo(%v) in local scope succeeded: %+v", args, res)
		}
		if !strings.Contains(strings.ToLower(res.Text), "local-only") {
			t.Fatalf("complete_todo(%v) missing local-scope error text: %q", args, res.Text)
		}
	}

	gotManual, err := ts.Get(manual.ID)
	if err != nil || gotManual.Done {
		t.Fatalf("manual todo changed under local scope: todo=%+v err=%v", gotManual, err)
	}
	pg, err := ns.Page("Sprint")
	if err != nil || !strings.Contains(pg.Text, "- [ ] Ship release") {
		t.Fatalf("shared note checkbox mutated under local scope: pg=%+v err=%v", pg, err)
	}

	// Non-regression: shared context can still complete both manual and note-backed todos.
	okManual := c.CallWithContext(context.Background(), "complete_todo", js(map[string]any{"id": manual.ID, "done": true}), nil)
	if okManual.Failed {
		t.Fatalf("shared complete_todo(manual) failed: %+v", okManual)
	}
	if got, err := ts.Get(manual.ID); err != nil || !got.Done {
		t.Fatalf("manual todo not completed in shared scope: todo=%+v err=%v", got, err)
	}
	okNote := c.CallWithContext(context.Background(), "complete_todo", js(map[string]any{"id": noteTodo.ID, "done": true}), nil)
	if okNote.Failed {
		t.Fatalf("shared complete_todo(note) failed: %+v", okNote)
	}
	pg, err = ns.Page("Sprint")
	if err != nil || !strings.Contains(pg.Text, "- [x] Ship release") {
		t.Fatalf("shared note checkbox not updated in shared scope: pg=%+v err=%v", pg, err)
	}
}
