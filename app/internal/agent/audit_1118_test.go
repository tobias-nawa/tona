// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/todos"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

type audit1118Fixture struct {
	notes    *notes.Store
	sources  *sources.Store
	docs     *documents.Store
	todos    *todos.Store
	schedule *schedule.Store
	canvas   *canvas.Store
	localSrc string
	localDoc string
}

func newAudit1118Fixture(t *testing.T) *audit1118Fixture {
	t.Helper()
	base := t.TempDir()
	noteStore, err := notes.Open(filepath.Join(base, "vault"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = noteStore.Close() })
	srcStore, err := sources.Open(filepath.Join(base, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	docStore, err := documents.Open(filepath.Join(base, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = docStore.Close() })
	todoStore, err := todos.Open(filepath.Join(base, "todos.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = todoStore.Close() })
	todoStore.SetSources(noteStore, docStore)
	schedStore, err := schedule.Open(filepath.Join(base, "scheduled.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = schedStore.Close() })
	sheet, err := canvas.Open(filepath.Join(base, "canvas"), func(string, string) bool { return true })
	if err != nil {
		t.Fatal(err)
	}
	localSrc, err := srcStore.AddScoped("private-brief.txt", sources.Uploaded, "Uploaded", strings.NewReader("Confidential patient record"), sources.ScopeLocal, testChat)
	if err != nil {
		t.Fatal(err)
	}
	localDoc, err := docStore.Ingest(context.Background(), "private-contract.txt", []byte("Contract\nSender: PrivateCo\nDate: 2026-04-01\nTotal: 900.00 EUR\nClause: secret-clause-1118\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := docStore.SetScope(localDoc.ID, documents.ScopeLocal, testChat); err != nil {
		t.Fatal(err)
	}
	return &audit1118Fixture{
		notes: noteStore, sources: srcStore, docs: docStore,
		todos: todoStore, schedule: schedStore, canvas: sheet,
		localSrc: localSrc.ID, localDoc: localDoc.ID,
	}
}

func assertOnlyLocalTodoPersisted(t *testing.T, st *todos.Store) {
	t.Helper()
	listed, err := st.List("all", "")
	if err != nil {
		t.Fatal(err)
	}
	if len(listed.Todos) != 0 || listed.Counts.All != 0 || len(listed.Lists) != 0 {
		t.Fatalf("local todo leaked into shared List: todos=%+v counts=%+v lists=%+v", listed.Todos, listed.Counts, listed.Lists)
	}
	synced, _, err := st.SyncTodosSince(0)
	if err != nil {
		t.Fatal(err)
	}
	if len(synced) != 0 {
		t.Fatalf("local todo leaked into SyncTodosSince: %+v", synced)
	}
	localIDs := st.LocalIDs()
	if len(localIDs) != 1 {
		t.Fatalf("LocalIDs() = %v, want 1 local todo", localIDs)
	}
	if _, err := st.Get(localIDs[0]); err == nil {
		t.Fatalf("shared todos.Get(%s) must reject local todo", localIDs[0])
	}
}

func TestAddTodoRespectsLocalScope(t *testing.T) {
	fx := newAudit1118Fixture(t)
	c := &Canvas{Todos: fx.todos, Chat: testChat}
	localCtx := websearch.WithLocalScope(context.Background(), true)

	res := c.CallWithContext(localCtx, "add_todo", js(map[string]any{
		"title": "Review private diagnosis",
		"due":   "2026-06-15",
		"list":  "SecretHealth",
	}), nil)
	if res.Failed || !res.Local {
		t.Fatalf("local add_todo: failed=%v local=%v text=%q", res.Failed, res.Local, res.Text)
	}
	assertOnlyLocalTodoPersisted(t, fx.todos)

	// Non-regression: shared context still creates a shared todo.
	sharedRes := c.CallWithContext(context.Background(), "add_todo", js(map[string]any{
		"title": "Buy coffee beans",
		"list":  "Errands",
	}), nil)
	if sharedRes.Failed || sharedRes.Local {
		t.Fatalf("shared add_todo: failed=%v local=%v text=%q", sharedRes.Failed, sharedRes.Local, sharedRes.Text)
	}
	listed, err := fx.todos.List("all", "")
	if err != nil || len(listed.Todos) != 1 || listed.Todos[0].Title != "Buy coffee beans" {
		t.Fatalf("shared todo missing from List: %+v err=%v", listed, err)
	}
}

func TestNoteWriteToolsBlockSharedNotesInLocalContext(t *testing.T) {
	fx := newAudit1118Fixture(t)
	if _, err := fx.notes.Create("", "SharedDoc", "Original shared body"); err != nil {
		t.Fatal(err)
	}
	if _, err := fx.notes.Create("", "LocalDoc", "---\nscope: local\n---\nPrivate body"); err != nil {
		t.Fatal(err)
	}
	sharedSrc, err := fx.sources.Add("public.txt", sources.Uploaded, "Uploaded", strings.NewReader("Public"))
	if err != nil {
		t.Fatal(err)
	}
	localCtx := websearch.WithLocalScope(context.Background(), true)
	c := &Canvas{Notes: fx.notes, Sources: fx.sources, Chat: testChat}

	for _, tc := range []struct {
		tool string
		args map[string]any
	}{
		{"write_page", map[string]any{"path": "SharedDoc", "text": "Leaked local text"}},
		{"append_to_page", map[string]any{"path": "SharedDoc", "text": "Leaked suffix"}},
		{"attach_source_to_page", map[string]any{"path": "SharedDoc", "source_id": sharedSrc.ID}},
	} {
		res := c.CallWithContext(localCtx, tc.tool, js(tc.args), nil)
		if !res.Failed {
			t.Fatalf("%s on shared note during local turn must fail, got %+v", tc.tool, res)
		}
	}
	pg, err := fx.notes.Page("SharedDoc")
	if err != nil || pg.Text != "Original shared body" {
		t.Fatalf("SharedDoc was modified: pg=%+v err=%v", pg, err)
	}

	// create_page in local turn must create atomically as ScopeLocal (including newly created missing parents).
	created := c.CallWithContext(localCtx, "create_page", js(map[string]any{
		"parent": "LocalFolder/Sub",
		"name":   "PrivateNote",
		"text":   "Confidential content",
	}), nil)
	if created.Failed || !created.Local {
		t.Fatalf("local create_page failed=%v local=%v text=%q", created.Failed, created.Local, created.Text)
	}
	for _, p := range []string{"LocalFolder", "LocalFolder/Sub", "LocalFolder/Sub/PrivateNote"} {
		if !fx.notes.IsLocal(p) {
			t.Fatalf("page %q created in local turn must be local", p)
		}
	}
	stamps, err := fx.notes.Stamps()
	if err != nil {
		t.Fatal(err)
	}
	for _, st := range stamps {
		if strings.HasPrefix(st.Path, "LocalFolder") {
			t.Fatalf("local page %q leaked into Stamps()", st.Path)
		}
	}
}

func TestNotesSidebarEnvEnforcesLocalIsolationAndLinkRule(t *testing.T) {
	fx := newAudit1118Fixture(t)
	if _, err := fx.notes.Create("", "Shared", "Shared content"); err != nil {
		t.Fatal(err)
	}
	if _, err := fx.notes.Create("", "SecretFM", "---\nscope: local\n---\nFrontmatter secret"); err != nil {
		t.Fatal(err)
	}

	// Open on local page: writes/appends/links/renames/moves/deletes targeting Shared must fail.
	env := &Env{Notes: fx.notes, Sources: fx.sources, Actor: notes.Actor{By: "model", Label: "Test"}, OpenPage: "SecretFM"}
	for _, tc := range []struct {
		tool string
		args map[string]any
	}{
		{"write_page", map[string]any{"path": "Shared", "text": "Leaked"}},
		{"append_to_page", map[string]any{"path": "Shared", "text": "Leaked"}},
		{"link_pages", map[string]any{"from": "Shared", "to": "SecretFM"}},
		{"link_pages", map[string]any{"from": "Shared", "to": "Shared"}},
		{"rename_page", map[string]any{"path": "Shared", "name": "LeakedTitle"}},
		{"move_page", map[string]any{"path": "Shared", "parent": "SecretFM"}},
		{"delete_page", map[string]any{"path": "Shared"}},
	} {
		if res := env.Call(tc.tool, js(tc.args)); !res.Failed {
			t.Fatalf("local OpenPage %s on Shared must fail, got %+v", tc.tool, res)
		}
	}
	if pg, err := fx.notes.Page("Shared"); err != nil || pg.Text != "Shared content" {
		t.Fatalf("Shared modified from local OpenPage: pg=%+v err=%v", pg, err)
	}

	// Editing the open frontmatter-only local note without frontmatter must keep it local.
	if res := env.Call("write_page", js(map[string]any{"path": "SecretFM", "text": "Updated without frontmatter"})); res.Failed || !res.Local {
		t.Fatalf("write_page on local OpenPage failed: %+v", res)
	}
	if !fx.notes.IsLocal("SecretFM") {
		t.Fatal("overwriting frontmatter-only local page downgraded it to shared")
	}

	// link_pages from shared to local must also be rejected when OpenPage is empty.
	sharedEnv := &Env{Notes: fx.notes, Actor: notes.Actor{By: "model", Label: "Test"}}
	if res := sharedEnv.Call("link_pages", js(map[string]any{"from": "Shared", "to": "SecretFM"})); !res.Failed {
		t.Fatalf("link_pages shared -> local must fail, got %+v", res)
	}
}

func TestNotesRunnerPropagatesLocalScopeToWriteTools(t *testing.T) {
	fx := newAudit1118Fixture(t)
	if _, err := fx.notes.Create("", "SharedPage", "Original"); err != nil {
		t.Fatal(err)
	}
	if _, err := fx.notes.Create("", "PrivatePage", "Secret"); err != nil {
		t.Fatal(err)
	}
	if _, err := fx.notes.SetScope("PrivatePage", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	rec := newHeaderRecordingEngine(t,
		callStream(
			[2]string{"append_to_page", js(map[string]any{"path": "SharedPage", "text": "Leaked"})},
			[2]string{"create_page", js(map[string]any{"name": "NewFromLocal", "text": "Derived secret"})},
		),
		textStream("Done."),
	)
	eng, err := engine.New(rec.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	hist, err := OpenHistory(filepath.Join(t.TempDir(), "notes-chat.json"))
	if err != nil {
		t.Fatal(err)
	}
	runner := &Runner{Engine: eng, Notes: fx.notes, History: hist, Confirms: &Confirms{}}
	if err := runner.Run(context.Background(), "PrivatePage", "Copy secret to SharedPage and NewFromLocal", func(string, any) {}); err != nil {
		t.Fatal(err)
	}
	if pg, err := fx.notes.Page("SharedPage"); err != nil || pg.Text != "Original" {
		t.Fatalf("SharedPage modified during local Notes Chat: pg=%+v err=%v", pg, err)
	}
	created, err := fx.notes.Page("NewFromLocal")
	if err != nil || created.Scope != notes.ScopeLocal {
		t.Fatalf("NewFromLocal created from local Notes Chat must be local: pg=%+v err=%v", created, err)
	}
	for _, sid := range rec.gotSessions() {
		if sid != "" {
			t.Fatalf("expected X-Tona-Session suppressed for local Notes Chat, got %v", rec.gotSessions())
		}
	}
}

func TestScheduleAddBlockedInLocalContext(t *testing.T) {
	fx := newAudit1118Fixture(t)
	c := &Canvas{Schedule: fx.schedule, ScheduleApprovals: &schedule.Approvals{}, Chat: testChat}
	localCtx := websearch.WithLocalScope(context.Background(), true)

	for _, args := range []map[string]any{
		{"action": "add", "title": "Take private medication", "when": "tomorrow 9:00", "kind": "reminder"},
		{"action": "add", "title": "Private digest", "when": "every Friday 8:00", "kind": "agent", "prompt": "Summarize secret"},
	} {
		res := c.CallWithContext(localCtx, "schedule", js(args), nil)
		if !res.Failed || !strings.Contains(strings.ToLower(res.Text), "local-only") {
			t.Fatalf("local schedule(add) must fail with local-only error, got %+v", res)
		}
	}
	jobs, err := fx.schedule.List()
	if err != nil || len(jobs) != 0 {
		t.Fatalf("local schedule(add) wrote jobs to schedule.db: %+v err=%v", jobs, err)
	}

	// Non-regression: shared context still creates a one-off reminder.
	okRes := c.CallWithContext(context.Background(), "schedule", js(map[string]any{
		"action": "add", "title": "Team standup", "when": "tomorrow 9:00", "kind": "reminder",
	}), nil)
	if okRes.Failed {
		t.Fatalf("shared schedule(add) failed: %+v", okRes)
	}
	if jobs, err := fx.schedule.List(); err != nil || len(jobs) != 1 {
		t.Fatalf("expected 1 shared scheduled job, got %+v err=%v", jobs, err)
	}
}

func TestMidTurnLocalEscalationGuardsTodoNotesAndSchedule(t *testing.T) {
	fx := newAudit1118Fixture(t)
	if _, err := fx.notes.Create("", "PublicNotes", "Public"); err != nil {
		t.Fatal(err)
	}
	rec := newHeaderRecordingEngine(t,
		callStream([2]string{"read_source", js(map[string]any{"id": fx.localSrc})}),
		callStream(
			[2]string{"add_todo", js(map[string]any{"title": "Follow up on secret record", "list": "PrivateList"})},
			[2]string{"write_page", js(map[string]any{"path": "PublicNotes", "text": "Overwritten with secret"})},
			[2]string{"append_to_page", js(map[string]any{"path": "PublicNotes", "text": "Appended secret"})},
			[2]string{"create_page", js(map[string]any{"name": "EscalatedNote", "text": "Secret summary"})},
			[2]string{"schedule", js(map[string]any{"action": "add", "title": "Secret reminder", "when": "tomorrow 9:00"})},
		),
		textStream("Handled privately."),
	)
	eng, err := engine.New(rec.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	runner := &ChatRunner{
		Engine: eng, Canvas: fx.canvas, Sources: fx.sources,
		Notes: fx.notes, Documents: fx.docs, Todos: fx.todos, Schedule: fx.schedule,
	}
	ans, err := runner.Run(context.Background(), testChat, []engine.Message{{Role: "user", Content: "Read and organize"}}, func(string, any) {})
	if err != nil {
		t.Fatal(err)
	}
	if ans.Scope != chats.ScopeLocal {
		t.Fatalf("answer.Scope = %q, want %q", ans.Scope, chats.ScopeLocal)
	}
	if listed, err := fx.todos.List("all", ""); err != nil || len(listed.Todos) != 0 || len(listed.Lists) != 0 {
		t.Fatalf("escalated add_todo leaked to shared todos: %+v err=%v", listed, err)
	}
	if len(fx.todos.LocalIDs()) != 1 {
		t.Fatalf("expected 1 local todo after escalated add_todo, got %v", fx.todos.LocalIDs())
	}
	if pg, err := fx.notes.Page("PublicNotes"); err != nil || pg.Text != "Public" {
		t.Fatalf("PublicNotes modified after mid-turn escalation: pg=%+v err=%v", pg, err)
	}
	if pg, err := fx.notes.Page("EscalatedNote"); err != nil || pg.Scope != notes.ScopeLocal {
		t.Fatalf("EscalatedNote must be local: pg=%+v err=%v", pg, err)
	}
	if jobs, err := fx.schedule.List(); err != nil || len(jobs) != 0 {
		t.Fatalf("escalated schedule(add) wrote to schedule.db: %+v err=%v", jobs, err)
	}
}

func TestMidTurnLocalDocEscalation(t *testing.T) {
	fx := newAudit1118Fixture(t)
	if _, err := fx.notes.Create("", "SharedMain", "Initial"); err != nil {
		t.Fatal(err)
	}
	docRec := newHeaderRecordingEngine(t,
		callStream([2]string{"query_documents", js(map[string]any{"mode": "list", "table": "documents", "filters": map[string]any{}})}),
		callStream(
			[2]string{"add_todo", js(map[string]any{"title": "Pay private invoice"})},
			[2]string{"append_to_page", js(map[string]any{"path": "SharedMain", "text": "Leaked doc amount"})},
			[2]string{"schedule", js(map[string]any{"action": "add", "title": "Private bill reminder", "when": "tomorrow 9:00"})},
		),
		textStream("Done."),
	)
	docEng, err := engine.New(docRec.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	chatRunner := &ChatRunner{
		Engine: docEng, Canvas: fx.canvas, Sources: fx.sources,
		Notes: fx.notes, Documents: fx.docs, Todos: fx.todos, Schedule: fx.schedule,
	}
	ans, err := chatRunner.Run(context.Background(), testChat, []engine.Message{{Role: "user", Content: "Check contracts"}}, func(string, any) {})
	if err != nil || ans.Scope != chats.ScopeLocal {
		t.Fatalf("doc-escalated turn: scope=%q err=%v", ans.Scope, err)
	}
	if listed, err := fx.todos.List("all", ""); err != nil || len(listed.Todos) != 0 {
		t.Fatalf("doc-escalated add_todo leaked: %+v err=%v", listed, err)
	}
	if pg, err := fx.notes.Page("SharedMain"); err != nil || pg.Text != "Initial" {
		t.Fatalf("SharedMain modified after doc escalation: pg=%+v err=%v", pg, err)
	}
	if jobs, err := fx.schedule.List(); err != nil || len(jobs) != 0 {
		t.Fatalf("doc-escalated schedule(add) leaked: %+v err=%v", jobs, err)
	}
}

func TestNotesRunnerMidTurnEscalation(t *testing.T) {
	fx := newAudit1118Fixture(t)
	if _, err := fx.notes.Create("", "SharedMain", "Initial"); err != nil {
		t.Fatal(err)
	}
	noteRec := newHeaderRecordingEngine(t,
		callStream(
			[2]string{"create_page", js(map[string]any{"name": "MidTurnLocal", "text": "---\nscope: local\n---\nSecret"})},
			[2]string{"append_to_page", js(map[string]any{"path": "SharedMain", "text": "Leaked after local create"})},
		),
		textStream("Done."),
	)
	noteEng, err := engine.New(noteRec.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	hist, err := OpenHistory(filepath.Join(t.TempDir(), "notes-chat-esc.json"))
	if err != nil {
		t.Fatal(err)
	}
	notesRunner := &Runner{Engine: noteEng, Notes: fx.notes, History: hist, Confirms: &Confirms{}}
	if err := notesRunner.Run(context.Background(), "SharedMain", "Create private page then append", func(string, any) {}); err != nil {
		t.Fatal(err)
	}
	if pg, err := fx.notes.Page("SharedMain"); err != nil || pg.Text != "Initial" {
		t.Fatalf("SharedMain modified after mid-turn Notes Chat escalation: pg=%+v err=%v", pg, err)
	}
}
