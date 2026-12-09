// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package todos

import (
	"context"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

func fixedNow() time.Time {
	return time.Date(2026, 4, 15, 10, 0, 0, 0, time.UTC)
}

func openTestStore(t *testing.T) (*Store, *notes.Store, *documents.Store) {
	t.Helper()
	dir := t.TempDir()
	st, err := Open(filepath.Join(dir, "todos.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	st.SetNow(fixedNow)

	ns, err := notes.Open(filepath.Join(dir, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ns.Close() })

	ds, err := documents.Open(filepath.Join(dir, "documents"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ds.Close() })

	st.SetSources(ns, ds)
	return st, ns, ds
}

func TestParseQuickAdd(t *testing.T) {
	now := fixedNow()
	lists := []string{"Personal", "Customers", "Finance"}

	cases := []struct {
		raw        string
		wantTitle  string
		wantDate   string
		wantBucket string
		wantList   string
	}{
		{"Call tax advisor tomorrow #Personal", "Call tax advisor", "2026-04-16", BucketTomorrow, "Personal"},
		{"Steuerberater anrufen morgen #fin", "Steuerberater anrufen", "2026-04-16", BucketTomorrow, "Finance"},
		{"Send report heute #Cust", "Send report", "2026-04-15", BucketToday, "Customers"},
		{"Quarterly review 2026-04-22 #NewList", "Quarterly review", "2026-04-22", BucketWeek, "NewList"},
		{"Plan offsite naechste woche", "Plan offsite", "2026-04-22", BucketWeek, ""},
		{"Clean desk", "Clean desk", "", BucketNone, ""},
	}
	for _, tc := range cases {
		got := ParseQuickAdd(tc.raw, now, lists)
		if got.Title != tc.wantTitle || got.DueDate != tc.wantDate || got.DueBucket != tc.wantBucket || got.ListName != tc.wantList {
			t.Errorf("ParseQuickAdd(%q) = %+v, want title=%q date=%q bucket=%q list=%q",
				tc.raw, got, tc.wantTitle, tc.wantDate, tc.wantBucket, tc.wantList)
		}
	}
}

func assertNoteTodoMeta(t *testing.T, nt Todo) {
	t.Helper()
	if nt.SourceKind != SourceNote || nt.SourceRef != "Clients/Sonnenberg#5" || nt.SourceLabel != "Note · Sonnenberg" {
		t.Fatalf("unexpected note todo metadata: %+v", nt)
	}
	if nt.DueBucket != BucketToday || nt.ListName != "Clients" {
		t.Fatalf("unexpected bucket/list: %+v", nt)
	}
	if !strings.Contains(nt.Excerpt, "Budget approved") {
		t.Fatalf("expected paragraph excerpt, got %q", nt.Excerpt)
	}
}

func TestNoteCheckboxAggregationAndTwoWaySync(t *testing.T) {
	st, ns, _ := openTestStore(t)

	md := "# Sonnenberg Metallbau\n\nBudget approved.\n\n- [ ] Confirm handover slot (2026-04-15)\n- [x] Send kickoff note\n\n```\n- [ ] Ignore code block item\n```\n"
	if _, err := ns.Create("", "Clients", "# Clients\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := ns.Create("Clients", "Sonnenberg", md); err != nil {
		t.Fatal(err)
	}

	resp, err := st.List("all", "")
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Todos) != 1 {
		t.Fatalf("got %d open note todos, want 1 (%+v)", len(resp.Todos), resp.Todos)
	}
	nt := resp.Todos[0]
	assertNoteTodoMeta(t, nt)

	// Toggle done -> must update Markdown "- [ ]" to "- [x]" in the originating note.
	updated, err := st.Toggle(nt.ID)
	if err != nil || !updated.Done {
		t.Fatalf("expected toggled todo to be done: err=%v todo=%+v", err, updated)
	}
	pg, _ := ns.Page("Clients/Sonnenberg")
	if !strings.Contains(pg.Text, "- [x] Confirm handover slot (2026-04-15)") {
		t.Fatalf("note markdown not updated on toggle:\n%s", pg.Text)
	}
	if _, err := ns.Undo(); err != nil {
		t.Fatalf("note undo after todo sync failed: %v", err)
	}
	pgAfterUndo, _ := ns.Page("Clients/Sonnenberg")
	if !strings.Contains(pgAfterUndo.Text, "- [ ] Confirm handover slot (2026-04-15)") {
		t.Fatalf("note undo did not revert checkbox:\n%s", pgAfterUndo.Text)
	}
}

func TestDocumentDeadlineAggregationAndNonMutatingDone(t *testing.T) {
	st, _, ds := openTestStore(t)

	doc, err := ds.Ingest(context.Background(), "aws-invoice.txt", []byte(
		"AWS Europe Invoice\nFrom: AWS Europe\nDate: 2026-04-01\nTotal: 148.20 EUR\nDue by: 2026-04-15\n",
	), nil)
	if err != nil {
		t.Fatal(err)
	}
	beforeRev := doc.Version

	resp, err := st.List("today", "")
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Todos) != 1 {
		t.Fatalf("expected 1 document deadline today, got %d (%+v)", len(resp.Todos), resp.Todos)
	}
	dt := resp.Todos[0]
	if dt.SourceKind != SourceDoc || dt.SourceRef != doc.ID || dt.DueDate != "2026-04-15" {
		t.Fatalf("unexpected doc todo: %+v", dt)
	}

	// Mark done: moves to Completed without mutating the document record.
	if _, err := st.Toggle(dt.ID); err != nil {
		t.Fatal(err)
	}
	comp, err := st.List("completed", "")
	if err != nil {
		t.Fatal(err)
	}
	if len(comp.Todos) != 1 || comp.Todos[0].ID != dt.ID {
		t.Fatalf("expected doc todo in completed, got %+v", comp.Todos)
	}
	afterDoc, err := ds.Get(doc.ID)
	if err != nil {
		t.Fatal(err)
	}
	if afterDoc.Version != beforeRev {
		t.Fatalf("document was mutated: version %d -> %d", beforeRev, afterDoc.Version)
	}
}

func TestScopeLocalIsolation(t *testing.T) {
	st, ns, ds := openTestStore(t)

	// 1. Local note via sidecar + nested child of local parent + YAML frontmatter local note.
	if _, err := ns.Create("", "Private", "# Private\n\n- [ ] Secret sidecar task\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := ns.SetScope("Private", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if _, err := ns.Create("Private", "Child", "- [ ] Secret child task\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := ns.Create("", "FrontmatterLocal", "---\nscope: local\n---\n\n- [ ] Secret frontmatter task\n"); err != nil {
		t.Fatal(err)
	}

	// 2. Local document with deadline.
	doc, err := ds.Ingest(context.Background(), "private-tax.txt", []byte(
		"Private Tax Notice\nDate: 2026-04-01\nDue by: 2026-04-15\n",
	), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ds.SetScope(doc.ID, documents.ScopeLocal, "chat1"); err != nil {
		t.Fatal(err)
	}

	// 3. Local manual todo.
	if _, err := st.Create(CreateInput{Title: "Secret manual todo", Scope: ScopeLocal, ScopeOwner: "chat1"}); err != nil {
		t.Fatal(err)
	}

	// 4. One shared manual todo as control.
	shared, err := st.Create(CreateInput{Title: "Visible shared todo", DueBucket: BucketToday})
	if err != nil {
		t.Fatal(err)
	}

	resp, err := st.List("all", "")
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Todos) != 1 || resp.Todos[0].ID != shared.ID {
		t.Fatalf("scope=local leaked into shared todos: %+v", resp.Todos)
	}
}

func TestPlanMyDayProposeApplyAndUndo(t *testing.T) {
	st, _, _ := openTestStore(t)

	t1, _ := st.Create(CreateInput{Title: "Overdue item", DueDate: "2026-04-14", ListName: "Work"})
	t2, _ := st.Create(CreateInput{Title: "Future finance task", DueDate: "2026-04-20", ListName: "Finance"})
	t3, _ := st.Create(CreateInput{Title: "Unscheduled cleanup", ListName: "Personal"})

	// Deterministic offline fallback (nil engine).
	prop, err := st.ProposePlan(context.Background(), nil, "focus on finance", nil)
	if err != nil {
		t.Fatal(err)
	}
	if !prop.Fallback || len(prop.FocusIDs) == 0 {
		t.Fatalf("expected deterministic fallback proposal, got %+v", prop)
	}

	// Model-backed JSON proposal.
	mockEng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"{\"focus_ids\":[\"` + t1.ID + `\",\"` + t2.ID + `\",\"hallucinated\"],\"defer_ids\":[\"` + t3.ID + `\"],\"note\":\"Focus on overdue and finance.\"}"}}]}`))
	}))
	defer mockEng.Close()
	cli, err := engine.New(mockEng.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	modelProp, err := st.ProposePlan(context.Background(), cli, "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if modelProp.Fallback || len(modelProp.FocusIDs) != 2 || len(modelProp.DeferIDs) != 1 {
		t.Fatalf("unexpected model proposal: %+v", modelProp)
	}

	// Apply and undo.
	applied, err := st.ApplyPlan(modelProp.FocusIDs, modelProp.DeferIDs)
	if err != nil {
		t.Fatal(err)
	}
	if applied.Updated != 2 { // t1 stays overdue, t2 -> today, t3 -> tomorrow
		t.Fatalf("expected 2 updated todos, got %+v", applied)
	}
	got2, _ := st.Get(t2.ID)
	got3, _ := st.Get(t3.ID)
	if got2.DueBucket != BucketToday || got3.DueBucket != BucketTomorrow {
		t.Fatalf("apply dates wrong: t2=%s t3=%s", got2.DueBucket, got3.DueBucket)
	}
	if _, err := st.RestoreDueDates(applied.Previous); err != nil {
		t.Fatal(err)
	}
	restored2, _ := st.Get(t2.ID)
	if restored2.DueDate != "2026-04-20" {
		t.Fatalf("undo did not restore t2 due date: got %q", restored2.DueDate)
	}
}
