// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package todos

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

func seedEditedVirtualTodos(t *testing.T, st *Store, ns *notes.Store, ds *documents.Store) (noteID, docID, rawDocID string) {
	t.Helper()
	if _, err := ns.Create("", "SecretPlan", "# SecretPlan\n\n- [ ] Wire secret bonus 2026-04-20\n"); err != nil {
		t.Fatal(err)
	}
	doc, err := ds.Ingest(context.Background(), "secret-bill.txt", []byte(
		"Secret Tax Notice\nFrom: Tax Office\nDate: 2026-04-01\nDue by: 2026-04-20\nTotal: 999.00 EUR\n",
	), nil)
	if err != nil {
		t.Fatal(err)
	}
	listed, err := st.List("all", "")
	if err != nil {
		t.Fatal(err)
	}
	for _, item := range listed.Todos {
		switch item.SourceKind {
		case SourceNote:
			noteID = item.ID
		case SourceDoc:
			docID = item.ID
		}
	}
	if noteID == "" || docID == "" {
		t.Fatalf("missing virtual todos: note=%q doc=%q", noteID, docID)
	}
	prio := 3
	secretNote := "Confidential memo"
	if _, err := st.Update(noteID, UpdateInput{Priority: &prio, Notes: &secretNote}); err != nil {
		t.Fatal(err)
	}
	if _, err := st.Update(docID, UpdateInput{Priority: &prio, Notes: &secretNote}); err != nil {
		t.Fatal(err)
	}
	return noteID, docID, doc.ID
}

func assertSyncOpsRejectHidden(t *testing.T, st *Store, id string) {
	t.Helper()
	ts := "2026-04-15T12:00:00.000000000Z"
	prio := 4
	title := "Resurrected"
	if _, err := st.ApplySyncPatch(id, SyncTodoPayload{Priority: &prio}, ts); !errors.Is(err, ErrLocalHidden) {
		t.Fatalf("ApplySyncPatch(%s) = %v, want ErrLocalHidden", id, err)
	}
	if _, err := st.ApplySyncUpsert(id, SyncTodoPayload{Title: &title, Priority: &prio}, ts); !errors.Is(err, ErrLocalHidden) {
		t.Fatalf("ApplySyncUpsert(%s) = %v, want ErrLocalHidden", id, err)
	}
	if _, err := st.ApplySyncReorder(id, SyncReorderPayload{SortKey: "a5"}, ts); !errors.Is(err, ErrLocalHidden) {
		t.Fatalf("ApplySyncReorder(%s) = %v, want ErrLocalHidden", id, err)
	}
	if _, err := st.ApplySyncDelete(id, ts); !errors.Is(err, ErrLocalHidden) {
		t.Fatalf("ApplySyncDelete(%s) = %v, want ErrLocalHidden", id, err)
	}
}

func assertCleanTombstoneDelta(t *testing.T, delta []Todo, id string) {
	t.Helper()
	found := false
	for _, item := range delta {
		if item.ID != id {
			continue
		}
		found = true
		if item.DeletedAt == "" {
			t.Fatalf("local-backed virtual todo %s resurrected in sync delta: %+v", id, item)
		}
		if item.Title != "" || item.Notes != "" || item.Excerpt != "" || item.SourceRef != "" {
			t.Fatalf("local-backed virtual todo %s leaked fields in tombstone: %+v", id, item)
		}
	}
	if !found {
		t.Fatalf("expected clean tombstone for %s in delta: %+v", id, delta)
	}
}

func TestVirtualTodoLocalScopeBlocksSyncPushAndRebalance(t *testing.T) {
	st, ns, ds := openTestStore(t)
	noteID, docID, rawDocID := seedEditedVirtualTodos(t, st, ns, ds)

	_, cursor0, err := st.SyncTodosSince(0)
	if err != nil {
		t.Fatal(err)
	}

	// Switch backing note and document to local directly (bypassing HTTP PurgeVirtualSource)
	// to verify store-level defense in depth across sync push, sort-key rebalance, and delta pulls.
	if _, err := ns.SetScope("SecretPlan", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if _, err := ds.SetScope(rawDocID, documents.ScopeLocal, "chat-1"); err != nil {
		t.Fatal(err)
	}

	// Path A: sync push operations must reject hidden virtual override rows.
	assertSyncOpsRejectHidden(t, st, noteID)
	assertSyncOpsRejectHidden(t, st, docID)

	// Path B: sort-key rebalance must skip hidden virtual rows and never bump their sync_rev.
	var noteRevBefore, docRevBefore int64
	if err := st.db.QueryRow(`SELECT sync_rev FROM todos WHERE id = ?`, noteID).Scan(&noteRevBefore); err != nil {
		t.Fatal(err)
	}
	if err := st.db.QueryRow(`SELECT sync_rev FROM todos WHERE id = ?`, docID).Scan(&docRevBefore); err != nil {
		t.Fatal(err)
	}
	maxZ := strings.Repeat("z", 4096)
	mustCreateTodo(t, st, CreateInput{Title: "Anchor at ceiling", SortKey: maxZ})
	mustCreateTodo(t, st, CreateInput{Title: "Trigger rebalance"})

	var noteRevAfter, docRevAfter int64
	if err := st.db.QueryRow(`SELECT sync_rev FROM todos WHERE id = ?`, noteID).Scan(&noteRevAfter); err != nil {
		t.Fatal(err)
	}
	if err := st.db.QueryRow(`SELECT sync_rev FROM todos WHERE id = ?`, docID).Scan(&docRevAfter); err != nil {
		t.Fatal(err)
	}
	if noteRevAfter != noteRevBefore || docRevAfter != docRevBefore {
		t.Fatalf("rebalance bumped sync_rev on local-backed virtual rows: note %d->%d doc %d->%d",
			noteRevBefore, noteRevAfter, docRevBefore, docRevAfter)
	}

	delta, _, err := st.SyncTodosSince(cursor0)
	if err != nil {
		t.Fatal(err)
	}
	assertCleanTombstoneDelta(t, delta, noteID)
	assertCleanTombstoneDelta(t, delta, docID)
}

func TestPurgeVirtualSourceRemovesOverridesAndSubtree(t *testing.T) {
	st, ns, ds := openTestStore(t)
	if _, err := ns.Create("", "Private", "# Private\n- [ ] Parent secret\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := ns.Create("Private", "Child", "# Child\n- [ ] Child secret\n"); err != nil {
		t.Fatal(err)
	}
	doc, err := ds.Ingest(context.Background(), "invoice.txt", []byte("Invoice\nDue by: 2026-04-20\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	listed, err := st.List("all", "")
	if err != nil {
		t.Fatal(err)
	}
	prio := 2
	for _, item := range listed.Todos {
		if _, err := st.Update(item.ID, UpdateInput{Priority: &prio}); err != nil {
			t.Fatal(err)
		}
	}
	if err := st.PurgeVirtualSource(SourceNote, "Private"); err != nil {
		t.Fatal(err)
	}
	if err := st.PurgeVirtualSource(SourceDoc, doc.ID); err != nil {
		t.Fatal(err)
	}
	var remaining int
	if err := st.db.QueryRow(`SELECT COUNT(*) FROM todos`).Scan(&remaining); err != nil {
		t.Fatal(err)
	}
	if remaining != 0 {
		t.Fatalf("expected 0 override rows after PurgeVirtualSource, got %d", remaining)
	}
}

func TestRestoreValidationScopeAndMaxTodos(t *testing.T) {
	st, ns, ds := openTestStore(t)

	// Legitimate undo of deleted manual todo restores stored fields and ignores spoofed client fields.
	manual := mustCreateTodo(t, st, CreateInput{Title: "Original shared task", DueDate: "2026-04-20"})
	if err := st.Delete(manual.ID); err != nil {
		t.Fatal(err)
	}
	spoofed := manual
	spoofed.Title = "Spoofed title"
	spoofed.SourceKind = SourceNote
	spoofed.SourceRef = "Private#1"
	restored, err := st.Restore(spoofed)
	if err != nil {
		t.Fatalf("Restore deleted manual todo failed: %v", err)
	}
	if restored.Title != "Original shared task" || restored.SourceKind != SourceManual || restored.SourceRef != "" {
		t.Fatalf("Restore allowed client field spoofing: %+v", restored)
	}

	// Reject active (non-deleted) todo and unknown IDs.
	if _, err := st.Restore(restored); !errors.Is(err, ErrNotFound) {
		t.Fatalf("Restore active todo = %v, want ErrNotFound", err)
	}
	if _, err := st.Restore(Todo{ID: "t_does_not_exist", Title: "Injected"}); !errors.Is(err, ErrNotFound) {
		t.Fatalf("Restore unknown ID = %v, want ErrNotFound", err)
	}

	// Reject malformed input fields.
	for _, bad := range []Todo{
		{ID: ""},
		{ID: manual.ID, Title: strings.Repeat("x", MaxTitle+1)},
		{ID: manual.ID, DueDate: "2026-99-99"},
		{ID: manual.ID, ListName: strings.Repeat("l", MaxListName+1)},
		{ID: manual.ID, Subtasks: make([]Subtask, MaxSubtasks+1)},
		{ID: manual.ID, Scope: "invalid-scope"},
		{ID: manual.ID, SortKey: "!!!bad-key!!!"},
	} {
		if _, err := st.Restore(bad); !errors.Is(err, ErrInvalid) {
			t.Fatalf("Restore(%+v) = %v, want ErrInvalid", bad.ID, err)
		}
	}

	assertRestoreBlocksLocalAndEnforcesCap(t, st, ns, ds)
}

func assertRestoreBlocksLocalAndEnforcesCap(t *testing.T, st *Store, ns *notes.Store, ds *documents.Store) {
	t.Helper()
	// Local manual todo cannot be restored through shared Restore even if soft-deleted.
	localManual := mustCreateTodo(t, st, CreateInput{Title: "Local secret", Scope: ScopeLocal, ScopeOwner: "chat-1"})
	if _, err := st.db.Exec(`UPDATE todos SET deleted_at = '2026-04-15T10:00:00Z' WHERE id = ?`, localManual.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := st.Restore(Todo{ID: localManual.ID}); !errors.Is(err, ErrLocalHidden) {
		t.Fatalf("Restore local manual todo = %v, want ErrLocalHidden", err)
	}

	// Dismissed virtual note/doc todo succeeds while shared, fails once backing source becomes local.
	noteID, docID, rawDocID := seedEditedVirtualTodos(t, st, ns, ds)
	if err := st.Delete(noteID); err != nil {
		t.Fatal(err)
	}
	if _, err := st.Restore(Todo{ID: noteID}); err != nil {
		t.Fatalf("Restore dismissed shared note todo failed: %v", err)
	}
	if err := st.Delete(noteID); err != nil {
		t.Fatal(err)
	}
	if err := st.Delete(docID); err != nil {
		t.Fatal(err)
	}
	if _, err := ns.SetScope("SecretPlan", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if _, err := ds.SetScope(rawDocID, documents.ScopeLocal, "chat-1"); err != nil {
		t.Fatal(err)
	}
	if _, err := st.Restore(Todo{ID: noteID}); !errors.Is(err, ErrLocalHidden) {
		t.Fatalf("Restore local-backed note todo = %v, want ErrLocalHidden", err)
	}
	if _, err := st.Restore(Todo{ID: docID}); !errors.Is(err, ErrLocalHidden) {
		t.Fatalf("Restore local-backed doc todo = %v, want ErrLocalHidden", err)
	}

	// MaxTodos cap blocks restore when active count is already at limit.
	st.maxTodos = 2
	t1 := mustCreateTodo(t, st, CreateInput{Title: "Slot 1"})
	if err := st.Delete(t1.ID); err != nil {
		t.Fatal(err)
	}
	mustCreateTodo(t, st, CreateInput{Title: "Slot 2"})
	if _, err := st.Restore(Todo{ID: t1.ID}); !errors.Is(err, ErrTooMany) {
		t.Fatalf("Restore over MaxTodos = %v, want ErrTooMany", err)
	}
}
