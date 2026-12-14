// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package todos

import (
	"errors"
	"testing"
)

func loadRawTodoRow(t *testing.T, st *Store, id string) storedRow {
	t.Helper()
	row, exists, err := st.loadStoredByIDLocked(id, fixedNow())
	if err != nil {
		t.Fatalf("loadStoredByIDLocked(%s): %v", id, err)
	}
	if !exists {
		t.Fatalf("expected stored row %s to exist", id)
	}
	return row
}

func assertStoredRowUnchanged(t *testing.T, label string, before, after storedRow) {
	t.Helper()
	if after.dismissed != before.dismissed ||
		after.todo.Title != before.todo.Title ||
		after.todo.Notes != before.todo.Notes ||
		after.todo.Scope != before.todo.Scope ||
		after.todo.ScopeOwner != before.todo.ScopeOwner ||
		after.todo.DeletedAt != before.todo.DeletedAt ||
		after.todo.SyncRev != before.todo.SyncRev {
		t.Fatalf("%s mutated on Create collision: before=%+v after=%+v", label, before, after)
	}
}

func TestCreateRejectsCollidingIDWithoutMutatingExistingRows(t *testing.T) {
	st, _, _ := openTestStore(t)

	sharedID := "0194f0a0-7c1b-7000-8000-000000001001"
	localID := "0194f0a0-7c1b-7000-8000-000000001002"
	tombID := "0194f0a0-7c1b-7000-8000-000000001003"
	dismissID := "0194f0a0-7c1b-7000-8000-000000001004"

	mustCreateTodo(t, st, CreateInput{ID: sharedID, Title: "Original shared", Notes: "keep"})
	mustCreateTodo(t, st, CreateInput{ID: localID, Title: "Original local secret", Scope: ScopeLocal, ScopeOwner: "chat-7"})
	mustCreateTodo(t, st, CreateInput{ID: tombID, Title: "Original tombstoned"})
	if err := st.Delete(tombID); err != nil {
		t.Fatal(err)
	}
	mustCreateTodo(t, st, CreateInput{ID: dismissID, Title: "Original dismissed"})
	if _, err := st.db.Exec(`UPDATE todos SET dismissed = 1 WHERE id = ?`, dismissID); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		label string
		id    string
	}{
		{"shared row", sharedID},
		{"local row", localID},
		{"tombstone row", tombID},
		{"dismissed row", dismissID},
	}
	for _, tc := range cases {
		before := loadRawTodoRow(t, st, tc.id)
		_, err := st.Create(CreateInput{
			ID:    tc.id,
			Title: "Overwritten title",
			Notes: "attacker notes",
			Scope: ScopeShared,
		})
		if !errors.Is(err, ErrExists) {
			t.Fatalf("Create colliding with %s = %v, want ErrExists", tc.label, err)
		}
		after := loadRawTodoRow(t, st, tc.id)
		assertStoredRowUnchanged(t, tc.label, before, after)
	}

	listed, err := st.List("all", "")
	if err != nil {
		t.Fatal(err)
	}
	if len(listed.Todos) != 1 || listed.Todos[0].ID != sharedID {
		t.Fatalf("unexpected visible todos after collision attempts: %+v", listed.Todos)
	}
}

func countAllTodoRows(t *testing.T, st *Store) int {
	t.Helper()
	var n int
	if err := st.db.QueryRow(`SELECT COUNT(*) FROM todos`).Scan(&n); err != nil {
		t.Fatal(err)
	}
	return n
}

func TestBuildNewTodoRejectsInvalidSourceKind(t *testing.T) {
	st, _, _ := openTestStore(t)

	// Allowed source kinds succeed on Create and ApplySyncUpsert.
	tEmpty := mustCreateTodo(t, st, CreateInput{Title: "Default kind"})
	if tEmpty.SourceKind != SourceManual {
		t.Fatalf("empty source_kind normalized to %q, want %q", tEmpty.SourceKind, SourceManual)
	}
	tManual := mustCreateTodo(t, st, CreateInput{Title: "Explicit manual", SourceKind: SourceManual})
	if tManual.SourceKind != SourceManual {
		t.Fatalf("manual source_kind = %q, want %q", tManual.SourceKind, SourceManual)
	}
	tAI := mustCreateTodo(t, st, CreateInput{Title: "AI captured", SourceKind: SourceAI})
	if tAI.SourceKind != SourceAI {
		t.Fatalf("ai source_kind = %q, want %q", tAI.SourceKind, SourceAI)
	}

	ts := "2026-04-15T11:00:00.000000000Z"
	for i, kind := range []string{"", SourceManual, SourceAI} {
		title := "Sync valid"
		k := kind
		id := "0194f0a0-7c1b-7000-8000-00000000200" + string(rune('1'+i))
		got, err := st.ApplySyncUpsert(id, SyncTodoPayload{Title: &title, SourceKind: &k}, ts)
		if err != nil {
			t.Fatalf("ApplySyncUpsert(source_kind=%q) failed: %v", kind, err)
		}
		want := kind
		if want == "" {
			want = SourceManual
		}
		if got.SourceKind != want {
			t.Fatalf("ApplySyncUpsert(source_kind=%q) got %q, want %q", kind, got.SourceKind, want)
		}
	}

	beforeCount := countAllTodoRows(t, st)
	for i, bad := range []string{SourceNote, SourceDoc, "bogus", "NOTE"} {
		if _, err := st.Create(CreateInput{Title: "Ghost", SourceKind: bad}); !errors.Is(err, ErrInvalid) {
			t.Fatalf("Create(source_kind=%q) = %v, want ErrInvalid", bad, err)
		}
		title := "Sync ghost"
		k := bad
		id := "0194f0a0-7c1b-7000-8000-00000000300" + string(rune('1'+i))
		if _, err := st.ApplySyncUpsert(id, SyncTodoPayload{Title: &title, SourceKind: &k}, ts); !errors.Is(err, ErrInvalid) {
			t.Fatalf("ApplySyncUpsert(source_kind=%q) = %v, want ErrInvalid", bad, err)
		}
	}
	if afterCount := countAllTodoRows(t, st); afterCount != beforeCount {
		t.Fatalf("invalid source_kind inserted ghost rows: %d -> %d", beforeCount, afterCount)
	}
}

func TestSyncUpsertEnforcesMaxTodosOnCreateAndRevive(t *testing.T) {
	st, _, _ := openTestStore(t)
	st.SetMaxTodos(2)

	id1 := "0194f0a0-7c1b-7000-8000-000000004001"
	id2 := "0194f0a0-7c1b-7000-8000-000000004002"
	id3 := "0194f0a0-7c1b-7000-8000-000000004003"

	t1Title, t2Title, t3Title := "Slot 1", "Slot 2", "Overflow"
	ts1 := "2026-04-15T10:00:00.000000000Z"
	mustSyncUpsert(t, st, id1, SyncTodoPayload{Title: &t1Title}, ts1)
	mustSyncUpsert(t, st, id2, SyncTodoPayload{Title: &t2Title}, ts1)

	// New creation via todo.upsert fails at quota.
	if _, err := st.ApplySyncUpsert(id3, SyncTodoPayload{Title: &t3Title}, ts1); !errors.Is(err, ErrTooMany) {
		t.Fatalf("ApplySyncUpsert new over quota = %v, want ErrTooMany", err)
	}

	// Updating an already-active todo at quota still succeeds.
	updatedTitle := "Slot 1 edited"
	ts2 := "2026-04-15T10:01:00.000000000Z"
	mustSyncUpsert(t, st, id1, SyncTodoPayload{Title: &updatedTitle}, ts2)

	// Delete id1 and fill its slot with id3 so active count is back at quota (2).
	if err := st.Delete(id1); err != nil {
		t.Fatal(err)
	}
	mustSyncUpsert(t, st, id3, SyncTodoPayload{Title: &t3Title}, ts2)
	assertSyncReviveQuota(t, st, id1, id2)
}

func mustSyncUpsert(t *testing.T, st *Store, id string, p SyncTodoPayload, ts string) Todo {
	t.Helper()
	got, err := st.ApplySyncUpsert(id, p, ts)
	if err != nil {
		t.Fatalf("ApplySyncUpsert(%s): %v", id, err)
	}
	return got
}

func assertSyncReviveQuota(t *testing.T, st *Store, deletedID, activeID string) {
	t.Helper()
	dismissedID := "0194f0a0-7c1b-7000-8000-000000004004"
	reviveTitle := "Revived slot 1"
	ts3 := "2026-04-15T10:05:00.000000000Z"

	if _, err := st.ApplySyncUpsert(deletedID, SyncTodoPayload{Title: &reviveTitle}, ts3); !errors.Is(err, ErrTooMany) {
		t.Fatalf("ApplySyncUpsert revive deleted over quota = %v, want ErrTooMany", err)
	}
	if row := loadRawTodoRow(t, st, deletedID); row.todo.DeletedAt == "" {
		t.Fatalf("deleted row %s was unexpectedly revived over quota", deletedID)
	}

	if _, err := st.db.Exec(
		`INSERT INTO todos (id, title, due_date, due_bucket, list_name, priority, notes, done, subtasks_json,
		source_kind, source_ref, source_label, excerpt, scope, scope_owner, dismissed, sort_key, field_clocks_json,
		deleted_at, sync_rev, created_at, updated_at)
		VALUES (?, 'Dismissed', '', 'none', '', 0, '', 0, '[]', 'manual', '', '', '', 'shared', '', 1, 'a0', '{}', '', 1, '2026-04-15T09:00:00Z', '2026-04-15T09:00:00Z')`,
		dismissedID,
	); err != nil {
		t.Fatal(err)
	}
	if _, err := st.ApplySyncUpsert(dismissedID, SyncTodoPayload{Title: &reviveTitle}, ts3); !errors.Is(err, ErrTooMany) {
		t.Fatalf("ApplySyncUpsert revive dismissed over quota = %v, want ErrTooMany", err)
	}
	if row := loadRawTodoRow(t, st, dismissedID); !row.dismissed {
		t.Fatalf("dismissed row %s was unexpectedly revived over quota", dismissedID)
	}

	if err := st.Delete(activeID); err != nil {
		t.Fatal(err)
	}
	revived := mustSyncUpsert(t, st, deletedID, SyncTodoPayload{Title: &reviveTitle}, ts3)
	if revived.DeletedAt != "" || revived.Title != reviveTitle {
		t.Fatalf("revived todo mismatch: %+v", revived)
	}
}
