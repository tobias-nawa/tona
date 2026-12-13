// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package todos

import (
	"database/sql"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
)

func TestTodosV1ToV2MigrationBackupAndBackfill(t *testing.T) {
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "todos.db")
	seedV1Database(t, dbPath)

	st, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open v1 db failed: %v", err)
	}
	defer st.Close()
	st.SetNow(fixedNow)

	assertSchemaVersionAndBackup(t, st, dbPath)
	assertBackfilledLegacyRows(t, st)
}

func assertSchemaVersionAndBackup(t *testing.T, st *Store, dbPath string) {
	t.Helper()
	var version int
	if err := st.db.QueryRow(`PRAGMA user_version`).Scan(&version); err != nil {
		t.Fatal(err)
	}
	if version != 2 {
		t.Fatalf("PRAGMA user_version = %d, want 2", version)
	}
	backups, err := filepath.Glob(dbPath + ".pre-migrate-v1-*.bak")
	if err != nil || len(backups) != 1 {
		t.Fatalf("expected 1 pre-migrate backup file, got %v (err=%v)", backups, err)
	}
	if info, err := os.Stat(backups[0]); err != nil || info.Size() == 0 {
		t.Fatalf("pre-migrate backup invalid: err=%v info=%v", err, info)
	}
}

func assertBackfilledLegacyRows(t *testing.T, st *Store) {
	t.Helper()
	resp, err := st.List("all", "")
	if err != nil {
		t.Fatal(err)
	}
	wantTitles := []string{"First legacy task", "Second legacy task", "Third legacy task"}
	if len(resp.Todos) != len(wantTitles) {
		t.Fatalf("expected %d migrated todos, got %d", len(wantTitles), len(resp.Todos))
	}
	for i, item := range resp.Todos {
		if item.Title != wantTitles[i] || !syncpkg.Valid(item.SortKey) || item.SyncRev != 1 {
			t.Fatalf("todo[%d] mismatch: %+v", i, item)
		}
		if i > 0 && !(resp.Todos[i-1].SortKey < item.SortKey) {
			t.Fatalf("sort_key ordering broken: %q >= %q", resp.Todos[i-1].SortKey, item.SortKey)
		}
	}
	if cur, err := st.SyncCursor(); err != nil || cur != 1 {
		t.Fatalf("SyncCursor after backfill = (%d, %v), want 1", cur, err)
	}
}

func seedV1Database(t *testing.T, dbPath string) {
	t.Helper()
	db, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if _, err := db.Exec(ddl); err != nil {
		t.Fatal(err)
	}
	rows := []struct {
		id, title, created string
	}{
		{"t_legacy_1", "First legacy task", "2026-04-10T09:00:00Z"},
		{"t_legacy_2", "Second legacy task", "2026-04-11T09:00:00Z"},
		{"t_legacy_3", "Third legacy task", "2026-04-12T09:00:00Z"},
	}
	for _, r := range rows {
		_, err := db.Exec(`INSERT INTO todos (
			id, title, due_date, due_bucket, list_name, done, subtasks_json,
			source_kind, source_ref, source_label, excerpt, scope, scope_owner, dismissed, created_at, updated_at
		) VALUES (?, ?, '', 'none', '', 0, '[]', 'manual', '', '', '', 'shared', '', 0, ?, ?)`,
			r.id, r.title, r.created, r.created)
		if err != nil {
			t.Fatal(err)
		}
	}
	if _, err := db.Exec(`PRAGMA user_version = 1`); err != nil {
		t.Fatal(err)
	}
}

func TestClientUUIDv7TombstonesAndReorderCollision(t *testing.T) {
	st, _, _ := openTestStore(t)

	if _, err := st.Create(CreateInput{ID: "bad/id", Title: "Nope"}); err == nil {
		t.Fatal("expected invalid client ID to fail")
	}
	id1 := "0194f0a0-7c1b-7000-8000-000000000001"
	id2 := "0194f0a0-7c1b-7000-8000-000000000002"
	id3 := "0194f0a0-7c1b-7000-8000-000000000003"

	t1 := mustCreateTodo(t, st, CreateInput{ID: id1, Title: "Alpha"})
	t2 := mustCreateTodo(t, st, CreateInput{ID: id2, Title: "Beta"})
	t3 := mustCreateTodo(t, st, CreateInput{ID: id3, Title: "Gamma", SortKey: t1.SortKey})
	if t1.ID != id1 || t3.SortKey == t1.SortKey || !(t1.SortKey < t3.SortKey && t3.SortKey < t2.SortKey) {
		t.Fatalf("collision avoidance failed: t1=%q t3=%q t2=%q", t1.SortKey, t3.SortKey, t2.SortKey)
	}

	moved, err := st.Reorder(t2.ID, SyncReorderPayload{BeforeID: t1.ID})
	if err != nil || !(moved.SortKey < t1.SortKey) {
		t.Fatalf("reorder failed: err=%v moved=%q t1=%q", err, moved.SortKey, t1.SortKey)
	}
	assertOrderIDs(t, st, []string{id2, id1, id3})
	assertSoftDeleteTombstone(t, st, id3, 2)
}

func mustCreateTodo(t *testing.T, st *Store, in CreateInput) Todo {
	t.Helper()
	got, err := st.Create(in)
	if err != nil {
		t.Fatal(err)
	}
	return got
}

func assertOrderIDs(t *testing.T, st *Store, want []string) {
	t.Helper()
	listed, err := st.List("all", "")
	if err != nil {
		t.Fatal(err)
	}
	if len(listed.Todos) != len(want) {
		t.Fatalf("got %d todos, want %d", len(listed.Todos), len(want))
	}
	for i, id := range want {
		if listed.Todos[i].ID != id {
			t.Fatalf("order[%d] = %q, want %q", i, listed.Todos[i].ID, id)
		}
	}
}

func assertSoftDeleteTombstone(t *testing.T, st *Store, id string, wantActive int) {
	t.Helper()
	curBefore, _ := st.SyncCursor()
	if err := st.Delete(id); err != nil {
		t.Fatal(err)
	}
	after, _ := st.List("all", "")
	if len(after.Todos) != wantActive || after.Counts.All != wantActive {
		t.Fatalf("deleted todo leaked into List/Counts: %+v", after)
	}
	delta, curAfter, err := st.SyncTodosSince(curBefore)
	if err != nil || curAfter <= curBefore || len(delta) != 1 || delta[0].ID != id || delta[0].DeletedAt == "" {
		t.Fatalf("expected tombstone for %s in delta: err=%v cur=%d delta=%+v", id, err, curAfter, delta)
	}
}

func TestFieldLevelLWWAndIdempotencyPruning(t *testing.T) {
	st, _, _ := openTestStore(t)

	id := "0194f0a0-7c1b-7000-8000-000000000099"
	title0 := "Original title"
	notes0 := "Initial note"
	done0 := false
	prio0 := 1
	if _, err := st.ApplySyncUpsert(id, SyncTodoPayload{
		Title: &title0, Notes: &notes0, Done: &done0, Priority: &prio0,
	}, "2026-04-15T10:00:00.000000000Z"); err != nil {
		t.Fatal(err)
	}

	// Desktop updates title at T2.
	titleDesktop := "Desktop renamed"
	if _, err := st.ApplySyncPatch(id, SyncTodoPayload{
		Title: &titleDesktop,
	}, "2026-04-15T10:02:00.000000000Z"); err != nil {
		t.Fatal(err)
	}

	// Offline mobile toggled done and edited title at T1 (T0 < T1 < T2):
	// title stays Desktop's (T2 > T1), while done becomes true (T1 >= T0).
	titleMobileOld := "Mobile stale title"
	doneMobile := true
	merged, err := st.ApplySyncPatch(id, SyncTodoPayload{
		Title: &titleMobileOld, Done: &doneMobile,
	}, "2026-04-15T10:01:00.000000000Z")
	if err != nil {
		t.Fatal(err)
	}
	if merged.Title != titleDesktop || !merged.Done {
		t.Fatalf("LWW merge failed: title=%q done=%v", merged.Title, merged.Done)
	}

	// Newer mobile title at T3 wins over Desktop T2.
	titleMobileNew := "Mobile latest title"
	merged2, err := st.ApplySyncPatch(id, SyncTodoPayload{
		Title: &titleMobileNew,
	}, "2026-04-15T10:03:00.000000000Z")
	if err != nil {
		t.Fatal(err)
	}
	if merged2.Title != titleMobileNew {
		t.Fatalf("expected newer title %q, got %q", titleMobileNew, merged2.Title)
	}

	// Idempotency pruning removes entries older than 30 days.
	st.SetNow(func() time.Time { return time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC) })
	if err := st.SaveIdempotency("old-op", []byte(`{"op_id":"old-op","status":"applied"}`)); err != nil {
		t.Fatal(err)
	}
	st.SetNow(func() time.Time { return time.Date(2026, 3, 1, 0, 0, 0, 0, time.UTC) })
	if err := st.SaveIdempotency("new-op", []byte(`{"op_id":"new-op","status":"applied"}`)); err != nil {
		t.Fatal(err)
	}
	if err := st.PruneIdempotency(30 * 24 * time.Hour); err != nil {
		t.Fatal(err)
	}
	if _, found, _ := st.LookupIdempotency("old-op"); found {
		t.Fatal("expected old-op to be pruned")
	}
	if raw, found, _ := st.LookupIdempotency("new-op"); !found || !strings.Contains(string(raw), "new-op") {
		t.Fatalf("expected new-op to remain, found=%v raw=%q", found, string(raw))
	}
}

func TestSortKeyRebalanceAtMaxLength(t *testing.T) {
	st, _, _ := openTestStore(t)
	maxZ := strings.Repeat("z", 4096)

	// Create T1 at the 4096-byte ceiling, then append T2 and T3 with empty sort_key.
	t1 := mustCreateTodo(t, st, CreateInput{Title: "First at max key", SortKey: maxZ})
	t2 := mustCreateTodo(t, st, CreateInput{Title: "Second triggers rebalance"})
	t3 := mustCreateTodo(t, st, CreateInput{Title: "Third after rebalance"})

	assertAllValidSortedKeys(t, st, []string{t1.ID, t2.ID, t3.ID})

	// Reorder T1 after T2 and verify strict ordering and valid bounded sort keys.
	if _, err := st.Reorder(t1.ID, SyncReorderPayload{AfterID: t2.ID}); err != nil {
		t.Fatalf("Reorder T1 after T2 failed: %v", err)
	}
	assertAllValidSortedKeys(t, st, []string{t2.ID, t1.ID, t3.ID})

	// Also verify collision resolution and neighbor reorder directly against a max-length key.
	t4 := mustCreateTodo(t, st, CreateInput{Title: "Fourth at max key", SortKey: maxZ})
	t5 := mustCreateTodo(t, st, CreateInput{Title: "Fifth collides on max key", SortKey: maxZ})
	assertAllValidSortedKeys(t, st, []string{t2.ID, t1.ID, t3.ID, t4.ID, t5.ID})

	t6 := mustCreateTodo(t, st, CreateInput{Title: "Sixth at max key", SortKey: maxZ})
	if _, err := st.Reorder(t2.ID, SyncReorderPayload{AfterID: t6.ID}); err != nil {
		t.Fatalf("Reorder T2 after max-key T6 failed: %v", err)
	}
	assertAllValidSortedKeys(t, st, []string{t1.ID, t3.ID, t4.ID, t5.ID, t6.ID, t2.ID})
}

func assertAllValidSortedKeys(t *testing.T, st *Store, wantOrder []string) {
	t.Helper()
	listed, err := st.List("all", "")
	if err != nil {
		t.Fatal(err)
	}
	if len(listed.Todos) != len(wantOrder) {
		t.Fatalf("got %d todos, want %d", len(listed.Todos), len(wantOrder))
	}
	for i, item := range listed.Todos {
		if item.ID != wantOrder[i] {
			t.Fatalf("order[%d] = %q (%s), want %q", i, item.ID, item.Title, wantOrder[i])
		}
		if item.SortKey == "" || len(item.SortKey) > 4096 || !syncpkg.Valid(item.SortKey) {
			t.Fatalf("todo %s has invalid sort_key (len=%d)", item.ID, len(item.SortKey))
		}
		if item.FieldClocks["sort_key"] == "" {
			t.Fatalf("todo %s missing sort_key field clock", item.ID)
		}
		if i > 0 && !(listed.Todos[i-1].SortKey < item.SortKey) {
			t.Fatalf("sort_key ordering broken at %d: %q >= %q", i, listed.Todos[i-1].SortKey, item.SortKey)
		}
	}
}
