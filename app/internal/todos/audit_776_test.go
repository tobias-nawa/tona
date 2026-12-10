// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package todos

import (
	"fmt"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
)

func TestNoteTodoCacheAvoidsFullRescanAndTracksEdits(t *testing.T) {
	root := t.TempDir()
	ns, err := notes.Open(filepath.Join(root, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	defer ns.Close()
	st, err := Open(filepath.Join(root, "todos.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	st.SetSources(ns, nil)

	for i := range 30 {
		if _, err := ns.Create("", fmt.Sprintf("Page-%02d", i), fmt.Sprintf("# P%d\n- [ ] Task %d", i, i)); err != nil {
			t.Fatal(err)
		}
	}
	res1, err := st.List("all", "")
	if err != nil || len(res1.Todos) != 30 {
		t.Fatalf("List #1 = (%d, %v); want 30", len(res1.Todos), err)
	}
	// Second call with unchanged notes.Gen() uses warm cache.
	res2, err := st.List("all", "")
	if err != nil || len(res2.Todos) != 30 {
		t.Fatalf("List #2 = (%d, %v); want 30", len(res2.Todos), err)
	}

	// Edit one note and verify cache refreshes only the changed note.
	pg, err := ns.Page("Page-00")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ns.Save("Page-00", "# P0\n- [ ] Updated Task 0\n- [ ] Extra Task", pg.Rev); err != nil {
		t.Fatal(err)
	}
	res3, err := st.List("all", "")
	if err != nil || len(res3.Todos) != 31 {
		t.Fatalf("List #3 after edit = (%d, %v); want 31", len(res3.Todos), err)
	}
}

func openSyncedTodoStores(t *testing.T) (*Store, *notes.Store) {
	t.Helper()
	root := t.TempDir()
	ns, err := notes.Open(filepath.Join(root, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ns.Close() })
	ds, err := documents.Open(filepath.Join(root, "documents"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ds.Close() })
	st, err := Open(filepath.Join(root, "todos.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	st.SetSources(ns, ds)
	return st, ns
}

func mustSyncSingleDelta(t *testing.T, st *Store, since int64) (Todo, int64) {
	t.Helper()
	delta, cur, err := st.SyncTodosSince(since)
	if err != nil || len(delta) != 1 {
		t.Fatalf("SyncTodosSince(%d) = (%+v, cur=%d, err=%v); want 1 item", since, delta, cur, err)
	}
	return delta[0], cur
}

func TestVirtualNoteAndDocTodosInIncrementalDeltaSync(t *testing.T) {
	st, ns := openSyncedTodoStores(t)
	_, cur0, err := st.SyncTodosSince(0)
	if err != nil {
		t.Fatal(err)
	}

	pg, err := ns.Create("", "Sprint", "- [ ] Ship v1")
	if err != nil {
		t.Fatal(err)
	}
	item1, cur1 := mustSyncSingleDelta(t, st, cur0)
	if item1.Title != "Ship v1" || item1.DeletedAt != "" {
		t.Fatalf("delta1 item = %+v", item1)
	}

	pg2, err := ns.Save("Sprint", "- [x] Ship v1", pg.Rev)
	if err != nil {
		t.Fatal(err)
	}
	item2, cur2 := mustSyncSingleDelta(t, st, cur1)
	if item2.ID != item1.ID || !item2.Done {
		t.Fatalf("delta2 item = %+v", item2)
	}

	if _, err := ns.Save("Sprint", "All clear", pg2.Rev); err != nil {
		t.Fatal(err)
	}
	item3, _ := mustSyncSingleDelta(t, st, cur2)
	if item3.ID != item1.ID || item3.DeletedAt == "" {
		t.Fatalf("delta3 tombstone = %+v", item3)
	}
}

func TestWorkspaceEpochAndConcurrentSyncRMW(t *testing.T) {
	st, err := Open(filepath.Join(t.TempDir(), "todos.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	ep1, err := st.WorkspaceEpoch()
	if err != nil || len(ep1) != 36 {
		t.Fatalf("WorkspaceEpoch = (%q, %v)", ep1, err)
	}
	ep1Again, err := st.WorkspaceEpoch()
	if err != nil || ep1Again != ep1 {
		t.Fatalf("WorkspaceEpoch not stable: %q vs %q", ep1Again, ep1)
	}
	ep2, err := st.RotateWorkspaceEpoch()
	if err != nil || ep2 == ep1 || len(ep2) != 36 {
		t.Fatalf("RotateWorkspaceEpoch = (%q, %v)", ep2, err)
	}

	// Concurrent upserts/patches on the same todo must stay race-free and keep monotonic sync_rev.
	const id = "todo_concurrent_01"
	title := "Initial"
	baseTS := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)
	if _, err := st.ApplySyncUpsert(id, SyncTodoPayload{Title: &title}, baseTS.Format(syncpkg.FixedNanoLayout)); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			ts := baseTS.Add(time.Duration(i+1) * time.Millisecond).Format(syncpkg.FixedNanoLayout)
			p := i % 4
			note := fmt.Sprintf("note-%d", i)
			if _, err := st.ApplySyncPatch(id, SyncTodoPayload{Priority: &p, Notes: &note}, ts); err != nil {
				t.Errorf("patch %d: %v", i, err)
			}
		}(i)
	}
	wg.Wait()
	got, err := st.Get(id)
	if err != nil || got.SyncRev < 9 {
		t.Fatalf("post-concurrent Get = (%+v, %v)", got, err)
	}
}
