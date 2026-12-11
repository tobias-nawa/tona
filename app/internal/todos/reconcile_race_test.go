// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package todos

import (
	"fmt"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
)

func TestReconcileVirtualTodosConcurrentNoSpuriousTombstones(t *testing.T) {
	dir := t.TempDir()
	ns, err := notes.Open(filepath.Join(dir, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ns.Close() })

	syncDB, err := syncstore.Open(filepath.Join(dir, "sync.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = syncDB.Close() })

	st, err := Open(filepath.Join(dir, "todos.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	st.SetSources(ns, nil)
	st.SetSyncStore(syncDB)

	const numNotes = 20
	var done atomic.Bool
	errCh := make(chan string, 32)
	fail := func(msg string) {
		select {
		case errCh <- msg:
		default:
		}
	}

	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go runVirtTodoReconciler(&wg, st, syncDB, &done, fail)
	}

	for i := range numNotes {
		if _, err := ns.Create("", fmt.Sprintf("VirtNote-%02d", i), fmt.Sprintf("- [ ] Task %d\n", i)); err != nil {
			t.Fatalf("Create note %d: %v", i, err)
		}
	}
	done.Store(true)
	wg.Wait()
	close(errCh)
	for msg := range errCh {
		t.Fatal(msg)
	}

	if err := st.ReconcileVirtualTodos(); err != nil {
		t.Fatalf("final ReconcileVirtualTodos: %v", err)
	}
	cur, err := syncDB.SyncCursor()
	if err != nil {
		t.Fatal(err)
	}
	all, err := st.SyncTodosBounded(0, cur)
	if err != nil {
		t.Fatal(err)
	}
	if len(all) != numNotes {
		t.Fatalf("final virtual todos = %d, want %d", len(all), numNotes)
	}
}

func runVirtTodoReconciler(wg *sync.WaitGroup, st *Store, syncDB *syncstore.Store, done *atomic.Bool, fail func(string)) {
	defer wg.Done()
	var cursor int64
	for !done.Load() {
		if err := st.ReconcileVirtualTodos(); err != nil {
			fail(fmt.Sprintf("ReconcileVirtualTodos: %v", err))
			return
		}
		cur, err := syncDB.SyncCursor()
		if err != nil {
			fail(fmt.Sprintf("SyncCursor: %v", err))
			return
		}
		items, err := st.SyncTodosBounded(cursor, cur)
		if err != nil {
			fail(fmt.Sprintf("SyncTodosBounded: %v", err))
			return
		}
		for _, td := range items {
			if td.DeletedAt != "" {
				fail(fmt.Sprintf("spurious virtual todo tombstone for %q", td.ID))
				return
			}
		}
		if cur > cursor {
			cursor = cur
		}
	}
}
