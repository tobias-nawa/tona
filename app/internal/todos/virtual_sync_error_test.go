// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package todos

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
)

type virtualSyncFixture struct {
	dir       string
	ns        *notes.Store
	ds        *documents.Store
	syncStore *syncstore.Store
	st        *Store
}

func setupVirtualSyncFixture(t *testing.T) virtualSyncFixture {
	t.Helper()
	dir := t.TempDir()
	now := time.Date(2026, 4, 15, 10, 0, 0, 0, time.UTC)

	ns, err := notes.Open(filepath.Join(dir, "notes"))
	if err != nil {
		t.Fatalf("notes.Open: %v", err)
	}
	t.Cleanup(func() { _ = ns.Close() })
	if _, err := ns.Create("", "Plan", "- [ ] Ship release 2026-04-20\n"); err != nil {
		t.Fatalf("notes.Create: %v", err)
	}

	ds, err := documents.Open(filepath.Join(dir, "documents"))
	if err != nil {
		t.Fatalf("documents.Open: %v", err)
	}
	t.Cleanup(func() { _ = ds.Close() })
	doc, err := ds.Ingest(context.Background(), "invoice.txt", []byte("Invoice\nFrom: ACME\nAmount: 100 EUR\nDue: 2026-04-25\n"), nil)
	if err != nil {
		t.Fatalf("documents.Ingest: %v", err)
	}
	deadline := "2026-04-25"
	if _, err := ds.UpdateFields(doc.ID, documents.FieldPatch{Deadline: &deadline}, "user"); err != nil {
		t.Fatalf("documents.UpdateFields: %v", err)
	}

	syncStore, err := syncstore.Open(filepath.Join(dir, "sync.db"))
	if err != nil {
		t.Fatalf("syncstore.Open: %v", err)
	}
	t.Cleanup(func() { _ = syncStore.Close() })

	st, err := Open(filepath.Join(dir, "todos.db"))
	if err != nil {
		t.Fatalf("todos.Open: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })
	st.SetNow(func() time.Time { return now })
	st.SetSources(ns, ds)
	st.SetSyncStore(syncStore)
	if _, err := st.Create(CreateInput{Title: "Persisted task"}); err != nil {
		t.Fatalf("todos.Create: %v", err)
	}
	return virtualSyncFixture{dir: dir, ns: ns, ds: ds, syncStore: syncStore, st: st}
}

func TestReconcileVirtualTodosPreservesSyncOnReadErrors(t *testing.T) {
	f := setupVirtualSyncFixture(t)
	if err := f.st.ReconcileVirtualTodos(); err != nil {
		t.Fatalf("initial ReconcileVirtualTodos: %v", err)
	}
	initialCursor, err := f.st.SyncCursor()
	if err != nil {
		t.Fatalf("SyncCursor: %v", err)
	}
	liveBefore, err := f.syncStore.LiveEntityRevs(syncKindVirtualTodo)
	if err != nil || len(liveBefore) != 2 {
		t.Fatalf("expected 2 live virtual todos, got %d err=%v", len(liveBefore), err)
	}

	// Simulate transient documents read failure by closing ds and invalidating virtSync.
	_ = f.ds.Close()
	f.st.mu.Lock()
	f.st.invalidateVirtSyncLocked()
	f.st.mu.Unlock()
	if err := f.st.ReconcileVirtualTodos(); err == nil {
		t.Fatal("expected ReconcileVirtualTodos to fail on documents read error")
	}
	assertNoVirtualTombstones(t, f.st, f.syncStore, initialCursor, len(liveBefore))

	listed, err := f.st.List("all", "")
	if err != nil || len(listed.Todos) < 2 {
		t.Fatalf("List with broken docs store: count=%d err=%v", len(listed.Todos), err)
	}

	// Reopen docs, then simulate transient notes read failure.
	ds2, err := documents.Open(filepath.Join(f.dir, "documents"))
	if err != nil {
		t.Fatalf("documents.Open reopen: %v", err)
	}
	t.Cleanup(func() { _ = ds2.Close() })
	f.st.SetSources(f.ns, ds2)
	_ = f.ns.Close()
	if err := f.st.ReconcileVirtualTodos(); err == nil {
		t.Fatal("expected ReconcileVirtualTodos to fail on notes read error")
	}
	assertNoVirtualTombstones(t, f.st, f.syncStore, initialCursor, len(liveBefore))

	// Reopen notes and verify reconciliation recovers cleanly.
	ns2, err := notes.Open(filepath.Join(f.dir, "notes"))
	if err != nil {
		t.Fatalf("notes.Open reopen: %v", err)
	}
	t.Cleanup(func() { _ = ns2.Close() })
	f.st.SetSources(ns2, ds2)
	if err := f.st.ReconcileVirtualTodos(); err != nil {
		t.Fatalf("ReconcileVirtualTodos after recovery: %v", err)
	}
	f.st.mu.Lock()
	initialized := f.st.virtSync.initialized
	f.st.mu.Unlock()
	if !initialized {
		t.Fatal("expected virtSync.initialized to become true after recovery")
	}
}

func assertNoVirtualTombstones(t *testing.T, st *Store, syncStore *syncstore.Store, wantCursor int64, wantLive int) {
	t.Helper()
	st.mu.Lock()
	initAfter := st.virtSync.initialized
	st.mu.Unlock()
	if initAfter {
		t.Fatal("virtSync.initialized advanced despite scan error")
	}
	liveAfter, err := syncStore.LiveEntityRevs(syncKindVirtualTodo)
	if err != nil || len(liveAfter) != wantLive {
		t.Fatalf("live virtual todos changed from %d to %d (err=%v)", wantLive, len(liveAfter), err)
	}
	_, deleted, err := syncStore.EntityDeltasBounded(syncKindVirtualTodo, wantCursor, 1<<30)
	if err != nil || len(deleted) != 0 {
		t.Fatalf("unexpected tombstones on read error: deleted=%+v err=%v", deleted, err)
	}
}

func TestSyncTodosBoundedPropagatesVirtualScanErrors(t *testing.T) {
	f := setupVirtualSyncFixture(t)
	if err := f.st.ReconcileVirtualTodos(); err != nil {
		t.Fatalf("ReconcileVirtualTodos: %v", err)
	}
	cur, err := f.st.SyncCursor()
	if err != nil {
		t.Fatalf("SyncCursor: %v", err)
	}
	items, err := f.st.SyncTodosBounded(0, cur)
	if err != nil || len(items) != 3 {
		t.Fatalf("healthy SyncTodosBounded(0): len=%d err=%v", len(items), err)
	}

	// Closing documents store must make full sync snapshot fail instead of returning a partial reset.
	_ = f.ds.Close()
	if _, err := f.st.SyncTodosBounded(0, cur); err == nil {
		t.Fatal("expected SyncTodosBounded(0) to return error when document scan fails")
	}
	// List still degrades gracefully for UI.
	if listed, err := f.st.List("all", ""); err != nil || len(listed.Todos) != 2 {
		t.Fatalf("List should degrade gracefully on doc scan error: len=%d err=%v", len(listed.Todos), err)
	}

	// Reopen docs and close notes store to verify note scan errors also propagate in SyncTodosBounded.
	ds2, err := documents.Open(filepath.Join(f.dir, "documents"))
	if err != nil {
		t.Fatalf("documents.Open: %v", err)
	}
	t.Cleanup(func() { _ = ds2.Close() })
	f.st.SetSources(f.ns, ds2)
	_ = f.ns.Close()
	if _, err := f.st.SyncTodosBounded(0, cur); err == nil {
		t.Fatal("expected SyncTodosBounded(0) to return error when note scan fails")
	}
	if listed, err := f.st.List("all", ""); err != nil || len(listed.Todos) != 2 {
		t.Fatalf("List should degrade gracefully on note scan error: len=%d err=%v", len(listed.Todos), err)
	}
}

func TestMergeLiveVirtualDeltasPropagatesLoadStoredError(t *testing.T) {
	f := setupVirtualSyncFixture(t)
	if err := f.st.Close(); err != nil {
		t.Fatalf("Close todos store: %v", err)
	}
	outMap := map[string]Todo{}
	liveRevs := map[string]int64{"note:Plan:0": 2}
	err := f.st.mergeLiveVirtualDeltas(outMap, liveRevs, time.Date(2026, 4, 15, 10, 0, 0, 0, time.UTC))
	if err == nil {
		t.Fatal("expected mergeLiveVirtualDeltas to return error when loadStoredLocked fails")
	}
}
