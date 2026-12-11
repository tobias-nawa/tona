// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package syncstore

import (
	"database/sql"
	"encoding/json"
	"errors"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/migrate"
	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
)

func openTestStore(t *testing.T) *Store {
	t.Helper()
	st, err := Open(filepath.Join(t.TempDir(), "sync.db"))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })
	return st
}

func assertCursor(t *testing.T, st *Store, want int64) {
	t.Helper()
	cur, err := st.SyncCursor()
	if err != nil || cur != want {
		t.Fatalf("SyncCursor = (%d, %v), want (%d, nil)", cur, err, want)
	}
}

func TestSyncStoreEpochRotation(t *testing.T) {
	st := openTestStore(t)
	assertCursor(t, st, 0)
	ep1, err := st.WorkspaceEpoch()
	if err != nil || ep1 == "" {
		t.Fatalf("WorkspaceEpoch = (%q, %v)", ep1, err)
	}
	ep1Again, err := st.WorkspaceEpoch()
	if err != nil || ep1Again != ep1 {
		t.Fatalf("WorkspaceEpoch not stable: %q vs %q", ep1Again, ep1)
	}
	ep2, err := st.RotateWorkspaceEpoch()
	if err != nil || ep2 == "" || ep2 == ep1 {
		t.Fatalf("RotateWorkspaceEpoch = (%q, %v), prev=%q", ep2, err, ep1)
	}
}

func TestSyncStoreCommitRevAtomicity(t *testing.T) {
	st := openTestStore(t)
	failErr := errors.New("write failed")
	if _, err := st.CommitRev(func(rev int64) error {
		if rev != 1 {
			t.Errorf("CommitRev offered %d, want 1", rev)
		}
		return failErr
	}); !errors.Is(err, failErr) {
		t.Fatalf("CommitRev err = %v, want %v", err, failErr)
	}
	assertCursor(t, st, 0)

	rev, err := st.CommitRev(func(r int64) error {
		if r != 1 {
			t.Errorf("CommitRev offered %d, want 1", r)
		}
		return nil
	})
	if err != nil || rev != 1 {
		t.Fatalf("CommitRev = (%d, %v), want (1, nil)", rev, err)
	}
	assertCursor(t, st, 1)
}

func TestSyncStoreIdempotencyAndPruning(t *testing.T) {
	st := openTestStore(t)
	base := time.Date(2026, 12, 1, 10, 0, 0, 0, time.UTC)
	st.SetNow(func() time.Time { return base })

	if err := st.SaveIdempotency("op-old", []byte(`{"op_id":"op-old","status":"applied"}`)); err != nil {
		t.Fatal(err)
	}
	st.SetNow(func() time.Time { return base.Add(35 * 24 * time.Hour) })
	if err := st.SaveIdempotency("op-new", []byte(`{"op_id":"op-new","status":"applied"}`)); err != nil {
		t.Fatal(err)
	}
	if err := st.PruneIdempotency(30 * 24 * time.Hour); err != nil {
		t.Fatal(err)
	}
	if _, found, err := st.LookupIdempotency("op-old"); err != nil || found {
		t.Fatalf("expected op-old to be pruned: found=%v err=%v", found, err)
	}
	raw, found, err := st.LookupIdempotency("op-new")
	if err != nil || !found || !strings.Contains(string(raw), "op-new") {
		t.Fatalf("expected op-new to remain: found=%v raw=%q err=%v", found, string(raw), err)
	}
}

func TestSyncStoreNotesLedger(t *testing.T) {
	st := openTestStore(t)
	now := "2026-12-10T10:00:00Z"

	if err := st.ReconcileNotes([]NoteLiveState{
		{Path: "Alpha", ContentHash: "h1", VersionCount: 1, UpdatedAt: now},
		{Path: "Beta", ContentHash: "h2", VersionCount: 2, UpdatedAt: now},
	}); err != nil {
		t.Fatal(err)
	}
	assertCursor(t, st, 2)

	if err := st.ReconcileNotes([]NoteLiveState{
		{Path: "Alpha", ContentHash: "h1-v2", VersionCount: 2, UpdatedAt: now},
	}); err != nil {
		t.Fatal(err)
	}
	assertCursor(t, st, 4)

	delta, err := st.NotesSinceBounded(2, 4)
	if err != nil || len(delta) != 2 {
		t.Fatalf("NotesSinceBounded(2, 4) = (%+v, %v)", delta, err)
	}
	if delta[0].Path != "Alpha" || delta[0].Deleted || delta[0].Rev != 2 {
		t.Fatalf("delta[0] = %+v, want Alpha rev 2 live", delta[0])
	}
	if delta[1].Path != "Beta" || !delta[1].Deleted || delta[1].Rev != 3 {
		t.Fatalf("delta[1] = %+v, want Beta rev 3 deleted", delta[1])
	}
}

func TestSyncStoreEntitiesLedgerTombstones(t *testing.T) {
	st := openTestStore(t)
	if _, err := st.ReconcileEntities("document", map[string]string{"d1": "fp1", "d2": "fp2"}); err != nil {
		t.Fatal(err)
	}
	curDocs, _ := st.SyncCursor()
	if _, err := st.ReconcileEntities("document", map[string]string{"d1": "fp1"}); err != nil {
		t.Fatal(err)
	}
	liveRevs, deletedIDs, err := st.EntitiesSince("document", curDocs)
	if err != nil || len(liveRevs) != 0 || len(deletedIDs) != 1 || deletedIDs[0] != "d2" {
		t.Fatalf("EntitiesSince(document) = (live=%v deleted=%v err=%v), want deleted=[d2]", liveRevs, deletedIDs, err)
	}
}

func seedLegacyTodosDB(t *testing.T, path string) {
	t.Helper()
	legacyDB, err := migrate.OpenSQLite(path, migrate.OpenOptions{
		Pragmas:      []string{"busy_timeout(5000)"},
		MaxOpenConns: 1,
	}, []migrate.Step{{
		Version: 1,
		Name:    "seed_legacy",
		Up: func(tx *sql.Tx) error {
			_, err := tx.Exec(`
				CREATE TABLE todos (id TEXT PRIMARY KEY, sync_rev INTEGER NOT NULL DEFAULT 0);
				INSERT INTO todos (id, sync_rev) VALUES ('t1', 12);
				CREATE TABLE sync_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
				INSERT INTO sync_meta (key, value) VALUES ('seq', '14'), ('workspace_epoch', 'aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee');
				CREATE TABLE sync_idempotency (op_id TEXT PRIMARY KEY, applied_at TEXT NOT NULL, response_json TEXT NOT NULL);
				INSERT INTO sync_idempotency (op_id, applied_at, response_json) VALUES ('op-legacy', '2026-12-09T12:00:00.000000000Z', '{"op_id":"op-legacy","status":"applied"}');
				CREATE TABLE sync_entities (kind TEXT NOT NULL, entity_id TEXT NOT NULL, fingerprint TEXT NOT NULL, rev INTEGER NOT NULL, updated_at TEXT NOT NULL, deleted INTEGER NOT NULL, sync_rev INTEGER NOT NULL, PRIMARY KEY (kind, entity_id));
				INSERT INTO sync_entities VALUES ('note', 'Home', 'hash1', 3, '2026-12-09T12:00:00Z', 0, 14);
			`)
			return err
		},
	}})
	if err != nil {
		t.Fatal(err)
	}
	_ = legacyDB.Close()
}

func TestImportLegacyTodosDBOneTimeMigration(t *testing.T) {
	legacyPath := filepath.Join(t.TempDir(), "todos.db")
	seedLegacyTodosDB(t, legacyPath)

	st := openTestStore(t)
	if err := st.ImportLegacyTodosDB(legacyPath); err != nil {
		t.Fatalf("ImportLegacyTodosDB: %v", err)
	}
	assertCursor(t, st, 14)
	if ep, err := st.WorkspaceEpoch(); err != nil || ep != "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee" {
		t.Fatalf("epoch after legacy import = (%q, %v)", ep, err)
	}
	if raw, found, err := st.LookupIdempotency("op-legacy"); err != nil || !found || !strings.Contains(string(raw), "op-legacy") {
		t.Fatalf("idempotency after legacy import = (%q, %v, %v)", string(raw), found, err)
	}
	notes, err := st.NotesSince(0)
	if err != nil || len(notes) != 1 || notes[0].Path != "Home" || notes[0].Rev != 3 {
		t.Fatalf("notes after legacy import = (%+v, %v)", notes, err)
	}

	// Second import must be a no-op even after rotating epoch in sync.db.
	rotated, err := st.RotateWorkspaceEpoch()
	if err != nil {
		t.Fatal(err)
	}
	if err := st.ImportLegacyTodosDB(legacyPath); err != nil {
		t.Fatalf("second ImportLegacyTodosDB: %v", err)
	}
	if ep, _ := st.WorkspaceEpoch(); ep != rotated {
		t.Fatalf("second import overwrote rotated epoch: got %q, want %q", ep, rotated)
	}
}

type fakeNoteDomain struct {
	mu      sync.Mutex
	applied int
}

func (f *fakeNoteDomain) Name() string { return "notes" }
func (f *fakeNoteDomain) Reconcile(store *Store) error {
	return store.ReconcileNotes([]NoteLiveState{{
		Path: "Daily", ContentHash: "abc", VersionCount: 1, UpdatedAt: "2026-12-10T09:00:00Z",
	}})
}
func (f *fakeNoteDomain) CollectBounded(store *Store, since, maxRev int64, resp *syncpkg.PullResponse) error {
	items, err := store.NotesSinceBounded(since, maxRev)
	if err != nil {
		return err
	}
	resp.Notes = items
	return nil
}
func (f *fakeNoteDomain) OpKinds() []string { return []string{syncpkg.OpNoteSave} }
func (f *fakeNoteDomain) ApplyOp(store *Store, op syncpkg.PushOp, _ string, _ time.Time) syncpkg.OpResult {
	f.mu.Lock()
	f.applied++
	f.mu.Unlock()
	rev, err := store.SyncNoteRev(NoteLiveState{
		Path: op.EntityID, ContentHash: "saved-" + op.OpID, VersionCount: 2, UpdatedAt: "2026-12-10T10:00:00Z",
	})
	if err != nil {
		return syncpkg.OpResult{OpID: op.OpID, Status: syncpkg.StatusRejected, EntityID: op.EntityID, Error: err.Error()}
	}
	return syncpkg.OpResult{OpID: op.OpID, Status: syncpkg.StatusApplied, EntityID: op.EntityID, NoteRev: rev}
}

func TestSyncCoordinatorPullPushProtocolVersionAndIdempotency(t *testing.T) {
	st := openTestStore(t)
	dom := &fakeNoteDomain{}
	coord := NewCoordinator(st, dom)

	pull, err := coord.Pull(0, "")
	if err != nil {
		t.Fatalf("Pull: %v", err)
	}
	if pull.ProtocolVersion != syncpkg.ProtocolVersion || pull.Cursor != 1 || len(pull.Notes) != 1 || len(pull.Todos) != 0 {
		t.Fatalf("unexpected pull: %+v", pull)
	}
	for _, badVer := range []int{0, -1, 2} {
		_, err := coord.Push(syncpkg.PushRequest{ProtocolVersion: badVer, ClientID: "c1"})
		if !errors.Is(err, syncpkg.ErrUnsupportedProtocolVersion) {
			t.Fatalf("Push(protocol_version=%d) err = %v, want ErrUnsupportedProtocolVersion", badVer, err)
		}
	}
	req := syncpkg.PushRequest{
		ProtocolVersion: syncpkg.ProtocolVersion,
		ClientID:        "ios-1",
		Ops: []syncpkg.PushOp{{
			OpID:     "op-note-1",
			Kind:     syncpkg.OpNoteSave,
			EntityID: "Daily",
			ClientTS: "2026-12-10T10:00:00Z",
			Payload:  json.RawMessage(`{"text":"hello"}`),
		}},
	}
	p1, err := coord.Push(req)
	if err != nil || p1.ProtocolVersion != 1 || len(p1.Results) != 1 || p1.Results[0].Status != syncpkg.StatusApplied {
		t.Fatalf("first Push = (%+v, %v)", p1, err)
	}
	p2, err := coord.Push(req)
	if err != nil || p2.Results[0].Status != syncpkg.StatusDuplicate || dom.applied != 1 {
		t.Fatalf("replay Push = (%+v, %v), applied=%d", p2, err, dom.applied)
	}
}
