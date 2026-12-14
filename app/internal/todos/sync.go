// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package todos

import (
	"database/sql"
	"errors"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/migrate"
	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
)

const ddlV2Sync = `
CREATE TABLE IF NOT EXISTS sync_meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sync_idempotency (
  op_id TEXT PRIMARY KEY,
  applied_at TEXT NOT NULL,
  response_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sync_entities (
  kind TEXT NOT NULL,
  entity_id TEXT NOT NULL,
  fingerprint TEXT NOT NULL DEFAULT '',
  rev INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL DEFAULT '',
  deleted INTEGER NOT NULL DEFAULT 0,
  sync_rev INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (kind, entity_id)
);
CREATE INDEX IF NOT EXISTS todos_sync_rev ON todos(sync_rev);
CREATE INDEX IF NOT EXISTS todos_sort_key ON todos(sort_key);
CREATE INDEX IF NOT EXISTS sync_idempotency_applied_at ON sync_idempotency(applied_at);
CREATE INDEX IF NOT EXISTS sync_entities_kind_rev ON sync_entities(kind, sync_rev);
`

func migrateV2OfflineSync(tx *sql.Tx) error {
	cols := [][2]string{
		{"sort_key", "TEXT NOT NULL DEFAULT ''"},
		{"field_clocks_json", "TEXT NOT NULL DEFAULT '{}'"},
		{"deleted_at", "TEXT NOT NULL DEFAULT ''"},
		{"sync_rev", "INTEGER NOT NULL DEFAULT 0"},
		{"priority", "INTEGER NOT NULL DEFAULT 0"},
		{"notes", "TEXT NOT NULL DEFAULT ''"},
	}
	if err := migrate.EnsureColumns(tx, "todos", cols); err != nil {
		return err
	}
	if _, err := tx.Exec(ddlV2Sync); err != nil {
		return err
	}
	return backfillV2Todos(tx)
}

func backfillV2Todos(tx *sql.Tx) error {
	type rowMeta struct {
		id        string
		updatedAt string
	}
	rows, err := tx.Query(`SELECT id, updated_at FROM todos ORDER BY created_at ASC, id ASC`)
	if err != nil {
		return err
	}
	var existing []rowMeta
	for rows.Next() {
		var r rowMeta
		if err := rows.Scan(&r.id, &r.updatedAt); err != nil {
			_ = rows.Close()
			return err
		}
		existing = append(existing, r)
	}
	rowsErr := rows.Err()
	_ = rows.Close()
	if rowsErr != nil {
		return rowsErr
	}
	if len(existing) == 0 {
		_, err := tx.Exec(`INSERT OR IGNORE INTO sync_meta (key, value) VALUES ('seq', '0')`)
		return err
	}
	keys := syncpkg.Initial(len(existing))
	for i, r := range existing {
		clocks := "{}"
		if norm, ok := syncpkg.NormalizeTS(r.updatedAt, time.Time{}); ok && strings.TrimSpace(r.updatedAt) != "" {
			clocks = marshalFieldClocks(initialFieldClocks(norm))
		}
		if _, err := tx.Exec(
			`UPDATE todos SET sort_key = ?, field_clocks_json = ?, sync_rev = 1 WHERE id = ?`,
			keys[i], clocks, r.id,
		); err != nil {
			return err
		}
	}
	_, err = tx.Exec(`INSERT INTO sync_meta (key, value) VALUES ('seq', '1') ON CONFLICT(key) DO UPDATE SET value = '1'`)
	return err
}

// SyncCursor returns the current workspace monotonic sync sequence number.
func (s *Store) SyncCursor() (int64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.sync != nil {
		return s.sync.SyncCursor()
	}
	return s.readSyncCursorLocked()
}

// ToSyncItem converts a Todo into the canonical Sync v1 TodoSyncItem wire payload.
func (t Todo) ToSyncItem() syncpkg.TodoSyncItem {
	subs := make([]syncpkg.TodoSubtask, len(t.Subtasks))
	for i, st := range t.Subtasks {
		subs[i] = syncpkg.TodoSubtask{Text: st.Text, Done: st.Done}
	}
	return syncpkg.TodoSyncItem{
		ID:          t.ID,
		Title:       t.Title,
		DueDate:     t.DueDate,
		DueBucket:   t.DueBucket,
		DueLabel:    t.DueLabel,
		ListName:    t.ListName,
		Priority:    t.Priority,
		Notes:       t.Notes,
		Done:        t.Done,
		Subtasks:    subs,
		SourceKind:  t.SourceKind,
		SourceRef:   t.SourceRef,
		SourceLabel: t.SourceLabel,
		Excerpt:     t.Excerpt,
		Scope:       t.Scope,
		SortKey:     t.SortKey,
		FieldClocks: t.FieldClocks,
		DeletedAt:   t.DeletedAt,
		SyncRev:     t.SyncRev,
		CreatedAt:   t.CreatedAt,
		UpdatedAt:   t.UpdatedAt,
	}
}

// ReconcileVirtualTodos ensures virtual note/document todos are reconciled into sync_entities
// before a pull snapshots the workspace sync cursor.
func (s *Store) ReconcileVirtualTodos() error {
	return s.reconcileVirtualTodos(false)
}

// ReconcileVirtualTodosForce forces a disk rescan of note checkboxes even when notes.Gen() is unchanged.
func (s *Store) ReconcileVirtualTodosForce() error {
	return s.reconcileVirtualTodos(true)
}

// SyncTodosSince returns either the full non-deleted snapshot (when since == 0)
// or all shared todos (persisted plus reconciled virtual note/document todos) with sync_rev > since including tombstones.
func (s *Store) SyncTodosSince(since int64) ([]Todo, int64, error) {
	if err := s.reconcileVirtualTodos(since <= 0); err != nil {
		return nil, 0, err
	}
	cur, err := s.SyncCursor()
	if err != nil {
		return nil, 0, err
	}
	items, err := s.SyncTodosBounded(since, cur)
	if err != nil {
		return nil, 0, err
	}
	return items, cur, nil
}

// SyncTodosBounded reads shared todos bounded by sync_rev <= maxRev (and sync_rev > since when since > 0),
// assuming ReconcileVirtualTodos has already run prior to snapshotting maxRev.
func (s *Store) SyncTodosBounded(since, maxRev int64) ([]Todo, error) {
	if since <= 0 {
		all, _, err := s.collectAllShared(true)
		if err != nil {
			return nil, err
		}
		s.mu.Lock()
		vRevs, revErr := s.liveVirtualTodoRevsLocked()
		s.mu.Unlock()
		if revErr != nil {
			return nil, revErr
		}
		out := make([]Todo, 0, len(all))
		for _, t := range all {
			if rev, ok := vRevs[t.ID]; ok && rev > t.SyncRev {
				t.SyncRev = rev
			}
			if t.SyncRev <= maxRev {
				out = append(out, t)
			}
		}
		sortTodos(out)
		return out, nil
	}
	return s.syncTodosDeltaBounded(since, maxRev)
}

func (s *Store) syncTodosDeltaBounded(since, maxRev int64) ([]Todo, error) {
	s.mu.Lock()
	now := s.now()
	rows, err := s.db.Query(
		`SELECT `+selectTodoCols+` FROM todos WHERE scope != ? AND sync_rev > ? AND sync_rev <= ? ORDER BY sync_rev ASC, id ASC`,
		ScopeLocal, since, maxRev,
	)
	if err != nil {
		s.mu.Unlock()
		return nil, err
	}
	var scanned []storedRow
	for rows.Next() {
		r, err := scanStoredRow(rows, now)
		if err != nil {
			_ = rows.Close()
			s.mu.Unlock()
			return nil, err
		}
		scanned = append(scanned, r)
	}
	rowsErr := rows.Err()
	_ = rows.Close()
	if rowsErr != nil {
		s.mu.Unlock()
		return nil, rowsErr
	}
	outMap := make(map[string]Todo, len(scanned))
	for _, r := range scanned {
		if !s.isVirtualRowVisibleLocked(r, now) {
			continue
		}
		outMap[r.todo.ID] = r.todo
	}
	liveRevs, gone, vErr := s.virtualTodoDeltasLocked(since, maxRev)
	s.mu.Unlock()
	if vErr != nil {
		return nil, vErr
	}
	if err := s.mergeVirtualDeltas(outMap, liveRevs, gone, now); err != nil {
		return nil, err
	}
	out := make([]Todo, 0, len(outMap))
	for _, t := range outMap {
		out = append(out, t)
	}
	slices.SortFunc(out, func(a, b Todo) int {
		if a.SyncRev != b.SyncRev {
			if a.SyncRev < b.SyncRev {
				return -1
			}
			return 1
		}
		return strings.Compare(a.ID, b.ID)
	})
	return out, nil
}

// LookupIdempotency returns a cached operation result JSON if opID was already applied.
func (s *Store) LookupIdempotency(opID string) ([]byte, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var raw string
	err := s.db.QueryRow(`SELECT response_json FROM sync_idempotency WHERE op_id = ?`, opID).Scan(&raw)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	return []byte(raw), true, nil
}

// SaveIdempotency records an applied operation result so replays return duplicate without re-applying.
func (s *Store) SaveIdempotency(opID string, responseJSON []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	ts := s.now().UTC().Format(syncpkg.FixedNanoLayout)
	_, err := s.db.Exec(
		`INSERT OR IGNORE INTO sync_idempotency (op_id, applied_at, response_json) VALUES (?, ?, ?)`,
		opID, ts, string(responseJSON),
	)
	return err
}

// PruneIdempotency removes idempotency records older than olderThan.
func (s *Store) PruneIdempotency(olderThan time.Duration) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	cutoff := s.now().Add(-olderThan).UTC().Format(syncpkg.FixedNanoLayout)
	_, err := s.db.Exec(`DELETE FROM sync_idempotency WHERE applied_at < ?`, cutoff)
	return err
}

// NoteLiveState captures the current on-disk state of one shared note for sync reconciliation.
type NoteLiveState struct {
	Path         string
	ContentHash  string
	VersionCount int
	UpdatedAt    string
}

type entityRow struct {
	fingerprint string
	rev         int64
	updatedAt   string
	deleted     bool
	syncRev     int64
}

func loadEntitiesExec(q sqlExecer, kind string) (map[string]entityRow, error) {
	rows, err := q.Query(
		`SELECT entity_id, fingerprint, rev, updated_at, deleted, sync_rev FROM sync_entities WHERE kind = ?`,
		kind,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := map[string]entityRow{}
	for rows.Next() {
		var id string
		var r entityRow
		var delInt int
		if err := rows.Scan(&id, &r.fingerprint, &r.rev, &r.updatedAt, &delInt, &r.syncRev); err != nil {
			return nil, err
		}
		r.deleted = delInt != 0
		out[id] = r
	}
	return out, rows.Err()
}

func upsertEntityExec(q sqlExecer, kind, id string, r entityRow) error {
	delInt := 0
	if r.deleted {
		delInt = 1
	}
	_, err := q.Exec(`INSERT INTO sync_entities (
		kind, entity_id, fingerprint, rev, updated_at, deleted, sync_rev
	) VALUES (?, ?, ?, ?, ?, ?, ?)
	ON CONFLICT(kind, entity_id) DO UPDATE SET
		fingerprint=excluded.fingerprint, rev=excluded.rev, updated_at=excluded.updated_at,
		deleted=excluded.deleted, sync_rev=excluded.sync_rev`,
		kind, id, r.fingerprint, r.rev, r.updatedAt, delInt, r.syncRev,
	)
	return err
}

// ReconcileNotes synchronizes live shared notes into sync_entities inside a single BEGIN IMMEDIATE transaction,
// bumping note rev and workspace cursor on changes and deletions.
func (s *Store) ReconcileNotes(live []NoteLiveState) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	nowStr := s.now().UTC().Format(time.RFC3339)
	return s.withImmediateTxLocked(func(q sqlExecer) error {
		prev, err := loadEntitiesExec(q, "note")
		if err != nil {
			return err
		}
		seen := make(map[string]bool, len(live))
		for _, n := range live {
			seen[n.Path] = true
			old, exists := prev[n.Path]
			if err := reconcileOneNoteExec(q, n, old, exists); err != nil {
				return err
			}
		}
		var gone []string
		for path, old := range prev {
			if !seen[path] && !old.deleted {
				gone = append(gone, path)
			}
		}
		slices.Sort(gone)
		for _, path := range gone {
			old := prev[path]
			syncRev, err := nextSyncRevExec(q)
			if err != nil {
				return err
			}
			old.deleted = true
			old.rev++
			old.updatedAt = nowStr
			old.syncRev = syncRev
			if err := upsertEntityExec(q, "note", path, old); err != nil {
				return err
			}
		}
		return nil
	})
}

func reconcileOneNoteExec(q sqlExecer, n NoteLiveState, old entityRow, exists bool) error {
	if exists && !old.deleted && old.fingerprint == n.ContentHash {
		return nil
	}
	rev := int64(max(1, n.VersionCount))
	if exists {
		rev = max(old.rev+1, rev)
	}
	syncRev, err := nextSyncRevExec(q)
	if err != nil {
		return err
	}
	return upsertEntityExec(q, "note", n.Path, entityRow{
		fingerprint: n.ContentHash,
		rev:         rev,
		updatedAt:   n.UpdatedAt,
		deleted:     false,
		syncRev:     syncRev,
	})
}

// SyncNoteRev reconciles one live shared note and returns its current monotonic integer revision.
func (s *Store) SyncNoteRev(n NoteLiveState) (int64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var rev int64
	err := s.withImmediateTxLocked(func(q sqlExecer) error {
		var old entityRow
		var delInt int
		err := q.QueryRow(
			`SELECT fingerprint, rev, updated_at, deleted, sync_rev FROM sync_entities WHERE kind = 'note' AND entity_id = ?`,
			n.Path,
		).Scan(&old.fingerprint, &old.rev, &old.updatedAt, &delInt, &old.syncRev)
		exists := err == nil
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		old.deleted = delInt != 0
		if exists && !old.deleted && old.fingerprint == n.ContentHash {
			rev = old.rev
			return nil
		}
		rev = int64(max(1, n.VersionCount))
		if exists {
			rev = max(old.rev+1, rev)
		}
		syncRev, err := nextSyncRevExec(q)
		if err != nil {
			return err
		}
		return upsertEntityExec(q, "note", n.Path, entityRow{
			fingerprint: n.ContentHash,
			rev:         rev,
			updatedAt:   n.UpdatedAt,
			deleted:     false,
			syncRev:     syncRev,
		})
	})
	return rev, err
}

// NotesSince returns all non-deleted notes when since == 0, or notes with sync_rev > since (including deletions).
func (s *Store) NotesSince(since int64) ([]syncpkg.NoteSyncItem, error) {
	return s.NotesSinceBounded(since, math.MaxInt64)
}

// NotesSinceBounded returns non-deleted notes with sync_rev <= maxRev (when since == 0)
// or notes with sync_rev > since AND sync_rev <= maxRev (including deletions).
func (s *Store) NotesSinceBounded(since, maxRev int64) ([]syncpkg.NoteSyncItem, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var rows *sql.Rows
	var err error
	if since <= 0 {
		rows, err = s.db.Query(
			`SELECT entity_id, rev, updated_at, deleted FROM sync_entities WHERE kind = 'note' AND deleted = 0 AND sync_rev <= ? ORDER BY entity_id ASC`,
			maxRev,
		)
	} else {
		rows, err = s.db.Query(
			`SELECT entity_id, rev, updated_at, deleted FROM sync_entities WHERE kind = 'note' AND sync_rev > ? AND sync_rev <= ? ORDER BY sync_rev ASC, entity_id ASC`,
			since, maxRev,
		)
	}
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []syncpkg.NoteSyncItem{}
	for rows.Next() {
		var item syncpkg.NoteSyncItem
		var delInt int
		if err := rows.Scan(&item.Path, &item.Rev, &item.UpdatedAt, &delInt); err != nil {
			return nil, err
		}
		item.Deleted = delInt != 0
		out = append(out, item)
	}
	return out, rows.Err()
}
