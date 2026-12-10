// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package todos

import (
	"database/sql"
	"errors"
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
	return s.readSyncCursorLocked()
}

// SyncTodosSince returns either the full non-deleted snapshot (when since == 0)
// or all shared todos with sync_rev > since including soft-delete tombstones.
func (s *Store) SyncTodosSince(since int64) ([]Todo, int64, error) {
	if since <= 0 {
		all, _, err := s.collectAllShared()
		if err != nil {
			return nil, 0, err
		}
		sortTodos(all)
		cur, err := s.SyncCursor()
		if err != nil {
			return nil, 0, err
		}
		return all, cur, nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	rows, err := s.db.Query(
		`SELECT `+selectTodoCols+` FROM todos WHERE scope != ? AND sync_rev > ? ORDER BY sync_rev ASC, id ASC`,
		ScopeLocal, since,
	)
	if err != nil {
		return nil, 0, err
	}
	defer rows.Close()
	out := []Todo{}
	for rows.Next() {
		r, err := scanStoredRow(rows, now)
		if err != nil {
			return nil, 0, err
		}
		out = append(out, r.todo)
	}
	if err := rows.Err(); err != nil {
		return nil, 0, err
	}
	cur, err := s.readSyncCursorLocked()
	return out, cur, err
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

// ReconcileNotes synchronizes live shared notes into sync_entities inside a single SQLite transaction,
// bumping note rev and workspace cursor on changes and deletions.
func (s *Store) ReconcileNotes(live []NoteLiveState) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	prev, err := loadEntitiesExec(tx, "note")
	if err != nil {
		return err
	}
	nowStr := s.now().UTC().Format(time.RFC3339)
	seen := make(map[string]bool, len(live))
	for _, n := range live {
		seen[n.Path] = true
		old, exists := prev[n.Path]
		if err := reconcileOneNoteExec(tx, n, old, exists); err != nil {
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
		syncRev, err := nextSyncRevExec(tx)
		if err != nil {
			return err
		}
		old.deleted = true
		old.rev++
		old.updatedAt = nowStr
		old.syncRev = syncRev
		if err := upsertEntityExec(tx, "note", path, old); err != nil {
			return err
		}
	}
	return tx.Commit()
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
	var old entityRow
	var delInt int
	err := s.db.QueryRow(
		`SELECT fingerprint, rev, updated_at, deleted, sync_rev FROM sync_entities WHERE kind = 'note' AND entity_id = ?`,
		n.Path,
	).Scan(&old.fingerprint, &old.rev, &old.updatedAt, &delInt, &old.syncRev)
	exists := err == nil
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return 0, err
	}
	old.deleted = delInt != 0
	if exists && !old.deleted && old.fingerprint == n.ContentHash {
		return old.rev, nil
	}
	rev := int64(max(1, n.VersionCount))
	if exists {
		rev = max(old.rev+1, rev)
	}
	syncRev, err := s.nextSyncRevLocked()
	if err != nil {
		return 0, err
	}
	err = upsertEntityExec(s.db, "note", n.Path, entityRow{
		fingerprint: n.ContentHash,
		rev:         rev,
		updatedAt:   n.UpdatedAt,
		deleted:     false,
		syncRev:     syncRev,
	})
	return rev, err
}

// NotesSince returns all non-deleted notes when since == 0, or notes with sync_rev > since (including deletions).
func (s *Store) NotesSince(since int64) ([]syncpkg.NoteSyncItem, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var rows *sql.Rows
	var err error
	if since <= 0 {
		rows, err = s.db.Query(
			`SELECT entity_id, rev, updated_at, deleted FROM sync_entities WHERE kind = 'note' AND deleted = 0 ORDER BY entity_id ASC`,
		)
	} else {
		rows, err = s.db.Query(
			`SELECT entity_id, rev, updated_at, deleted FROM sync_entities WHERE kind = 'note' AND sync_rev > ? ORDER BY sync_rev ASC, entity_id ASC`,
			since,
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

// ReconcileEntitySet tracks fingerprints for non-todo entity kinds (documents, chats) in a single SQLite transaction,
// emits deleted = 1 tombstones for removed entities, and returns live entity_id -> sync_rev.
func (s *Store) ReconcileEntitySet(kind string, live map[string]string) (map[string]int64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	tx, err := s.db.Begin()
	if err != nil {
		return nil, err
	}
	defer tx.Rollback()
	prev, err := loadEntitiesExec(tx, kind)
	if err != nil {
		return nil, err
	}
	ids := make([]string, 0, len(live))
	for id := range live {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	nowStr := s.now().UTC().Format(time.RFC3339)
	revs := make(map[string]int64, len(live))
	for _, id := range ids {
		fp := live[id]
		old, exists := prev[id]
		if exists && !old.deleted && old.fingerprint == fp {
			revs[id] = old.syncRev
			continue
		}
		syncRev, err := nextSyncRevExec(tx)
		if err != nil {
			return nil, err
		}
		err = upsertEntityExec(tx, kind, id, entityRow{
			fingerprint: fp,
			rev:         old.rev + 1,
			updatedAt:   nowStr,
			deleted:     false,
			syncRev:     syncRev,
		})
		if err != nil {
			return nil, err
		}
		revs[id] = syncRev
	}
	if err := markDeletedEntitiesExec(tx, kind, prev, live, nowStr); err != nil {
		return nil, err
	}
	if err := tx.Commit(); err != nil {
		return nil, err
	}
	return revs, nil
}

func markDeletedEntitiesExec(tx *sql.Tx, kind string, prev map[string]entityRow, live map[string]string, nowStr string) error {
	var gone []string
	for id, old := range prev {
		if _, ok := live[id]; !ok && !old.deleted {
			gone = append(gone, id)
		}
	}
	slices.Sort(gone)
	for _, id := range gone {
		old := prev[id]
		syncRev, err := nextSyncRevExec(tx)
		if err != nil {
			return err
		}
		old.deleted = true
		old.rev++
		old.updatedAt = nowStr
		old.syncRev = syncRev
		if err := upsertEntityExec(tx, kind, id, old); err != nil {
			return err
		}
	}
	return nil
}

// EntitiesSince returns live entity_id -> sync_rev and deleted entity IDs with sync_rev > since.
func (s *Store) EntitiesSince(kind string, since int64) (map[string]int64, []string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rows, err := s.db.Query(
		`SELECT entity_id, deleted, sync_rev FROM sync_entities WHERE kind = ? AND sync_rev > ? ORDER BY sync_rev ASC, entity_id ASC`,
		kind, since,
	)
	if err != nil {
		return nil, nil, err
	}
	defer rows.Close()
	liveRevs := map[string]int64{}
	var deletedIDs []string
	for rows.Next() {
		var id string
		var delInt int
		var rev int64
		if err := rows.Scan(&id, &delInt, &rev); err != nil {
			return nil, nil, err
		}
		if delInt != 0 {
			deletedIDs = append(deletedIDs, id)
		} else {
			liveRevs[id] = rev
		}
	}
	return liveRevs, deletedIDs, rows.Err()
}
