// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package syncstore

import (
	"database/sql"
	"errors"
	"math"
	"slices"
	"time"

	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
)

// NoteLiveState captures the current on-disk state of one shared note for sync reconciliation.
type NoteLiveState struct {
	Path         string
	ContentHash  string
	VersionCount int
	UpdatedAt    string
}

// LedgerEntry is one row in sync_ledger tracking an entity's revision, hash, deletion flag, and cursor watermark.
type LedgerEntry struct {
	EntityKind  string
	EntityID    string
	Rev         int64
	ContentHash string
	UpdatedAt   string
	Deleted     bool
	SyncRev     int64
}

func loadLedgerExec(q sqlExecer, kind string) (map[string]LedgerEntry, error) {
	rows, err := q.Query(
		`SELECT entity_id, rev, content_hash, updated_at, deleted, sync_rev FROM sync_ledger WHERE entity_kind = ?`,
		kind,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := map[string]LedgerEntry{}
	for rows.Next() {
		var r LedgerEntry
		var delInt int
		r.EntityKind = kind
		if err := rows.Scan(&r.EntityID, &r.Rev, &r.ContentHash, &r.UpdatedAt, &delInt, &r.SyncRev); err != nil {
			return nil, err
		}
		r.Deleted = delInt != 0
		out[r.EntityID] = r
	}
	return out, rows.Err()
}

func upsertLedgerExec(q sqlExecer, r LedgerEntry) error {
	delInt := 0
	if r.Deleted {
		delInt = 1
	}
	_, err := q.Exec(`INSERT INTO sync_ledger (
		entity_kind, entity_id, rev, content_hash, updated_at, deleted, sync_rev
	) VALUES (?, ?, ?, ?, ?, ?, ?)
	ON CONFLICT(entity_kind, entity_id) DO UPDATE SET
		rev=excluded.rev, content_hash=excluded.content_hash, updated_at=excluded.updated_at,
		deleted=excluded.deleted, sync_rev=excluded.sync_rev`,
		r.EntityKind, r.EntityID, r.Rev, r.ContentHash, r.UpdatedAt, delInt, r.SyncRev,
	)
	return err
}

// ReconcileNotes synchronizes live shared notes into sync_ledger inside a single BEGIN IMMEDIATE transaction,
// bumping note rev and workspace cursor on changes and deletions.
func (s *Store) ReconcileNotes(live []NoteLiveState) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	nowStr := s.now().UTC().Format(time.RFC3339)
	return s.withImmediateTxLocked(func(q sqlExecer) error {
		prev, err := loadLedgerExec(q, "note")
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
		return markDeletedNotesExec(q, prev, seen, nowStr)
	})
}

func reconcileOneNoteExec(q sqlExecer, n NoteLiveState, old LedgerEntry, exists bool) error {
	if exists && !old.Deleted && old.ContentHash == n.ContentHash {
		return nil
	}
	rev := int64(max(1, n.VersionCount))
	if exists {
		rev = max(old.Rev+1, rev)
	}
	syncRev, err := nextCursorExec(q)
	if err != nil {
		return err
	}
	return upsertLedgerExec(q, LedgerEntry{
		EntityKind:  "note",
		EntityID:    n.Path,
		Rev:         rev,
		ContentHash: n.ContentHash,
		UpdatedAt:   n.UpdatedAt,
		Deleted:     false,
		SyncRev:     syncRev,
	})
}

func markDeletedNotesExec(q sqlExecer, prev map[string]LedgerEntry, seen map[string]bool, nowStr string) error {
	var gone []string
	for path, old := range prev {
		if !seen[path] && !old.Deleted {
			gone = append(gone, path)
		}
	}
	slices.Sort(gone)
	for _, path := range gone {
		old := prev[path]
		syncRev, err := nextCursorExec(q)
		if err != nil {
			return err
		}
		old.Deleted = true
		old.Rev++
		old.UpdatedAt = nowStr
		old.SyncRev = syncRev
		if err := upsertLedgerExec(q, old); err != nil {
			return err
		}
	}
	return nil
}

// SyncNoteRev reconciles one live shared note and returns its current monotonic integer revision.
func (s *Store) SyncNoteRev(n NoteLiveState) (int64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var rev int64
	err := s.withImmediateTxLocked(func(q sqlExecer) error {
		var old LedgerEntry
		var delInt int
		err := q.QueryRow(
			`SELECT rev, content_hash, updated_at, deleted, sync_rev FROM sync_ledger WHERE entity_kind = 'note' AND entity_id = ?`,
			n.Path,
		).Scan(&old.Rev, &old.ContentHash, &old.UpdatedAt, &delInt, &old.SyncRev)
		exists := err == nil
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		old.Deleted = delInt != 0
		if exists && !old.Deleted && old.ContentHash == n.ContentHash {
			rev = old.Rev
			return nil
		}
		rev = int64(max(1, n.VersionCount))
		if exists {
			rev = max(old.Rev+1, rev)
		}
		syncRev, err := nextCursorExec(q)
		if err != nil {
			return err
		}
		return upsertLedgerExec(q, LedgerEntry{
			EntityKind:  "note",
			EntityID:    n.Path,
			Rev:         rev,
			ContentHash: n.ContentHash,
			UpdatedAt:   n.UpdatedAt,
			Deleted:     false,
			SyncRev:     syncRev,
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
			`SELECT entity_id, rev, updated_at, deleted FROM sync_ledger WHERE entity_kind = 'note' AND deleted = 0 AND sync_rev <= ? ORDER BY entity_id ASC`,
			maxRev,
		)
	} else {
		rows, err = s.db.Query(
			`SELECT entity_id, rev, updated_at, deleted FROM sync_ledger WHERE entity_kind = 'note' AND sync_rev > ? AND sync_rev <= ? ORDER BY sync_rev ASC, entity_id ASC`,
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

// ReconcileEntities tracks content hashes for an entity kind in a single BEGIN IMMEDIATE tx,
// emits deleted = 1 tombstones for removed entities, and returns live entity_id -> sync_rev.
func (s *Store) ReconcileEntities(kind string, live map[string]string) (map[string]int64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	nowStr := s.now().UTC().Format(time.RFC3339)
	revs := make(map[string]int64, len(live))
	err := s.withImmediateTxLocked(func(q sqlExecer) error {
		prev, err := loadLedgerExec(q, kind)
		if err != nil {
			return err
		}
		ids := make([]string, 0, len(live))
		for id := range live {
			ids = append(ids, id)
		}
		slices.Sort(ids)
		for _, id := range ids {
			fp := live[id]
			old, exists := prev[id]
			if exists && !old.Deleted && old.ContentHash == fp {
				revs[id] = old.SyncRev
				continue
			}
			syncRev, err := nextCursorExec(q)
			if err != nil {
				return err
			}
			err = upsertLedgerExec(q, LedgerEntry{
				EntityKind:  kind,
				EntityID:    id,
				Rev:         old.Rev + 1,
				ContentHash: fp,
				UpdatedAt:   nowStr,
				Deleted:     false,
				SyncRev:     syncRev,
			})
			if err != nil {
				return err
			}
			revs[id] = syncRev
		}
		return markDeletedEntitiesExec(q, prev, live, nowStr)
	})
	if err != nil {
		return nil, err
	}
	return revs, nil
}

func markDeletedEntitiesExec(q sqlExecer, prev map[string]LedgerEntry, live map[string]string, nowStr string) error {
	var gone []string
	for id, old := range prev {
		if _, ok := live[id]; !ok && !old.Deleted {
			gone = append(gone, id)
		}
	}
	slices.Sort(gone)
	for _, id := range gone {
		old := prev[id]
		syncRev, err := nextCursorExec(q)
		if err != nil {
			return err
		}
		old.Deleted = true
		old.Rev++
		old.UpdatedAt = nowStr
		old.SyncRev = syncRev
		if err := upsertLedgerExec(q, old); err != nil {
			return err
		}
	}
	return nil
}

// EntitiesSince returns live entity_id -> sync_rev and deleted entity IDs with sync_rev > since.
func (s *Store) EntitiesSince(kind string, since int64) (map[string]int64, []string, error) {
	return s.EntitiesSinceBounded(kind, since, math.MaxInt64)
}

// EntitiesSinceBounded returns live entity_id -> sync_rev and deleted entity IDs bounded by sync_rev <= maxRev.
func (s *Store) EntitiesSinceBounded(kind string, since, maxRev int64) (map[string]int64, []string, error) {
	liveRevs, deletedEntries, err := s.EntityDeltasBounded(kind, since, maxRev)
	if err != nil {
		return nil, nil, err
	}
	deletedIDs := make([]string, 0, len(deletedEntries))
	for _, entry := range deletedEntries {
		deletedIDs = append(deletedIDs, entry.EntityID)
	}
	return liveRevs, deletedIDs, nil
}

// EntityDeltasBounded returns live entity_id -> sync_rev and full deleted LedgerEntry rows bounded by maxRev.
func (s *Store) EntityDeltasBounded(kind string, since, maxRev int64) (map[string]int64, []LedgerEntry, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var (
		rows *sql.Rows
		err  error
	)
	if since <= 0 {
		rows, err = s.db.Query(
			`SELECT entity_id, rev, content_hash, updated_at, deleted, sync_rev FROM sync_ledger WHERE entity_kind = ? AND deleted = 0 AND sync_rev <= ? ORDER BY sync_rev ASC, entity_id ASC`,
			kind, maxRev,
		)
	} else {
		rows, err = s.db.Query(
			`SELECT entity_id, rev, content_hash, updated_at, deleted, sync_rev FROM sync_ledger WHERE entity_kind = ? AND sync_rev > ? AND sync_rev <= ? ORDER BY sync_rev ASC, entity_id ASC`,
			kind, since, maxRev,
		)
	}
	if err != nil {
		return nil, nil, err
	}
	defer rows.Close()
	liveRevs := map[string]int64{}
	var deleted []LedgerEntry
	for rows.Next() {
		var e LedgerEntry
		var delInt int
		e.EntityKind = kind
		if err := rows.Scan(&e.EntityID, &e.Rev, &e.ContentHash, &e.UpdatedAt, &delInt, &e.SyncRev); err != nil {
			return nil, nil, err
		}
		e.Deleted = delInt != 0
		if e.Deleted {
			deleted = append(deleted, e)
		} else {
			liveRevs[e.EntityID] = e.SyncRev
		}
	}
	return liveRevs, deleted, rows.Err()
}

// LiveEntityRevs returns the current sync_rev for all non-deleted rows of kind.
func (s *Store) LiveEntityRevs(kind string) (map[string]int64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rows, err := s.db.Query(
		`SELECT entity_id, sync_rev FROM sync_ledger WHERE entity_kind = ? AND deleted = 0`,
		kind,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := map[string]int64{}
	for rows.Next() {
		var id string
		var rev int64
		if err := rows.Scan(&id, &rev); err != nil {
			return nil, err
		}
		out[id] = rev
	}
	return out, rows.Err()
}
