// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package todos

import (
	"context"
	"crypto/rand"
	"database/sql"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

const (
	syncKindVirtualTodo = "virtual_todo"
	metaWorkspaceEpoch  = "workspace_epoch"
)

type virtualSyncState struct {
	initialized   bool
	notesPtr      *notes.Store
	notesGen      uint64
	docsPtr       *documents.Store
	docsGen       uint64
	lastReconcile time.Time
}

type connExecer struct {
	conn *sql.Conn
}

func (c connExecer) Query(query string, args ...any) (*sql.Rows, error) {
	return c.conn.QueryContext(context.Background(), query, args...)
}

func (c connExecer) QueryRow(query string, args ...any) *sql.Row {
	return c.conn.QueryRowContext(context.Background(), query, args...)
}

func (c connExecer) Exec(query string, args ...any) (sql.Result, error) {
	return c.conn.ExecContext(context.Background(), query, args...)
}

// withImmediateTxLocked executes fn inside a single SQLite BEGIN IMMEDIATE transaction on a dedicated connection.
func (s *Store) withImmediateTxLocked(fn func(q sqlExecer) error) error {
	ctx := context.Background()
	conn, err := s.db.Conn(ctx)
	if err != nil {
		return err
	}
	defer func() { _ = conn.Close() }()
	if _, err := conn.ExecContext(ctx, "BEGIN IMMEDIATE"); err != nil {
		return err
	}
	if err := fn(connExecer{conn: conn}); err != nil {
		_, _ = conn.ExecContext(ctx, "ROLLBACK")
		return err
	}
	if _, err := conn.ExecContext(ctx, "COMMIT"); err != nil {
		_, _ = conn.ExecContext(ctx, "ROLLBACK")
		return err
	}
	return nil
}

func newUUIDv4() (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:16]), nil
}

// WorkspaceEpoch returns the persisted workspace epoch UUID from sync_meta, creating one if absent.
func (s *Store) WorkspaceEpoch() (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var val string
	err := s.db.QueryRow(`SELECT value FROM sync_meta WHERE key = ?`, metaWorkspaceEpoch).Scan(&val)
	if err == nil && strings.TrimSpace(val) != "" {
		return strings.TrimSpace(val), nil
	}
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return "", err
	}
	fresh, err := newUUIDv4()
	if err != nil {
		return "", err
	}
	if err := s.withImmediateTxLocked(func(q sqlExecer) error {
		if _, err := q.Exec(
			`INSERT OR IGNORE INTO sync_meta (key, value) VALUES (?, ?)`,
			metaWorkspaceEpoch, fresh,
		); err != nil {
			return err
		}
		return q.QueryRow(`SELECT value FROM sync_meta WHERE key = ?`, metaWorkspaceEpoch).Scan(&val)
	}); err != nil {
		return "", err
	}
	return strings.TrimSpace(val), nil
}

// RotateWorkspaceEpoch replaces workspace_epoch in sync_meta with a new random UUIDv4.
func (s *Store) RotateWorkspaceEpoch() (string, error) {
	fresh, err := newUUIDv4()
	if err != nil {
		return "", err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	err = s.withImmediateTxLocked(func(q sqlExecer) error {
		_, err := q.Exec(
			`INSERT INTO sync_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value`,
			metaWorkspaceEpoch, fresh,
		)
		return err
	})
	return fresh, err
}

func (s *Store) invalidateVirtSyncLocked() {
	s.virtSync.initialized = false
}

func (s *Store) virtualSyncNeededLocked(force bool, now time.Time) (bool, *notes.Store, *documents.Store, uint64, uint64) {
	ns, ds := s.notes, s.docs
	var ng, dg uint64
	if ns != nil {
		ng = ns.Gen()
	}
	if ds != nil {
		dg = ds.Gen()
	}
	needed := force || !s.virtSync.initialized ||
		(ns != nil && s.noteRescanDueLocked(now)) ||
		s.virtSync.notesPtr != ns || s.virtSync.notesGen != ng ||
		s.virtSync.docsPtr != ds || s.virtSync.docsGen != dg
	return needed, ns, ds, ng, dg
}

// reconcileVirtualTodos syncs live note checkboxes and document deadlines into sync_entities
// whenever notes.Gen() or docs.Gen() advances, the disk rescan TTL elapses, or force is set.
func (s *Store) reconcileVirtualTodos(force bool) error {
	s.virtReconcileMu.Lock()
	defer s.virtReconcileMu.Unlock()

	s.mu.Lock()
	now := s.now()
	needed, ns, ds, ng, dg := s.virtualSyncNeededLocked(force, now)
	s.mu.Unlock()
	if !needed {
		return nil
	}
	liveNotes, err := s.scanNoteTodosForce(ns, now, true)
	if err != nil {
		return err
	}
	liveDocs, err := scanDocumentTodos(ds, now)
	if err != nil {
		return err
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	stored, err := s.loadStoredLocked(now)
	if err != nil {
		return err
	}
	byID := make(map[string]storedRow, len(stored))
	for _, r := range stored {
		byID[r.todo.ID] = r
	}
	liveFPs := map[string]string{}
	for _, nt := range liveNotes {
		if merged, ok := mergeVirtual(nt, byID[nt.ID], true, now); ok {
			liveFPs[merged.ID] = virtualTodoFingerprint(merged)
		}
	}
	for _, dt := range liveDocs {
		if merged, ok := mergeVirtual(dt, byID[dt.ID], false, now); ok {
			liveFPs[merged.ID] = virtualTodoFingerprint(merged)
		}
	}
	nowStr := now.UTC().Format(time.RFC3339)
	if s.sync != nil {
		if _, err := s.sync.ReconcileEntities(syncKindVirtualTodo, liveFPs); err != nil {
			return err
		}
	} else if err := s.reconcileEntitySetLocked(syncKindVirtualTodo, liveFPs, nowStr); err != nil {
		return err
	}
	if s.notes == ns && s.docs == ds {
		s.virtSync = virtualSyncState{initialized: true, notesPtr: ns, notesGen: ng, docsPtr: ds, docsGen: dg, lastReconcile: now}
	}
	return nil
}

func virtualTodoFingerprint(t Todo) string {
	return fmt.Sprintf("%s|%s|%s|%t|%s|%s|%s|%d|%s|%s|%s",
		t.Title, t.DueDate, t.ListName, t.Done, t.SourceRef, t.SourceLabel, t.Excerpt,
		t.Priority, t.Notes, t.SortKey, marshalSubtasks(t.Subtasks),
	)
}

func (s *Store) reconcileEntitySetLocked(kind string, live map[string]string, nowStr string) error {
	return s.withImmediateTxLocked(func(q sqlExecer) error {
		prev, err := loadEntitiesExec(q, kind)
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
			if exists && !old.deleted && old.fingerprint == fp {
				continue
			}
			syncRev, err := nextSyncRevExec(q)
			if err != nil {
				return err
			}
			if err := upsertEntityExec(q, kind, id, entityRow{
				fingerprint: fp,
				rev:         old.rev + 1,
				updatedAt:   nowStr,
				deleted:     false,
				syncRev:     syncRev,
			}); err != nil {
				return err
			}
		}
		return markDeletedEntitiesExec(q, kind, prev, live, nowStr)
	})
}

type deletedEntityInfo struct {
	id        string
	updatedAt string
	syncRev   int64
}

func (s *Store) virtualTodoDeltasLocked(since, maxRev int64) (map[string]int64, []deletedEntityInfo, error) {
	if s.sync != nil {
		liveRevs, deletedEntries, err := s.sync.EntityDeltasBounded(syncKindVirtualTodo, since, maxRev)
		if err != nil {
			return nil, nil, err
		}
		gone := make([]deletedEntityInfo, 0, len(deletedEntries))
		for _, e := range deletedEntries {
			gone = append(gone, deletedEntityInfo{id: e.EntityID, updatedAt: e.UpdatedAt, syncRev: e.SyncRev})
		}
		return liveRevs, gone, nil
	}
	rows, err := s.db.Query(
		`SELECT entity_id, deleted, updated_at, sync_rev FROM sync_entities WHERE kind = ? AND sync_rev > ? AND sync_rev <= ? ORDER BY sync_rev ASC, entity_id ASC`,
		syncKindVirtualTodo, since, maxRev,
	)
	if err != nil {
		return nil, nil, err
	}
	defer rows.Close()
	liveRevs := map[string]int64{}
	var gone []deletedEntityInfo
	for rows.Next() {
		var id, updatedAt string
		var delInt int
		var rev int64
		if err := rows.Scan(&id, &delInt, &updatedAt, &rev); err != nil {
			return nil, nil, err
		}
		if delInt != 0 {
			gone = append(gone, deletedEntityInfo{id: id, updatedAt: updatedAt, syncRev: rev})
		} else {
			liveRevs[id] = rev
		}
	}
	return liveRevs, gone, rows.Err()
}

func (s *Store) liveVirtualTodoRevsLocked() (map[string]int64, error) {
	if s.sync != nil {
		return s.sync.LiveEntityRevs(syncKindVirtualTodo)
	}
	rows, err := s.db.Query(
		`SELECT entity_id, sync_rev FROM sync_entities WHERE kind = ? AND deleted = 0`,
		syncKindVirtualTodo,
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

func (s *Store) mergeVirtualDeltas(outMap map[string]Todo, liveRevs map[string]int64, gone []deletedEntityInfo, now time.Time) error {
	if len(liveRevs) > 0 {
		if err := s.mergeLiveVirtualDeltas(outMap, liveRevs, now); err != nil {
			return err
		}
	}
	for _, g := range gone {
		if existing, ok := outMap[g.id]; ok && existing.DeletedAt != "" {
			continue
		}
		kind := SourceDoc
		if strings.HasPrefix(g.id, "note:") {
			kind = SourceNote
		}
		delAt := g.updatedAt
		if delAt == "" {
			delAt = now.UTC().Format(time.RFC3339)
		}
		outMap[g.id] = Todo{
			ID: g.id, SourceKind: kind, Scope: ScopeShared, Subtasks: []Subtask{},
			DeletedAt: delAt, SyncRev: g.syncRev, UpdatedAt: now,
		}
	}
	return nil
}

func (s *Store) mergeLiveVirtualDeltas(outMap map[string]Todo, liveRevs map[string]int64, now time.Time) error {
	s.mu.Lock()
	ns, ds := s.notes, s.docs
	stored, err := s.loadStoredLocked(now)
	s.mu.Unlock()
	if err != nil {
		return err
	}
	byID := make(map[string]storedRow, len(stored))
	for _, r := range stored {
		byID[r.todo.ID] = r
	}
	liveNotes, err := s.scanNoteTodos(ns, now)
	if err != nil {
		return err
	}
	mergeLiveVirtualSlice(outMap, liveNotes, liveRevs, byID, true, now)
	liveDocs, err := scanDocumentTodos(ds, now)
	if err != nil {
		return err
	}
	mergeLiveVirtualSlice(outMap, liveDocs, liveRevs, byID, false, now)
	return nil
}

func mergeLiveVirtualSlice(outMap map[string]Todo, items []Todo, liveRevs map[string]int64, byID map[string]storedRow, doneFromLive bool, now time.Time) {
	for _, item := range items {
		if rev, ok := liveRevs[item.ID]; ok {
			if merged, vis := mergeVirtual(item, byID[item.ID], doneFromLive, now); vis {
				merged.SyncRev = max(merged.SyncRev, rev)
				outMap[merged.ID] = merged
			}
		}
	}
}

// ReconcileEntitySet tracks fingerprints for non-todo entity kinds (documents, chats) in a single BEGIN IMMEDIATE tx,
// emits deleted = 1 tombstones for removed entities, and returns live entity_id -> sync_rev.
func (s *Store) ReconcileEntitySet(kind string, live map[string]string) (map[string]int64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	nowStr := s.now().UTC().Format(time.RFC3339)
	revs := make(map[string]int64, len(live))
	err := s.withImmediateTxLocked(func(q sqlExecer) error {
		prev, err := loadEntitiesExec(q, kind)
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
			if exists && !old.deleted && old.fingerprint == fp {
				revs[id] = old.syncRev
				continue
			}
			syncRev, err := nextSyncRevExec(q)
			if err != nil {
				return err
			}
			err = upsertEntityExec(q, kind, id, entityRow{
				fingerprint: fp,
				rev:         old.rev + 1,
				updatedAt:   nowStr,
				deleted:     false,
				syncRev:     syncRev,
			})
			if err != nil {
				return err
			}
			revs[id] = syncRev
		}
		return markDeletedEntitiesExec(q, kind, prev, live, nowStr)
	})
	if err != nil {
		return nil, err
	}
	return revs, nil
}

func markDeletedEntitiesExec(q sqlExecer, kind string, prev map[string]entityRow, live map[string]string, nowStr string) error {
	var gone []string
	for id, old := range prev {
		if _, ok := live[id]; !ok && !old.deleted {
			gone = append(gone, id)
		}
	}
	slices.Sort(gone)
	for _, id := range gone {
		old := prev[id]
		syncRev, err := nextSyncRevExec(q)
		if err != nil {
			return err
		}
		old.deleted = true
		old.rev++
		old.updatedAt = nowStr
		old.syncRev = syncRev
		if err := upsertEntityExec(q, kind, id, old); err != nil {
			return err
		}
	}
	return nil
}

// EntitiesSince returns live entity_id -> sync_rev and deleted entity IDs with sync_rev > since.
func (s *Store) EntitiesSince(kind string, since int64) (map[string]int64, []string, error) {
	return s.EntitiesSinceBounded(kind, since, math.MaxInt64)
}

// EntitiesSinceBounded returns live entity_id -> sync_rev and deleted entity IDs bounded by sync_rev <= maxRev
// (and sync_rev > since when since > 0; non-deleted rows with sync_rev <= maxRev when since <= 0).
func (s *Store) EntitiesSinceBounded(kind string, since, maxRev int64) (map[string]int64, []string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var (
		rows *sql.Rows
		err  error
	)
	if since <= 0 {
		rows, err = s.db.Query(
			`SELECT entity_id, deleted, sync_rev FROM sync_entities WHERE kind = ? AND deleted = 0 AND sync_rev <= ? ORDER BY sync_rev ASC, entity_id ASC`,
			kind, maxRev,
		)
	} else {
		rows, err = s.db.Query(
			`SELECT entity_id, deleted, sync_rev FROM sync_entities WHERE kind = ? AND sync_rev > ? AND sync_rev <= ? ORDER BY sync_rev ASC, entity_id ASC`,
			kind, since, maxRev,
		)
	}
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
