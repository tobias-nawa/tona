// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package syncstore

import (
	"database/sql"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/migrate"
)

// ImportLegacyTodosDB performs a one-time idempotent import of sync metadata, idempotency entries,
// and entity revision rows from an existing legacy todos.db into sync.db.
func (s *Store) ImportLegacyTodosDB(legacyTodosPath string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	done, err := s.isLegacyImportedLocked()
	if err != nil || done {
		return err
	}
	info, err := os.Stat(legacyTodosPath)
	if errors.Is(err, os.ErrNotExist) {
		return s.markLegacyImportedLocked()
	}
	if err != nil || !info.Mode().IsRegular() {
		return err
	}
	src, err := migrate.OpenSQLite(legacyTodosPath, migrate.OpenOptions{
		Pragmas:      []string{"busy_timeout(5000)", "query_only(ON)"},
		MaxOpenConns: 1,
	}, nil)
	if err != nil {
		return fmt.Errorf("open legacy todos.db for sync import: %w", err)
	}
	defer func() { _ = src.Close() }()

	snap, err := readLegacySnapshot(src)
	if err != nil {
		return err
	}
	return s.applyLegacySnapshotLocked(snap)
}

func (s *Store) isLegacyImportedLocked() (bool, error) {
	var val string
	err := s.db.QueryRow(`SELECT value FROM sync_meta WHERE key = ?`, metaLegacyTodosImported).Scan(&val)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return val == "1", nil
}

func (s *Store) markLegacyImportedLocked() error {
	return s.withImmediateTxLocked(func(q sqlExecer) error {
		_, err := q.Exec(
			`INSERT INTO sync_meta (key, value) VALUES (?, '1') ON CONFLICT(key) DO UPDATE SET value = '1'`,
			metaLegacyTodosImported,
		)
		return err
	})
}

type legacyIdempotencyRow struct {
	opID         string
	appliedAt    string
	responseJSON string
}

type legacySnapshot struct {
	epoch       string
	cursor      int64
	idempotency []legacyIdempotencyRow
	ledger      []LedgerEntry
}

func hasTable(db *sql.DB, name string) (bool, error) {
	var count int
	err := db.QueryRow(`SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?`, name).Scan(&count)
	return count > 0, err
}

func readLegacySnapshot(src *sql.DB) (legacySnapshot, error) {
	var snap legacySnapshot
	if err := readLegacyMeta(src, &snap); err != nil {
		return snap, err
	}
	if err := readLegacyMaxTodoRev(src, &snap); err != nil {
		return snap, err
	}
	if err := readLegacyIdempotency(src, &snap); err != nil {
		return snap, err
	}
	if err := readLegacyEntities(src, &snap); err != nil {
		return snap, err
	}
	return snap, nil
}

func readLegacyMeta(src *sql.DB, snap *legacySnapshot) error {
	ok, err := hasTable(src, "sync_meta")
	if err != nil || !ok {
		return err
	}
	var ep string
	if err := src.QueryRow(`SELECT value FROM sync_meta WHERE key = ?`, metaWorkspaceEpoch).Scan(&ep); err == nil {
		snap.epoch = strings.TrimSpace(ep)
	}
	var seqStr string
	if err := src.QueryRow(`SELECT value FROM sync_meta WHERE key = 'seq'`).Scan(&seqStr); err == nil {
		if seq, pErr := strconv.ParseInt(strings.TrimSpace(seqStr), 10, 64); pErr == nil && seq > snap.cursor {
			snap.cursor = seq
		}
	}
	return nil
}

func readLegacyMaxTodoRev(src *sql.DB, snap *legacySnapshot) error {
	ok, err := hasTable(src, "todos")
	if err != nil || !ok {
		return err
	}
	var hasCol int
	if err := src.QueryRow(`SELECT COUNT(*) FROM pragma_table_info('todos') WHERE name = 'sync_rev'`).Scan(&hasCol); err != nil || hasCol == 0 {
		return err
	}
	var maxRev int64
	if err := src.QueryRow(`SELECT COALESCE(MAX(sync_rev), 0) FROM todos`).Scan(&maxRev); err != nil {
		return err
	}
	if maxRev > snap.cursor {
		snap.cursor = maxRev
	}
	return nil
}

func readLegacyIdempotency(src *sql.DB, snap *legacySnapshot) error {
	ok, err := hasTable(src, "sync_idempotency")
	if err != nil || !ok {
		return err
	}
	rows, err := src.Query(`SELECT op_id, applied_at, response_json FROM sync_idempotency`)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var r legacyIdempotencyRow
		if err := rows.Scan(&r.opID, &r.appliedAt, &r.responseJSON); err != nil {
			return err
		}
		snap.idempotency = append(snap.idempotency, r)
	}
	return rows.Err()
}

func readLegacyEntities(src *sql.DB, snap *legacySnapshot) error {
	ok, err := hasTable(src, "sync_entities")
	if err != nil || !ok {
		return err
	}
	rows, err := src.Query(`SELECT kind, entity_id, fingerprint, rev, updated_at, deleted, sync_rev FROM sync_entities`)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var e LedgerEntry
		var delInt int
		if err := rows.Scan(&e.EntityKind, &e.EntityID, &e.ContentHash, &e.Rev, &e.UpdatedAt, &delInt, &e.SyncRev); err != nil {
			return err
		}
		e.Deleted = delInt != 0
		if e.SyncRev > snap.cursor {
			snap.cursor = e.SyncRev
		}
		snap.ledger = append(snap.ledger, e)
	}
	return rows.Err()
}

func (s *Store) applyLegacySnapshotLocked(snap legacySnapshot) error {
	return s.withImmediateTxLocked(func(q sqlExecer) error {
		cur, err := readCursorExec(q)
		if err != nil {
			return err
		}
		if snap.cursor > cur {
			if err := writeCursorExec(q, snap.cursor); err != nil {
				return err
			}
		}
		if snap.epoch != "" {
			if _, err := q.Exec(
				`INSERT OR IGNORE INTO sync_meta (key, value) VALUES (?, ?)`,
				metaWorkspaceEpoch, snap.epoch,
			); err != nil {
				return err
			}
		}
		for _, r := range snap.idempotency {
			if _, err := q.Exec(
				`INSERT OR IGNORE INTO sync_idempotency (op_id, applied_at, response_json) VALUES (?, ?, ?)`,
				r.opID, r.appliedAt, r.responseJSON,
			); err != nil {
				return err
			}
		}
		for _, e := range snap.ledger {
			delInt := 0
			if e.Deleted {
				delInt = 1
			}
			if _, err := q.Exec(`INSERT OR IGNORE INTO sync_ledger (
				entity_kind, entity_id, rev, content_hash, updated_at, deleted, sync_rev
			) VALUES (?, ?, ?, ?, ?, ?, ?)`,
				e.EntityKind, e.EntityID, e.Rev, e.ContentHash, e.UpdatedAt, delInt, e.SyncRev,
			); err != nil {
				return err
			}
		}
		_, err = q.Exec(
			`INSERT INTO sync_meta (key, value) VALUES (?, '1') ON CONFLICT(key) DO UPDATE SET value = '1'`,
			metaLegacyTodosImported,
		)
		return err
	})
}
