// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

// Package syncstore persists workspace-wide offline sync state in sync.db:
// monotonic cursor, workspace epoch, idempotency cache, and generic entity revision ledger.
package syncstore

import (
	"context"
	"crypto/rand"
	"database/sql"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tobias-nawa/tona/app/internal/migrate"
	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
)

const (
	metaCursor              = "cursor"
	metaWorkspaceEpoch      = "workspace_epoch"
	metaLegacyTodosImported = "legacy_todos_imported"
)

const ddlV1 = `
CREATE TABLE IF NOT EXISTS sync_meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sync_idempotency (
  op_id TEXT PRIMARY KEY,
  applied_at TEXT NOT NULL,
  response_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sync_ledger (
  entity_kind TEXT NOT NULL,
  entity_id TEXT NOT NULL,
  rev INTEGER NOT NULL DEFAULT 0,
  content_hash TEXT NOT NULL DEFAULT '',
  updated_at TEXT NOT NULL DEFAULT '',
  deleted INTEGER NOT NULL DEFAULT 0,
  sync_rev INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (entity_kind, entity_id)
);
CREATE INDEX IF NOT EXISTS sync_idempotency_applied_at ON sync_idempotency(applied_at);
CREATE INDEX IF NOT EXISTS sync_ledger_kind_rev ON sync_ledger(entity_kind, sync_rev);
`

// Store owns sync.db and coordinates workspace sync metadata, idempotency, and entity ledgers.
type Store struct {
	db       *sql.DB
	mu       sync.Mutex
	now      func() time.Time
	opMu     sync.Mutex
	inFlight map[string]chan struct{}
}

// Open opens or creates sync.db at path with 0700/0600 permissions and applies forward-only migrations.
func Open(path string) (*Store, error) {
	db, err := migrate.OpenSQLite(path, migrate.OpenOptions{
		Pragmas: []string{
			"busy_timeout(5000)",
			"journal_mode(WAL)",
			"synchronous(NORMAL)",
			"secure_delete(1)",
			"cache_size(-8000)",
			"temp_store(MEMORY)",
		},
		MaxOpenConns: 4,
	}, schemaSteps())
	if err != nil {
		return nil, fmt.Errorf("sync database: %w", err)
	}
	return &Store{
		db:       db,
		now:      func() time.Time { return time.Now().UTC() },
		inFlight: map[string]chan struct{}{},
	}, nil
}

func schemaSteps() []migrate.Step {
	return []migrate.Step{
		{
			Version: 1,
			Name:    "initial_syncstore_schema",
			Up: func(tx *sql.Tx) error {
				if _, err := tx.Exec(ddlV1); err != nil {
					return err
				}
				_, err := tx.Exec(`INSERT OR IGNORE INTO sync_meta (key, value) VALUES (?, '0')`, metaCursor)
				return err
			},
		},
	}
}

// SetNow overrides the wall clock for deterministic tests.
func (s *Store) SetNow(fn func() time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if fn == nil {
		s.now = func() time.Time { return time.Now().UTC() }
		return
	}
	s.now = fn
}

// Close checkpoints WAL and closes sync.db.
func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.db == nil {
		return nil
	}
	_, _ = s.db.Exec("PRAGMA wal_checkpoint(TRUNCATE)")
	return s.db.Close()
}

// LockOp serializes concurrent push operations sharing the same op_id.
func (s *Store) LockOp(opID string) func() {
	s.opMu.Lock()
	for {
		ch, busy := s.inFlight[opID]
		if !busy {
			break
		}
		s.opMu.Unlock()
		<-ch
		s.opMu.Lock()
	}
	done := make(chan struct{})
	s.inFlight[opID] = done
	s.opMu.Unlock()
	return func() {
		s.opMu.Lock()
		delete(s.inFlight, opID)
		close(done)
		s.opMu.Unlock()
	}
}

type sqlExecer interface {
	Query(query string, args ...any) (*sql.Rows, error)
	QueryRow(query string, args ...any) *sql.Row
	Exec(query string, args ...any) (sql.Result, error)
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

func withImmediateTxDB(db *sql.DB, fn func(q sqlExecer) error) error {
	ctx := context.Background()
	conn, err := db.Conn(ctx)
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

func (s *Store) withImmediateTxLocked(fn func(q sqlExecer) error) error {
	return withImmediateTxDB(s.db, fn)
}

func readCursorExec(q sqlExecer) (int64, error) {
	var raw string
	err := q.QueryRow(`SELECT value FROM sync_meta WHERE key = ?`, metaCursor).Scan(&raw)
	if errors.Is(err, sql.ErrNoRows) {
		return 0, nil
	}
	if err != nil {
		return 0, err
	}
	seq, err := strconv.ParseInt(strings.TrimSpace(raw), 10, 64)
	if err != nil || seq < 0 {
		return 0, nil
	}
	return seq, nil
}

func writeCursorExec(q sqlExecer, val int64) error {
	_, err := q.Exec(
		`INSERT INTO sync_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value`,
		metaCursor, strconv.FormatInt(val, 10),
	)
	return err
}

func nextCursorExec(q sqlExecer) (int64, error) {
	cur, err := readCursorExec(q)
	if err != nil {
		return 0, err
	}
	next := cur + 1
	if err := writeCursorExec(q, next); err != nil {
		return 0, err
	}
	return next, nil
}

// SyncCursor returns the current workspace monotonic sync cursor.
func (s *Store) SyncCursor() (int64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return readCursorExec(s.db)
}

// CommitRev runs fn with the next monotonic cursor revision and advances sync.db's cursor only after fn succeeds.
// Holding s.mu across fn and the cursor update prevents concurrent pulls from observing a cursor ahead of committed rows.
func (s *Store) CommitRev(fn func(rev int64) error) (int64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	cur, err := readCursorExec(s.db)
	if err != nil {
		return 0, err
	}
	next := cur + 1
	if err := fn(next); err != nil {
		return 0, err
	}
	if err := s.withImmediateTxLocked(func(q sqlExecer) error {
		return writeCursorExec(q, next)
	}); err != nil {
		return 0, err
	}
	return next, nil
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

// WorkspaceEpochDB returns workspace_epoch from sync_meta in db, creating a UUIDv4 if absent.
func WorkspaceEpochDB(db *sql.DB) (string, error) {
	var val string
	err := db.QueryRow(`SELECT value FROM sync_meta WHERE key = ?`, metaWorkspaceEpoch).Scan(&val)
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
	if err := withImmediateTxDB(db, func(q sqlExecer) error {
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

// RotateWorkspaceEpochDB replaces workspace_epoch in sync_meta in db with a new random UUIDv4.
func RotateWorkspaceEpochDB(db *sql.DB) (string, error) {
	fresh, err := newUUIDv4()
	if err != nil {
		return "", err
	}
	err = withImmediateTxDB(db, func(q sqlExecer) error {
		_, err := q.Exec(
			`INSERT INTO sync_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value`,
			metaWorkspaceEpoch, fresh,
		)
		return err
	})
	return fresh, err
}

// LookupIdempotencyDB returns a cached operation result JSON from sync_idempotency in db.
func LookupIdempotencyDB(db *sql.DB, opID string) ([]byte, bool, error) {
	var raw string
	err := db.QueryRow(`SELECT response_json FROM sync_idempotency WHERE op_id = ?`, opID).Scan(&raw)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	return []byte(raw), true, nil
}

// SaveIdempotencyDB records an applied operation result in sync_idempotency in db.
func SaveIdempotencyDB(db *sql.DB, opID, appliedAt string, responseJSON []byte) error {
	_, err := db.Exec(
		`INSERT OR IGNORE INTO sync_idempotency (op_id, applied_at, response_json) VALUES (?, ?, ?)`,
		opID, appliedAt, string(responseJSON),
	)
	return err
}

// PruneIdempotencyDB removes idempotency records older than cutoff from sync_idempotency in db.
func PruneIdempotencyDB(db *sql.DB, cutoff string) error {
	_, err := db.Exec(`DELETE FROM sync_idempotency WHERE applied_at < ?`, cutoff)
	return err
}

// WorkspaceEpoch returns the persisted workspace epoch UUID from sync_meta, creating one if absent.
func (s *Store) WorkspaceEpoch() (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return WorkspaceEpochDB(s.db)
}

// RotateWorkspaceEpoch replaces workspace_epoch in sync_meta with a new random UUIDv4.
func (s *Store) RotateWorkspaceEpoch() (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return RotateWorkspaceEpochDB(s.db)
}

// LookupIdempotency returns a cached operation result JSON if opID was already applied.
func (s *Store) LookupIdempotency(opID string) ([]byte, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return LookupIdempotencyDB(s.db, opID)
}

// SaveIdempotency records an applied operation result so replays return duplicate without re-applying.
func (s *Store) SaveIdempotency(opID string, responseJSON []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	ts := s.now().UTC().Format(syncpkg.FixedNanoLayout)
	return SaveIdempotencyDB(s.db, opID, ts, responseJSON)
}

// PruneIdempotency removes idempotency records older than olderThan.
func (s *Store) PruneIdempotency(olderThan time.Duration) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	cutoff := s.now().Add(-olderThan).UTC().Format(syncpkg.FixedNanoLayout)
	return PruneIdempotencyDB(s.db, cutoff)
}
