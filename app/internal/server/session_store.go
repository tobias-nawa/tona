// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"crypto/hmac"
	"crypto/sha256"
	"database/sql"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/tobias-nawa/tona/app/internal/migrate"
)

// maxStoredSessions bounds the file: browsers and profiles of one user, across the ports that share a token.
const maxStoredSessions = 256

// SessionStore keeps browser sign-ins on disk so an open tab survives a restart of tona-app. A row holds only
// HMAC-SHA256(app token, session id) and an expiry: the raw session id never reaches the disk, and the token is the
// key, so a rotated token (--new-token) makes every stored row unreachable. Rows left over from an old token are
// deleted when the store opens. It is safe for concurrent use.
type SessionStore struct {
	db  *sql.DB
	key []byte
	mu  sync.Mutex
}

const sessionStoreDDL = `
CREATE TABLE sessions (
  hash BLOB PRIMARY KEY,
  expires_at INTEGER NOT NULL
);
CREATE INDEX sessions_expires ON sessions(expires_at);
CREATE TABLE meta (
  key TEXT PRIMARY KEY,
  value BLOB NOT NULL
);
`

// OpenSessionStore opens or creates the session database at path (0600 file in a 0700 directory) for the given app
// token. An empty token is refused: it would make the stored hashes guessable.
func OpenSessionStore(path, token string) (*SessionStore, error) {
	if token == "" {
		return nil, errors.New("session store: empty app token")
	}
	db, err := migrate.OpenSQLite(path, migrate.OpenOptions{
		Pragmas: []string{
			"busy_timeout(5000)", "journal_mode(WAL)", "synchronous(NORMAL)", "secure_delete(1)", "temp_store(MEMORY)",
		},
		MaxOpenConns: 2,
	}, []migrate.Step{{
		Version: 1, Name: "initial_session_schema",
		Up: func(tx *sql.Tx) error { _, err := tx.Exec(sessionStoreDDL); return err },
	}})
	if err != nil {
		return nil, fmt.Errorf("session database: %w", err)
	}
	st := &SessionStore{db: db, key: []byte(token)}
	if err := st.dropForeignRows(); err != nil {
		_ = db.Close()
		return nil, err
	}
	return st, nil
}

// dropForeignRows deletes every session when the app token changed since the file was written.
func (s *SessionStore) dropForeignRows() error {
	check := s.mac("tona-session-store-token-check")
	var have []byte
	err := s.db.QueryRow(`SELECT value FROM meta WHERE key = 'token_check'`).Scan(&have)
	if err == nil && hmac.Equal(have, check) {
		return nil
	}
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return fmt.Errorf("session database: %w", err)
	}
	tx, err := s.db.Begin()
	if err != nil {
		return fmt.Errorf("session database: %w", err)
	}
	defer func() { _ = tx.Rollback() }()
	if _, err := tx.Exec(`DELETE FROM sessions`); err != nil {
		return fmt.Errorf("session database: %w", err)
	}
	if _, err := tx.Exec(`INSERT INTO meta(key, value) VALUES('token_check', ?)
		ON CONFLICT(key) DO UPDATE SET value = excluded.value`, check); err != nil {
		return fmt.Errorf("session database: %w", err)
	}
	return tx.Commit()
}

func (s *SessionStore) mac(msg string) []byte {
	h := hmac.New(sha256.New, s.key)
	h.Write([]byte(msg))
	return h.Sum(nil)
}

// Close closes the database.
func (s *SessionStore) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.db == nil {
		return nil
	}
	_, _ = s.db.Exec("PRAGMA wal_checkpoint(TRUNCATE)")
	err := s.db.Close()
	s.db = nil
	return err
}

// Add stores the session until expires and trims expired rows and, above the cap, the ones that expire first.
func (s *SessionStore) Add(id string, expires, now time.Time) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.db == nil {
		return errors.New("session store is closed")
	}
	if _, err := s.db.Exec(`DELETE FROM sessions WHERE expires_at <= ?`, now.Unix()); err != nil {
		return err
	}
	if _, err := s.db.Exec(`INSERT OR REPLACE INTO sessions(hash, expires_at) VALUES(?, ?)`, s.mac(id), expires.Unix()); err != nil {
		return err
	}
	_, err := s.db.Exec(`DELETE FROM sessions WHERE hash IN (
		SELECT hash FROM sessions ORDER BY expires_at DESC LIMIT -1 OFFSET ?)`, maxStoredSessions)
	return err
}

// Lookup returns the expiry of a stored, unexpired session.
func (s *SessionStore) Lookup(id string, now time.Time) (time.Time, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.db == nil {
		return time.Time{}, false
	}
	var exp int64
	err := s.db.QueryRow(`SELECT expires_at FROM sessions WHERE hash = ?`, s.mac(id)).Scan(&exp)
	if err != nil || !now.Before(time.Unix(exp, 0)) {
		return time.Time{}, false
	}
	return time.Unix(exp, 0), true
}

// Delete removes one session.
func (s *SessionStore) Delete(id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.db != nil {
		_, _ = s.db.Exec(`DELETE FROM sessions WHERE hash = ?`, s.mac(id))
	}
}

// Clear removes every session.
func (s *SessionStore) Clear() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.db != nil {
		_, _ = s.db.Exec(`DELETE FROM sessions`)
	}
}
