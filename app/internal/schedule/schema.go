// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package schedule stores and ticks tona-app's scheduled reminders, agent jobs and document deadlines in a standalone
// SQLite database so tona-agent (#289) can open the same file later.
package schedule

import (
	"database/sql"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"sync"
	"time"

	_ "modernc.org/sqlite" // registers the sqlite driver
)

const schemaVersion = 1

// Limits for user-supplied fields.
const (
	MaxTitle   = 120 // runes
	MaxDetails = 500 // runes
	MaxRRule   = 256 // bytes
)

// Kind identifies what a scheduled entry is.
const (
	KindReminder = "reminder"
	KindAgent    = "agent"
	KindDocument = "document"
)

// Creator identifies who created a scheduled entry.
const (
	CreatorYou      = "you"
	CreatorAgent    = "agent"
	CreatorDocument = "document"
)

// MissedPolicy controls what happens when an entry falls due while tona-app is closed.
const (
	MissedCatchUp = "catch_up"
	MissedSkip    = "skip"
)

var (
	// ErrNotFound is returned for an unknown or malformed entry id.
	ErrNotFound = errors.New("scheduled entry not found")
	// ErrInvalid is returned for an invalid title, kind, creator, policy or schedule rule.
	ErrInvalid = errors.New("invalid scheduled entry")
)

const ddl = `
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  details TEXT NOT NULL DEFAULT '',
  kind TEXT NOT NULL,
  creator TEXT NOT NULL,
  rrule TEXT NOT NULL DEFAULT '',
  tz TEXT NOT NULL DEFAULT 'Local',
  dtstart TEXT NOT NULL DEFAULT '',
  due_at TEXT NOT NULL DEFAULT '',
  missed_policy TEXT NOT NULL DEFAULT 'catch_up',
  paused INTEGER NOT NULL DEFAULT 0,
  done INTEGER NOT NULL DEFAULT 0,
  snoozed_until TEXT NOT NULL DEFAULT '',
  last_run_at TEXT NOT NULL DEFAULT '',
  last_run_summary TEXT NOT NULL DEFAULT '',
  last_run_duration_ms INTEGER NOT NULL DEFAULT 0,
  last_run_result_ref TEXT NOT NULL DEFAULT '',
  last_run_status TEXT NOT NULL DEFAULT '',
  source_ref TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_due ON jobs(done, paused, due_at);
CREATE UNIQUE INDEX IF NOT EXISTS jobs_source_ref ON jobs(source_ref) WHERE source_ref != '';
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
) WITHOUT ROWID;
`

// Job is one entry in the Scheduled list.
type Job struct {
	ID                string    `json:"id"`
	Title             string    `json:"title"`
	Details           string    `json:"details,omitempty"`
	Kind              string    `json:"kind"`
	Creator           string    `json:"creator"`
	RRule             string    `json:"rrule,omitempty"`
	TZ                string    `json:"tz,omitempty"`
	DTStart           time.Time `json:"dtstart,omitzero"`
	DueAt             time.Time `json:"due_at,omitzero"`
	MissedPolicy      string    `json:"missed_policy"`
	Paused            bool      `json:"paused"`
	Done              bool      `json:"done"`
	SnoozedUntil      time.Time `json:"snoozed_until,omitzero"`
	LastRunAt         time.Time `json:"last_run_at,omitzero"`
	LastRunSummary    string    `json:"last_run_summary,omitempty"`
	LastRunDurationMS int64     `json:"last_run_duration_ms,omitempty"`
	LastRunResultRef  string    `json:"last_run_result_ref,omitempty"`
	LastRunStatus     string    `json:"last_run_status,omitempty"`
	SourceRef         string    `json:"source_ref,omitempty"`
	CreatedAt         time.Time `json:"created_at"`
	UpdatedAt         time.Time `json:"updated_at"`
}

// CreatorLabel returns the human-readable creator tag shown in the Scheduled list.
func (j Job) CreatorLabel() string {
	switch j.Creator {
	case CreatorAgent:
		return "agent, approved by you"
	case CreatorDocument:
		return "document"
	default:
		return "you"
	}
}

// EffectiveDue returns the time at which the job should next surface (respecting snooze).
func (j Job) EffectiveDue() time.Time {
	if !j.SnoozedUntil.IsZero() && j.SnoozedUntil.After(j.DueAt) {
		return j.SnoozedUntil
	}
	return j.DueAt
}

// IsDue reports whether an active job is due at or before now.
func (j Job) IsDue(now time.Time) bool {
	if j.Done || j.Paused || j.DueAt.IsZero() {
		return false
	}
	return !j.EffectiveDue().After(now)
}

// DocumentDeadline describes a deadline synced from the Documents module (#280).
type DocumentDeadline struct {
	SourceRef string
	Title     string
	Details   string
	DueAt     time.Time
	Done      bool
}

// Store persists scheduled jobs in SQLite and is safe for concurrent use.
type Store struct {
	db             *sql.DB
	mu             sync.Mutex
	now            func() time.Time
	onDocumentDone func(sourceRef string, done bool) error
}

// Open opens or creates the scheduled job database at path (mode 0600).
func Open(path string) (*Store, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, fmt.Errorf("schedule directory: %w", err)
	}
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		return nil, fmt.Errorf("schedule database: %w", err)
	}
	_ = f.Close()
	q := url.Values{}
	for _, p := range []string{"busy_timeout(5000)", "journal_mode(WAL)", "synchronous(NORMAL)", "secure_delete(1)"} {
		q.Add("_pragma", p)
	}
	dsn := (&url.URL{Scheme: "file", Path: uriPath(path), RawQuery: q.Encode()}).String()
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("schedule database: %w", err)
	}
	db.SetMaxOpenConns(4)
	s := &Store{db: db, now: func() time.Time { return time.Now().UTC() }}
	if err := s.prepare(); err != nil {
		_ = db.Close()
		return nil, err
	}
	return s, nil
}

// Close closes the underlying database.
func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.db.Close()
}

// SetDocumentDoneHook registers a callback invoked when a document-backed entry is marked done or undone in Scheduled.
func (s *Store) SetDocumentDoneHook(fn func(sourceRef string, done bool) error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.onDocumentDone = fn
}

func (s *Store) prepare() error {
	var v int
	if err := s.db.QueryRow("PRAGMA user_version").Scan(&v); err != nil {
		return fmt.Errorf("schedule schema version: %w", err)
	}
	switch v {
	case schemaVersion:
		return nil
	case 0:
		tx, err := s.db.Begin()
		if err != nil {
			return fmt.Errorf("schedule schema tx: %w", err)
		}
		defer func() { _ = tx.Rollback() }()
		if _, err := tx.Exec(ddl); err != nil {
			return fmt.Errorf("schedule schema: %w", err)
		}
		if _, err := tx.Exec(fmt.Sprintf("PRAGMA user_version = %d", schemaVersion)); err != nil {
			return fmt.Errorf("schedule schema version: %w", err)
		}
		return tx.Commit()
	default:
		return fmt.Errorf("schedule schema version %d, want %d", v, schemaVersion)
	}
}

func uriPath(path string) string {
	p := filepath.ToSlash(path)
	if len(p) >= 2 && p[1] == ':' {
		return "/" + p
	}
	return p
}
