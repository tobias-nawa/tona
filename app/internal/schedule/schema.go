// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package schedule stores and ticks tona-app's scheduled reminders, agent jobs and document deadlines in a standalone
// SQLite database so tona-agent (#289) can open the same file later.
package schedule

import (
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/tobias-nawa/tona/app/internal/migrate"
	_ "modernc.org/sqlite" // registers the sqlite driver
)

const schemaVersion = 3

// Limits for user-supplied fields and daily safety caps (#287, #292).
const (
	MaxTitle           = 120  // runes
	MaxDetails         = 500  // runes
	MaxPrompt          = 4000 // runes
	MaxModel           = 80   // runes
	MaxRRule           = 256  // bytes
	MaxAgentRunsPerDay = 20   // hard safety cap per UTC day (#287, #292)
	MaxActiveAgentJobs = 10   // cap against loop/spam job creation (#292)
	MaxActiveJobs      = 100  // total active scheduled entries cap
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
	// ErrDailyCap is returned when MaxAgentRunsPerDay has already been reached today.
	ErrDailyCap = errors.New("daily limit of 20 agent job runs reached")
	// ErrJobCap is returned when active scheduled jobs exceed the safety limit.
	ErrJobCap = errors.New("too many active scheduled jobs")
	// ErrAlreadyUndone is returned when a run's changes were already reverted.
	ErrAlreadyUndone = errors.New("run changes were already undone")
	// ErrNotUndoable is returned when a run has no recorded changes to revert.
	ErrNotUndoable = errors.New("run has no recorded changes to undo")
)

// Permissions controls what data and tools a scheduled agent job may touch (#292).
type Permissions struct {
	ReadDocuments bool `json:"read_documents,omitempty"`
	ReadNotes     bool `json:"read_notes,omitempty"`
	WriteNotes    bool `json:"write_notes,omitempty"`
	WebSearch     bool `json:"web_search,omitempty"` // pauses for #106 approval; never sends unattended
}

// ReadsSummary describes the read permissions shown on the "Schedule these?" approval card.
func (p Permissions) ReadsSummary() string {
	switch {
	case p.ReadDocuments && p.ReadNotes:
		return "Documents and notes"
	case p.ReadDocuments:
		return "Documents only"
	case p.ReadNotes:
		return "Notes only"
	default:
		return "No local files"
	}
}

// WritesSummary describes the write permissions shown on the "Schedule these?" approval card.
func (p Permissions) WritesSummary() string {
	if p.WriteNotes {
		return "Notes"
	}
	return "None"
}

func marshalPermissions(p Permissions) string {
	b, err := json.Marshal(p)
	if err != nil {
		return "{}"
	}
	return string(b)
}

func parsePermissions(raw string) Permissions {
	var p Permissions
	if strings.TrimSpace(raw) == "" {
		return p
	}
	_ = json.Unmarshal([]byte(raw), &p)
	return p
}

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
  prompt TEXT NOT NULL DEFAULT '',
  model TEXT NOT NULL DEFAULT '',
  permissions_json TEXT NOT NULL DEFAULT '{}',
  expected_duration_sec INTEGER NOT NULL DEFAULT 0,
  claimed_by TEXT NOT NULL DEFAULT '',
  claimed_until TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_due ON jobs(done, paused, due_at);
CREATE UNIQUE INDEX IF NOT EXISTS jobs_source_ref ON jobs(source_ref) WHERE source_ref != '';
CREATE TABLE IF NOT EXISTS schedule_runs (
  run_id TEXT PRIMARY KEY,
  job_id TEXT NOT NULL,
  started_at TEXT NOT NULL,
  finished_at TEXT NOT NULL,
  model TEXT NOT NULL DEFAULT '',
  duration_ms INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL,
  summary TEXT NOT NULL DEFAULT '',
  result_ref TEXT NOT NULL DEFAULT '',
  task_id TEXT NOT NULL DEFAULT '',
  undo_snapshot_json TEXT NOT NULL DEFAULT '',
  undone_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS schedule_runs_job ON schedule_runs(job_id, started_at DESC);
CREATE INDEX IF NOT EXISTS schedule_runs_day ON schedule_runs(started_at);
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
) WITHOUT ROWID;
`

const scheduleRunsDDL = `
CREATE TABLE IF NOT EXISTS schedule_runs (
  run_id TEXT PRIMARY KEY,
  job_id TEXT NOT NULL,
  started_at TEXT NOT NULL,
  finished_at TEXT NOT NULL,
  model TEXT NOT NULL DEFAULT '',
  duration_ms INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL,
  summary TEXT NOT NULL DEFAULT '',
  result_ref TEXT NOT NULL DEFAULT '',
  task_id TEXT NOT NULL DEFAULT '',
  undo_snapshot_json TEXT NOT NULL DEFAULT '',
  undone_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS schedule_runs_job ON schedule_runs(job_id, started_at DESC);
CREATE INDEX IF NOT EXISTS schedule_runs_day ON schedule_runs(started_at);
`

func schemaSteps() []migrate.Step {
	return []migrate.Step{
		{
			Version: 1,
			Name:    "initial_schedule_schema",
			Up: func(tx *sql.Tx) error {
				_, err := tx.Exec(ddl)
				return err
			},
		},
		{
			Version: 2,
			Name:    "agent_jobs_and_runs",
			Up: func(tx *sql.Tx) error {
				if err := migrate.EnsureColumns(tx, "jobs", [][2]string{
					{"prompt", "TEXT NOT NULL DEFAULT ''"},
					{"model", "TEXT NOT NULL DEFAULT ''"},
					{"permissions_json", "TEXT NOT NULL DEFAULT '{}'"},
					{"expected_duration_sec", "INTEGER NOT NULL DEFAULT 0"},
				}); err != nil {
					return err
				}
				_, err := tx.Exec(scheduleRunsDDL)
				return err
			},
		},
		{
			Version: 3,
			Name:    "job_execution_lease",
			Up: func(tx *sql.Tx) error {
				return migrate.EnsureColumns(tx, "jobs", [][2]string{
					{"claimed_by", "TEXT NOT NULL DEFAULT ''"},
					{"claimed_until", "TEXT NOT NULL DEFAULT ''"},
				})
			},
		},
	}
}

// Job is one entry in the Scheduled list.
type Job struct {
	ID                  string      `json:"id"`
	Title               string      `json:"title"`
	Details             string      `json:"details,omitempty"`
	Kind                string      `json:"kind"`
	Creator             string      `json:"creator"`
	RRule               string      `json:"rrule,omitempty"`
	TZ                  string      `json:"tz,omitempty"`
	DTStart             time.Time   `json:"dtstart,omitzero"`
	DueAt               time.Time   `json:"due_at,omitzero"`
	MissedPolicy        string      `json:"missed_policy"`
	Paused              bool        `json:"paused"`
	Done                bool        `json:"done"`
	SnoozedUntil        time.Time   `json:"snoozed_until,omitzero"`
	LastRunAt           time.Time   `json:"last_run_at,omitzero"`
	LastRunSummary      string      `json:"last_run_summary,omitempty"`
	LastRunDurationMS   int64       `json:"last_run_duration_ms,omitempty"`
	LastRunResultRef    string      `json:"last_run_result_ref,omitempty"`
	LastRunStatus       string      `json:"last_run_status,omitempty"`
	SourceRef           string      `json:"source_ref,omitempty"`
	Prompt              string      `json:"prompt,omitempty"`
	Model               string      `json:"model,omitempty"`
	Permissions         Permissions `json:"permissions,omitzero"`
	ExpectedDurationSec int         `json:"expected_duration_sec,omitempty"`
	CreatedAt           time.Time   `json:"created_at"`
	UpdatedAt           time.Time   `json:"updated_at"`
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
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("schedule directory: %w", err)
	}
	if runtime.GOOS != "windows" {
		_ = os.Chmod(dir, 0o700)
	}
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		return nil, fmt.Errorf("schedule database: %w", err)
	}
	_ = f.Close()
	q := url.Values{}
	for _, p := range []string{
		"busy_timeout(5000)",
		"journal_mode(WAL)",
		"synchronous(NORMAL)",
		"secure_delete(1)",
		"cache_size(-16000)",
		"temp_store(MEMORY)",
	} {
		q.Add("_pragma", p)
	}
	dsn := (&url.URL{Scheme: "file", Path: uriPath(path), RawQuery: q.Encode()}).String()
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("schedule database: %w", err)
	}
	db.SetMaxOpenConns(4)
	if err := migrate.Run(db, path, schemaSteps()); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("schedule schema: %w", err)
	}
	s := &Store{db: db, now: func() time.Time { return time.Now().UTC() }}
	chmodOwnerOnlyDB(path)
	return s, nil
}

func chmodOwnerOnlyDB(dbPath string) {
	if runtime.GOOS == "windows" {
		return
	}
	for _, p := range []string{dbPath, dbPath + "-wal", dbPath + "-shm"} {
		if err := os.Chmod(p, 0o600); err != nil && !errors.Is(err, os.ErrNotExist) {
			continue
		}
	}
}

// Close checkpoints WAL and closes the underlying database.
func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.db == nil {
		return nil
	}
	_, _ = s.db.Exec("PRAGMA wal_checkpoint(TRUNCATE)")
	return s.db.Close()
}

// SetDocumentDoneHook registers a callback invoked when a document-backed entry is marked done or undone in Scheduled.
func (s *Store) SetDocumentDoneHook(fn func(sourceRef string, done bool) error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.onDocumentDone = fn
}

func uriPath(path string) string {
	if path != "" && path != ":memory:" {
		if abs, err := filepath.Abs(path); err == nil {
			path = abs
		}
	}
	p := filepath.ToSlash(path)
	if len(p) >= 2 && p[1] == ':' {
		return "/" + p
	}
	return p
}
