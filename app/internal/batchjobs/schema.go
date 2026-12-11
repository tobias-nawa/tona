// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package batchjobs implements persistent folder batch background jobs for tona-app (#61).
// Originals in user folders are strictly read-only; queue state, progress, and uncertainty reports live in SQLite.
package batchjobs

import (
	"database/sql"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/migrate"
	_ "modernc.org/sqlite" // pure-Go SQLite driver already pinned in app/go.mod
)

// Supported batch tasks.
const (
	TaskExtractInvoices = "extract_invoices"
	TaskOCRScans        = "ocr_scans"
	TaskTranscribeAudio = "transcribe_audio"
	TaskTagSummarize    = "tag_summarize"
)

// Supported schedule modes.
const (
	ScheduleNow       = "now"
	ScheduleWhenIdle  = "when_idle"
	ScheduleOvernight = "overnight"
)

// Job lifecycle states.
const (
	StateQueued        = "queued"
	StateRunning       = "running"
	StatePaused        = "paused"
	StatePausedBusy    = "paused_busy"
	StateWaitingWindow = "waiting_window"
	StateDone          = "done"
	StateCancelled     = "cancelled"
	StateFailed        = "failed"
)

// Item lifecycle statuses.
const (
	ItemQueued      = "queued"
	ItemRunning     = "running"
	ItemDone        = "done"
	ItemNeedsReview = "needs_review"
	ItemFailed      = "failed"
	ItemSkipped     = "skipped"
)

// Default overnight quiet window (22:00 to 07:00 local time).
const (
	DefaultOvernightStart = 22
	DefaultOvernightEnd   = 7
)

// ErrNotFound reports a missing batch job ID.
var ErrNotFound = errors.New("batch job not found")

// Job is one persistent folder batch job with aggregated progress counts.
type Job struct {
	ID             string `json:"id"`
	Title          string `json:"title"`
	FolderPath     string `json:"folder_path"`
	Task           string `json:"task"`
	ScheduleMode   string `json:"schedule_mode"`
	OvernightStart int    `json:"overnight_start"`
	OvernightEnd   int    `json:"overnight_end"`
	ModelID        string `json:"model_id,omitempty"`
	State          string `json:"state"`
	PauseReason    string `json:"pause_reason,omitempty"`
	EngineJobID    string `json:"engine_job_id,omitempty"`
	TotalFiles     int    `json:"total_files"`
	DoneFiles      int    `json:"done_files"`
	ReviewFiles    int    `json:"review_files"`
	FailedFiles    int    `json:"failed_files"`
	SkippedFiles   int    `json:"skipped_files"`
	CreatedAt      string `json:"created_at"`
	UpdatedAt      string `json:"updated_at"`
	StartedAt      string `json:"started_at,omitempty"`
	FinishedAt     string `json:"finished_at,omitempty"`
}

// Item is one read-only source file queued inside a batch job.
type Item struct {
	ID                int64  `json:"id"`
	JobID             string `json:"job_id"`
	RelPath           string `json:"rel_path"`
	FileSize          int64  `json:"file_size"`
	FileSHA256        string `json:"file_sha256"`
	Status            string `json:"status"`
	UncertaintyReason string `json:"uncertainty_reason,omitempty"`
	OutputSummary     string `json:"output_summary,omitempty"`
	ResultJSON        string `json:"result_json,omitempty"`
	DurationMS        int64  `json:"duration_ms"`
	Attempts          int    `json:"attempts"`
	UpdatedAt         string `json:"updated_at"`
}

// Store persists batch jobs and per-file outcomes in a single owner-only SQLite file.
type Store struct {
	db *sql.DB
}

const schemaSQL = `
CREATE TABLE IF NOT EXISTS batch_jobs (
	id TEXT PRIMARY KEY,
	title TEXT NOT NULL,
	folder_path TEXT NOT NULL,
	task TEXT NOT NULL,
	schedule_mode TEXT NOT NULL DEFAULT 'when_idle',
	overnight_start INTEGER NOT NULL DEFAULT 22,
	overnight_end INTEGER NOT NULL DEFAULT 7,
	model_id TEXT NOT NULL DEFAULT '',
	state TEXT NOT NULL DEFAULT 'queued',
	pause_reason TEXT NOT NULL DEFAULT '',
	engine_job_id TEXT NOT NULL DEFAULT '',
	total_files INTEGER NOT NULL DEFAULT 0,
	done_files INTEGER NOT NULL DEFAULT 0,
	review_files INTEGER NOT NULL DEFAULT 0,
	failed_files INTEGER NOT NULL DEFAULT 0,
	skipped_files INTEGER NOT NULL DEFAULT 0,
	created_at TEXT NOT NULL,
	updated_at TEXT NOT NULL,
	started_at TEXT NOT NULL DEFAULT '',
	finished_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_batch_jobs_state ON batch_jobs(state, updated_at);

CREATE TABLE IF NOT EXISTS batch_job_items (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	job_id TEXT NOT NULL,
	rel_path TEXT NOT NULL,
	file_size INTEGER NOT NULL DEFAULT 0,
	file_sha256 TEXT NOT NULL DEFAULT '',
	status TEXT NOT NULL DEFAULT 'queued',
	uncertainty_reason TEXT NOT NULL DEFAULT '',
	output_summary TEXT NOT NULL DEFAULT '',
	result_json TEXT NOT NULL DEFAULT '',
	duration_ms INTEGER NOT NULL DEFAULT 0,
	attempts INTEGER NOT NULL DEFAULT 0,
	updated_at TEXT NOT NULL,
	FOREIGN KEY(job_id) REFERENCES batch_jobs(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_batch_items_job_status ON batch_job_items(job_id, status, id);
`

// Open initializes batch-jobs.db with owner-only permissions (0700 dir, 0600 file).
func Open(dbPath string) (*Store, error) {
	absPath, err := filepath.Abs(dbPath)
	if err != nil {
		return nil, err
	}
	dir := filepath.Dir(absPath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	if runtime.GOOS != "windows" {
		_ = os.Chmod(dir, 0o700)
	}
	f, err := os.OpenFile(absPath, os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		return nil, err
	}
	_ = f.Close()

	db, err := sql.Open("sqlite", buildSQLiteDSN(absPath))
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(4)
	if err := migrate.Run(db, absPath, schemaSteps()); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("batch_jobs schema: %w", err)
	}
	chmodOwnerOnlyDB(absPath)
	return &Store{db: db}, nil
}

func buildSQLiteDSN(dbPath string) string {
	if dbPath != "" && dbPath != ":memory:" {
		if abs, err := filepath.Abs(dbPath); err == nil {
			dbPath = abs
		}
	}
	p := filepath.ToSlash(dbPath)
	if runtime.GOOS == "windows" && len(p) >= 2 && p[1] == ':' {
		p = "/" + p
	}
	q := url.Values{}
	for _, pragma := range []string{
		"journal_mode(WAL)",
		"synchronous(NORMAL)",
		"busy_timeout(5000)",
		"foreign_keys(ON)",
		"cache_size(-16000)",
		"temp_store(MEMORY)",
	} {
		q.Add("_pragma", pragma)
	}
	return (&url.URL{Scheme: "file", Path: p, RawQuery: q.Encode()}).String()
}

func schemaSteps() []migrate.Step {
	return []migrate.Step{
		{
			Version: 1,
			Name:    "initial_batchjobs_schema",
			Up: func(tx *sql.Tx) error {
				_, err := tx.Exec(schemaSQL)
				return err
			},
		},
	}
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

// Close checkpoints WAL and closes the underlying SQLite connection.
func (s *Store) Close() error {
	if s.db == nil {
		return nil
	}
	_, _ = s.db.Exec("PRAGMA wal_checkpoint(TRUNCATE)")
	return s.db.Close()
}

// ResumeOnStartup resets any in-flight items interrupted by a crash or restart back to queued
// so background jobs continue cleanly from where they left off.
func (s *Store) ResumeOnStartup() error {
	now := time.Now().UTC().Format(time.RFC3339)
	if _, err := s.db.Exec(
		`UPDATE batch_job_items SET status = ?, updated_at = ? WHERE status = ?`,
		ItemQueued, now, ItemRunning,
	); err != nil {
		return err
	}
	_, err := s.db.Exec(
		`UPDATE batch_jobs SET state = ?, pause_reason = '', engine_job_id = '', updated_at = ? WHERE state IN (?, ?, ?)`,
		StateQueued, now, StateRunning, StatePausedBusy, StateWaitingWindow,
	)
	return err
}

// ValidTask reports whether task is one of the supported batch job kinds.
func ValidTask(task string) bool {
	switch task {
	case TaskExtractInvoices, TaskOCRScans, TaskTranscribeAudio, TaskTagSummarize:
		return true
	}
	return false
}

// ValidScheduleMode reports whether mode is now, when_idle, or overnight.
func ValidScheduleMode(mode string) bool {
	switch mode {
	case ScheduleNow, ScheduleWhenIdle, ScheduleOvernight:
		return true
	}
	return false
}

// EngineJobKind maps a batch task to a valid /tona/v1/jobs kind.
func EngineJobKind(task string) string {
	switch task {
	case TaskExtractInvoices:
		return "document_ingest"
	case TaskOCRScans:
		return "vision"
	case TaskTranscribeAudio:
		return "transcription"
	default:
		return "custom"
	}
}

func cleanHour(h, def int) int {
	if h < 0 || h > 23 {
		return def
	}
	return h
}

func cleanModelID(id string) string {
	id = strings.TrimSpace(id)
	if len(id) > 80 {
		return ""
	}
	return id
}
