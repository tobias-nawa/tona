// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"
)

// NoteChange captures the pre-run state of one note so 1-click Undo restores exact prior content.
type NoteChange struct {
	Path          string `json:"path"`
	ExistedBefore bool   `json:"existed_before"`
	PreviousText  string `json:"previous_text,omitempty"`
	// Final is the page text when the run ended; nil in snapshots written before it was recorded. Gone means the
	// run itself left the page deleted. Undo by snapshot refuses when the page no longer matches.
	Final *string `json:"final_text,omitempty"`
	Gone  bool    `json:"gone,omitempty"`
}

// UndoSnapshot stores the reversible mutations performed during a single scheduled agent job run.
type UndoSnapshot struct {
	TaskID string       `json:"task_id,omitempty"`
	Notes  []NoteChange `json:"notes,omitempty"`
}

// RunRecord is one persisted row of schedule_runs.
type RunRecord struct {
	RunID            string    `json:"run_id"`
	JobID            string    `json:"job_id"`
	StartedAt        time.Time `json:"started_at"`
	FinishedAt       time.Time `json:"finished_at"`
	Model            string    `json:"model,omitempty"`
	DurationMS       int64     `json:"duration_ms"`
	Status           string    `json:"status"`
	Summary          string    `json:"summary"`
	ResultRef        string    `json:"result_ref,omitempty"`
	TaskID           string    `json:"task_id,omitempty"`
	UndoSnapshotJSON string    `json:"-"`
	UndoneAt         time.Time `json:"undone_at,omitzero"`
	CanUndo          bool      `json:"can_undo"`
}

const runSelectCols = `run_id, job_id, started_at, finished_at, model, duration_ms, status, summary,
	result_ref, task_id, undo_snapshot_json, undone_at`

// CountAgentRunsOnDay counts executed agent job runs on the UTC calendar day of `day` (excluding skipped/capped).
func (s *Store) CountAgentRunsOnDay(day time.Time) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.countRunsOnDayLocked(day)
}

func countRunsOnDayExec(ctx context.Context, q interface {
	QueryRowContext(context.Context, string, ...any) *sql.Row
}, day time.Time) (int, error) {
	u := day.UTC()
	start := time.Date(u.Year(), u.Month(), u.Day(), 0, 0, 0, 0, time.UTC)
	end := start.AddDate(0, 0, 1)
	var n int
	err := q.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM schedule_runs WHERE started_at >= ? AND started_at < ? AND status NOT IN ('skipped', 'capped')`,
		start.Format("2006-01-02T"), end.Format("2006-01-02T"),
	).Scan(&n)
	return n, err
}

func (s *Store) countRunsOnDayLocked(day time.Time) (int, error) {
	return countRunsOnDayExec(context.Background(), s.db, day)
}

// CanRunAgentJob reports whether another agent job may execute on `now`'s UTC day under the 20/day cap.
func (s *Store) CanRunAgentJob(now time.Time) (bool, int, error) {
	used, err := s.CountAgentRunsOnDay(now)
	if err != nil {
		return false, 0, err
	}
	return used < MaxAgentRunsPerDay, used, nil
}

// ReserveAgentRun takes one slot of today's cap for a run that is about to start, so concurrent starts cannot all
// pass the check and then lose their records. The caller must call release when the run has been recorded or
// abandoned. ok is false when the cap is reached.
func (s *Store) ReserveAgentRun(now time.Time) (release func(), ok bool, used int, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	used, err = s.countRunsOnDayLocked(now)
	if err != nil {
		return nil, false, 0, err
	}
	if used+s.reserved >= MaxAgentRunsPerDay {
		return nil, false, used, nil
	}
	s.reserved++
	var once sync.Once
	return func() {
		once.Do(func() {
			s.mu.Lock()
			s.reserved--
			s.mu.Unlock()
		})
	}, true, used, nil
}

// RecordRunHistory inserts a schedule_runs row, updates the parent job's latest run summary,
// clears any active execution lease, and advances recurrence atomically in one SQLite transaction.
func (s *Store) RecordRunHistory(jobID string, res RunResult) (Job, RunRecord, error) {
	if !idPattern.MatchString(jobID) {
		return Job{}, RunRecord{}, ErrNotFound
	}
	runID, err := newID()
	if err != nil {
		return Job{}, RunRecord{}, err
	}
	finished := res.At.UTC()
	if finished.IsZero() {
		finished = s.now()
	}
	started := res.StartedAt.UTC()
	if started.IsZero() {
		started = finished
	}
	status := defaultIfEmpty(res.Status, "ok")
	s.mu.Lock()
	defer s.mu.Unlock()
	var outJob Job
	var outRec RunRecord
	err = s.withImmediateTx(func(ctx context.Context, conn *sql.Conn) error {
		row := conn.QueryRowContext(ctx, `SELECT `+selectCols+` FROM jobs WHERE id = ?`, jobID)
		j, err := scanJob(row)
		if errors.Is(err, sql.ErrNoRows) {
			return ErrNotFound
		}
		if err != nil {
			return err
		}
		if j.Kind == KindAgent && !res.Reserved && status != "skipped" && status != "capped" {
			used, err := countRunsOnDayExec(ctx, conn, started)
			if err != nil {
				return err
			}
			if used >= MaxAgentRunsPerDay {
				return ErrDailyCap
			}
		}
		rec := RunRecord{
			RunID:            runID,
			JobID:            jobID,
			StartedAt:        started,
			FinishedAt:       finished,
			Model:            defaultIfEmpty(res.Model, j.Model),
			DurationMS:       max(0, res.DurationMS),
			Status:           status,
			Summary:          strings.TrimSpace(res.Summary),
			ResultRef:        strings.TrimSpace(res.ResultRef),
			TaskID:           strings.TrimSpace(res.TaskID),
			UndoSnapshotJSON: strings.TrimSpace(res.UndoSnapshotJSON),
		}
		rec.CanUndo = rec.hasUndoData()
		if err := insertRunExec(ctx, conn, rec); err != nil {
			return err
		}
		j.LastRunAt = finished
		j.LastRunSummary = rec.Summary
		j.LastRunDurationMS = rec.DurationMS
		j.LastRunResultRef = rec.ResultRef
		j.LastRunStatus = rec.Status
		advanceOrComplete(&j, finished)
		j.UpdatedAt = s.now()
		if err := saveJobClearLeaseExec(ctx, conn, j); err != nil {
			return err
		}
		outJob, outRec = j, rec
		return nil
	})
	if err != nil {
		return Job{}, RunRecord{}, err
	}
	return outJob, outRec, nil
}

func insertRunExec(ctx context.Context, conn *sql.Conn, r RunRecord) error {
	_, err := conn.ExecContext(ctx, `INSERT INTO schedule_runs (`+runSelectCols+`) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)`,
		r.RunID, r.JobID, fmtTime(r.StartedAt), fmtTime(r.FinishedAt), r.Model, r.DurationMS,
		r.Status, r.Summary, r.ResultRef, r.TaskID, r.UndoSnapshotJSON, fmtTime(r.UndoneAt))
	return err
}

func saveJobClearLeaseExec(ctx context.Context, conn *sql.Conn, j Job) error {
	_, err := conn.ExecContext(ctx, `UPDATE jobs SET
		title=?, details=?, kind=?, creator=?, rrule=?, tz=?, dtstart=?, due_at=?, missed_policy=?,
		paused=?, done=?, snoozed_until=?, last_run_at=?, last_run_summary=?, last_run_duration_ms=?,
		last_run_result_ref=?, last_run_status=?, source_ref=?, prompt=?, model=?, permissions_json=?,
		expected_duration_sec=?, claimed_by='', claimed_until='', updated_at=?
		WHERE id=?`,
		j.Title, j.Details, j.Kind, j.Creator, j.RRule, j.TZ,
		fmtTime(j.DTStart), fmtTime(j.DueAt), j.MissedPolicy,
		boolInt(j.Paused), boolInt(j.Done), fmtTime(j.SnoozedUntil),
		fmtTime(j.LastRunAt), j.LastRunSummary, j.LastRunDurationMS,
		j.LastRunResultRef, j.LastRunStatus, j.SourceRef,
		j.Prompt, j.Model, marshalPermissions(j.Permissions), j.ExpectedDurationSec,
		fmtTime(j.UpdatedAt), j.ID)
	return err
}

// ListRuns returns up to limit run records for jobID, newest first.
func (s *Store) ListRuns(jobID string, limit int) ([]RunRecord, error) {
	if !idPattern.MatchString(jobID) {
		return nil, ErrNotFound
	}
	if limit <= 0 || limit > 200 {
		limit = 50
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, err := s.getLocked(jobID); err != nil {
		return nil, err
	}
	rows, err := s.db.Query(
		`SELECT `+runSelectCols+` FROM schedule_runs WHERE job_id = ? ORDER BY started_at DESC, run_id DESC LIMIT ?`,
		jobID, limit,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := make([]RunRecord, 0)
	for rows.Next() {
		r, err := scanRun(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

// GetRun returns one run record by id.
func (s *Store) GetRun(runID string) (RunRecord, error) {
	if !idPattern.MatchString(runID) {
		return RunRecord{}, ErrNotFound
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.getRunLocked(runID)
}

func (s *Store) getRunLocked(runID string) (RunRecord, error) {
	row := s.db.QueryRow(`SELECT `+runSelectCols+` FROM schedule_runs WHERE run_id = ?`, runID)
	r, err := scanRun(row)
	if errors.Is(err, sql.ErrNoRows) {
		return RunRecord{}, ErrNotFound
	}
	return r, err
}

// UndoRun reverts the changes recorded for runID using revert and marks the run undone.
func (s *Store) UndoRun(jobID, runID string, revert func(UndoSnapshot) error) (RunRecord, error) {
	if !idPattern.MatchString(jobID) || !idPattern.MatchString(runID) {
		return RunRecord{}, ErrNotFound
	}
	s.undoMu.Lock()
	defer s.undoMu.Unlock()
	s.mu.Lock()
	rec, err := s.getRunLocked(runID)
	s.mu.Unlock()
	if err != nil || rec.JobID != jobID {
		return RunRecord{}, ErrNotFound
	}
	if !rec.UndoneAt.IsZero() {
		return RunRecord{}, ErrAlreadyUndone
	}
	if !rec.hasUndoData() {
		return RunRecord{}, ErrNotUndoable
	}
	snap, err := rec.Snapshot()
	if err != nil {
		return RunRecord{}, fmt.Errorf("undo snapshot: %w", err)
	}
	if revert != nil {
		if err := revert(snap); err != nil {
			return RunRecord{}, err
		}
	}
	return s.markUndone(jobID, runID)
}

func (s *Store) markUndone(jobID, runID string) (RunRecord, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	res, err := s.db.Exec(
		`UPDATE schedule_runs SET undone_at = ?, status = 'undone' WHERE run_id = ? AND job_id = ? AND undone_at = ''`,
		fmtTime(now), runID, jobID,
	)
	if err != nil {
		return RunRecord{}, err
	}
	n, err := res.RowsAffected()
	if err != nil {
		return RunRecord{}, err
	}
	if n != 1 {
		return RunRecord{}, ErrAlreadyUndone
	}
	if j, err := s.getLocked(jobID); err == nil {
		var latestID string
		_ = s.db.QueryRow(`SELECT run_id FROM schedule_runs WHERE job_id = ? ORDER BY started_at DESC, run_id DESC LIMIT 1`, jobID).Scan(&latestID)
		if latestID == runID {
			j.LastRunStatus = "undone"
			j.LastRunSummary = "Undone: " + j.LastRunSummary
			j.UpdatedAt = now
			_ = s.saveLocked(j)
		}
	}
	return s.getRunLocked(runID)
}

// Snapshot decodes the run's UndoSnapshot.
func (r RunRecord) Snapshot() (UndoSnapshot, error) {
	var snap UndoSnapshot
	if strings.TrimSpace(r.UndoSnapshotJSON) != "" {
		if err := json.Unmarshal([]byte(r.UndoSnapshotJSON), &snap); err != nil {
			return UndoSnapshot{}, err
		}
	}
	if snap.TaskID == "" {
		snap.TaskID = r.TaskID
	}
	return snap, nil
}

func (r RunRecord) hasUndoData() bool {
	if !r.UndoneAt.IsZero() {
		return false
	}
	if r.TaskID != "" {
		return true
	}
	if strings.TrimSpace(r.UndoSnapshotJSON) == "" {
		return false
	}
	var snap UndoSnapshot
	if json.Unmarshal([]byte(r.UndoSnapshotJSON), &snap) != nil {
		return false
	}
	return snap.TaskID != "" || len(snap.Notes) > 0
}

func scanRun(sc scanner) (RunRecord, error) {
	var r RunRecord
	var started, finished, undone string
	err := sc.Scan(
		&r.RunID, &r.JobID, &started, &finished, &r.Model, &r.DurationMS,
		&r.Status, &r.Summary, &r.ResultRef, &r.TaskID, &r.UndoSnapshotJSON, &undone,
	)
	if err != nil {
		return RunRecord{}, err
	}
	r.StartedAt = parseTime(started)
	r.FinishedAt = parseTime(finished)
	r.UndoneAt = parseTime(undone)
	r.CanUndo = r.hasUndoData()
	return r, nil
}
