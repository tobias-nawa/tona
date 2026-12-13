// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package batchjobs

import (
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"
)

// CreateRequest describes a new folder batch job.
type CreateRequest struct {
	Title          string `json:"title,omitempty"`
	Folder         string `json:"folder"`
	Task           string `json:"task"`
	ScheduleMode   string `json:"schedule_mode,omitempty"`
	OvernightStart *int   `json:"overnight_start,omitempty"`
	OvernightEnd   *int   `json:"overnight_end,omitempty"`
	ModelID        string `json:"model_id,omitempty"`
}

// CreateJob validates the folder, enumerates matching files read-only, and persists a queued batch job.
func (s *Store) CreateJob(req CreateRequest) (Job, error) {
	if !ValidTask(req.Task) {
		return Job{}, fmt.Errorf("unsupported task %q", req.Task)
	}
	mode := strings.TrimSpace(req.ScheduleMode)
	if mode == "" {
		mode = ScheduleWhenIdle
	}
	if !ValidScheduleMode(mode) {
		return Job{}, fmt.Errorf("unsupported schedule mode %q", mode)
	}
	rootReal, files, err := ScanFolder(req.Folder, req.Task)
	if err != nil {
		return Job{}, err
	}
	if len(files) == 0 {
		return Job{}, errors.New("no matching files found in that folder for this task")
	}
	oStart, oEnd := DefaultOvernightStart, DefaultOvernightEnd
	if req.OvernightStart != nil {
		oStart = cleanHour(*req.OvernightStart, DefaultOvernightStart)
	}
	if req.OvernightEnd != nil {
		oEnd = cleanHour(*req.OvernightEnd, DefaultOvernightEnd)
	}
	title := strings.TrimSpace(req.Title)
	if title == "" {
		title = defaultJobTitle(req.Task, rootReal)
	}
	now := time.Now().UTC().Format(time.RFC3339)
	job := Job{
		ID:             newJobID(),
		Title:          title,
		FolderPath:     rootReal,
		Task:           req.Task,
		ScheduleMode:   mode,
		OvernightStart: oStart,
		OvernightEnd:   oEnd,
		ModelID:        cleanModelID(req.ModelID),
		State:          StateQueued,
		TotalFiles:     len(files),
		CreatedAt:      now,
		UpdatedAt:      now,
	}
	if err := s.insertJobAndItems(job, files); err != nil {
		return Job{}, err
	}
	return job, nil
}

func (s *Store) insertJobAndItems(job Job, files []ScannedFile) error {
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	if _, err := tx.Exec(`INSERT INTO batch_jobs(
		id, title, folder_path, task, schedule_mode, overnight_start, overnight_end, model_id,
		state, pause_reason, engine_job_id, total_files, done_files, review_files, failed_files, skipped_files,
		created_at, updated_at, started_at, finished_at
	) VALUES(?,?,?,?,?,?,?,?,?,'','',?,0,0,0,0,?,?,'','')`,
		job.ID, job.Title, job.FolderPath, job.Task, job.ScheduleMode, job.OvernightStart, job.OvernightEnd,
		job.ModelID, job.State, job.TotalFiles, job.CreatedAt, job.UpdatedAt); err != nil {
		return err
	}
	stmt, err := tx.Prepare(`INSERT INTO batch_job_items(
		job_id, rel_path, file_size, file_sha256, status, updated_at
	) VALUES(?,?,?,?,?,?)`)
	if err != nil {
		return err
	}
	defer stmt.Close()
	for _, f := range files {
		if _, err := stmt.Exec(job.ID, f.RelPath, f.Size, f.SHA256, ItemQueued, job.CreatedAt); err != nil {
			return err
		}
	}
	return tx.Commit()
}

// GetJob returns one batch job by ID.
func (s *Store) GetJob(id string) (Job, error) {
	row := s.db.QueryRow(`SELECT id, title, folder_path, task, schedule_mode, overnight_start, overnight_end,
		model_id, state, pause_reason, engine_job_id, total_files, done_files, review_files, failed_files,
		skipped_files, created_at, updated_at, started_at, finished_at FROM batch_jobs WHERE id = ?`, id)
	j, err := scanJob(row)
	if errors.Is(err, sql.ErrNoRows) {
		return Job{}, ErrNotFound
	}
	return j, err
}

// ListJobs returns all persisted batch jobs, newest first.
func (s *Store) ListJobs() ([]Job, error) {
	rows, err := s.db.Query(`SELECT id, title, folder_path, task, schedule_mode, overnight_start, overnight_end,
		model_id, state, pause_reason, engine_job_id, total_files, done_files, review_files, failed_files,
		skipped_files, created_at, updated_at, started_at, finished_at
		FROM batch_jobs ORDER BY created_at DESC, id DESC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []Job{}
	for rows.Next() {
		j, err := scanJob(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, j)
	}
	return out, rows.Err()
}

// ListItems returns items of a job, optionally filtered by status (e.g. "needs_review", "failed").
func (s *Store) ListItems(jobID, statusFilter string) ([]Item, error) {
	query := `SELECT id, job_id, rel_path, file_size, file_sha256, status, uncertainty_reason,
		output_summary, result_json, duration_ms, attempts, updated_at
		FROM batch_job_items WHERE job_id = ?`
	args := []any{jobID}
	if st := strings.TrimSpace(statusFilter); st != "" && st != "all" {
		query += ` AND status = ?`
		args = append(args, st)
	}
	query += ` ORDER BY id ASC`
	rows, err := s.db.Query(query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []Item{}
	for rows.Next() {
		var it Item
		if err := rows.Scan(&it.ID, &it.JobID, &it.RelPath, &it.FileSize, &it.FileSHA256,
			&it.Status, &it.UncertaintyReason, &it.OutputSummary, &it.ResultJSON,
			&it.DurationMS, &it.Attempts, &it.UpdatedAt); err != nil {
			return nil, err
		}
		out = append(out, it)
	}
	return out, rows.Err()
}

// Pause manually pauses a queued, running, waiting, or busy-paused job.
func (s *Store) Pause(id string) (Job, error) {
	j, err := s.GetJob(id)
	if err != nil {
		return Job{}, err
	}
	if j.State == StateDone || j.State == StateCancelled {
		return j, nil
	}
	now := time.Now().UTC().Format(time.RFC3339)
	_, err = s.db.Exec(`UPDATE batch_jobs SET state = ?, pause_reason = 'Paused by you', updated_at = ? WHERE id = ?`,
		StatePaused, now, id)
	if err != nil {
		return Job{}, err
	}
	return s.GetJob(id)
}

// Resume moves a paused or waiting job back to queued so the worker picks it up.
func (s *Store) Resume(id string) (Job, error) {
	j, err := s.GetJob(id)
	if err != nil {
		return Job{}, err
	}
	if j.State == StateDone || j.State == StateCancelled {
		return j, nil
	}
	now := time.Now().UTC().Format(time.RFC3339)
	_, err = s.db.Exec(`UPDATE batch_jobs SET state = ?, pause_reason = '', updated_at = ? WHERE id = ?`,
		StateQueued, now, id)
	if err != nil {
		return Job{}, err
	}
	return s.GetJob(id)
}

// Cancel stops a job and marks remaining queued items as skipped. Original files are untouched.
func (s *Store) Cancel(id string) (Job, error) {
	if _, err := s.GetJob(id); err != nil {
		return Job{}, err
	}
	now := time.Now().UTC().Format(time.RFC3339)
	if _, err := s.db.Exec(`UPDATE batch_job_items SET status = ?, updated_at = ? WHERE job_id = ? AND status IN (?, ?)`,
		ItemSkipped, now, id, ItemQueued, ItemRunning); err != nil {
		return Job{}, err
	}
	if _, err := s.db.Exec(`UPDATE batch_jobs SET state = ?, pause_reason = '', finished_at = ?, updated_at = ? WHERE id = ?`,
		StateCancelled, now, now, id); err != nil {
		return Job{}, err
	}
	if err := s.recountJob(id); err != nil {
		return Job{}, err
	}
	return s.GetJob(id)
}

// RetryFailed re-queues all failed (and optionally needs_review) items in a job.
func (s *Store) RetryFailed(id string) (Job, error) {
	if _, err := s.GetJob(id); err != nil {
		return Job{}, err
	}
	now := time.Now().UTC().Format(time.RFC3339)
	res, err := s.db.Exec(
		`UPDATE batch_job_items SET status = ?, uncertainty_reason = '', updated_at = ? WHERE job_id = ? AND status IN (?, ?)`,
		ItemQueued, now, id, ItemFailed, ItemNeedsReview,
	)
	if err != nil {
		return Job{}, err
	}
	if n, _ := res.RowsAffected(); n > 0 {
		if _, err := s.db.Exec(`UPDATE batch_jobs SET state = ?, pause_reason = '', finished_at = '', updated_at = ? WHERE id = ?`,
			StateQueued, now, id); err != nil {
			return Job{}, err
		}
	}
	if err := s.recountJob(id); err != nil {
		return Job{}, err
	}
	return s.GetJob(id)
}

// DeleteJob deletes a job's database record and item rows without touching files on disk.
func (s *Store) DeleteJob(id string) error {
	res, err := s.db.Exec(`DELETE FROM batch_jobs WHERE id = ?`, id)
	if err != nil {
		return err
	}
	if n, _ := res.RowsAffected(); n == 0 {
		return ErrNotFound
	}
	return nil
}

func (s *Store) claimNextItem(jobID string) (Item, bool, error) {
	row := s.db.QueryRow(`SELECT id, job_id, rel_path, file_size, file_sha256, status, uncertainty_reason,
		output_summary, result_json, duration_ms, attempts, updated_at
		FROM batch_job_items WHERE job_id = ? AND status = ? ORDER BY id ASC LIMIT 1`, jobID, ItemQueued)
	var it Item
	err := row.Scan(&it.ID, &it.JobID, &it.RelPath, &it.FileSize, &it.FileSHA256,
		&it.Status, &it.UncertaintyReason, &it.OutputSummary, &it.ResultJSON,
		&it.DurationMS, &it.Attempts, &it.UpdatedAt)
	if errors.Is(err, sql.ErrNoRows) {
		return Item{}, false, nil
	}
	if err != nil {
		return Item{}, false, err
	}
	now := time.Now().UTC().Format(time.RFC3339)
	if _, err := s.db.Exec(`UPDATE batch_job_items SET status = ?, attempts = attempts + 1, updated_at = ? WHERE id = ?`,
		ItemRunning, now, it.ID); err != nil {
		return Item{}, false, err
	}
	it.Status = ItemRunning
	it.Attempts++
	return it, true, nil
}

func (s *Store) finishItem(itemID int64, jobID string, out ItemOutcome) error {
	now := time.Now().UTC().Format(time.RFC3339)
	if _, err := s.db.Exec(`UPDATE batch_job_items SET
		status = ?, uncertainty_reason = ?, output_summary = ?, result_json = ?, duration_ms = ?, updated_at = ?
		WHERE id = ?`,
		out.Status, out.UncertaintyReason, out.OutputSummary, out.ResultJSON, out.DurationMS, now, itemID); err != nil {
		return err
	}
	return s.recountJob(jobID)
}

func (s *Store) setJobState(jobID, state, pauseReason string) error {
	now := time.Now().UTC().Format(time.RFC3339)
	if state == StateRunning {
		_, err := s.db.Exec(`UPDATE batch_jobs SET state = ?, pause_reason = ?, started_at = CASE WHEN started_at = '' THEN ? ELSE started_at END, updated_at = ? WHERE id = ?`,
			state, pauseReason, now, now, jobID)
		return err
	}
	if state == StateDone || state == StateFailed {
		_, err := s.db.Exec(`UPDATE batch_jobs SET state = ?, pause_reason = ?, finished_at = ?, updated_at = ? WHERE id = ?`,
			state, pauseReason, now, now, jobID)
		return err
	}
	_, err := s.db.Exec(`UPDATE batch_jobs SET state = ?, pause_reason = ?, updated_at = ? WHERE id = ?`,
		state, pauseReason, now, jobID)
	return err
}

func (s *Store) setEngineJobID(jobID, engineJobID string) {
	_, _ = s.db.Exec(`UPDATE batch_jobs SET engine_job_id = ? WHERE id = ?`, engineJobID, jobID)
}

func (s *Store) recountJob(jobID string) error {
	var total, done, review, failed, skipped int
	row := s.db.QueryRow(`SELECT
		COUNT(*),
		COALESCE(SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END), 0),
		COALESCE(SUM(CASE WHEN status = 'needs_review' THEN 1 ELSE 0 END), 0),
		COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0),
		COALESCE(SUM(CASE WHEN status = 'skipped' THEN 1 ELSE 0 END), 0)
		FROM batch_job_items WHERE job_id = ?`, jobID)
	if err := row.Scan(&total, &done, &review, &failed, &skipped); err != nil {
		return err
	}
	now := time.Now().UTC().Format(time.RFC3339)
	_, err := s.db.Exec(`UPDATE batch_jobs SET total_files=?, done_files=?, review_files=?, failed_files=?, skipped_files=?, updated_at=? WHERE id=?`,
		total, done, review, failed, skipped, now, jobID)
	return err
}

type jobScanner interface{ Scan(dest ...any) error }

func scanJob(sc jobScanner) (Job, error) {
	var j Job
	err := sc.Scan(&j.ID, &j.Title, &j.FolderPath, &j.Task, &j.ScheduleMode, &j.OvernightStart, &j.OvernightEnd,
		&j.ModelID, &j.State, &j.PauseReason, &j.EngineJobID, &j.TotalFiles, &j.DoneFiles, &j.ReviewFiles,
		&j.FailedFiles, &j.SkippedFiles, &j.CreatedAt, &j.UpdatedAt, &j.StartedAt, &j.FinishedAt)
	return j, err
}

func newJobID() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return "bjob_" + hex.EncodeToString(b[:])
}

func defaultJobTitle(task, rootReal string) string {
	base := filepath.Base(rootReal)
	switch task {
	case TaskExtractInvoices:
		return "Extract invoices: " + base
	case TaskOCRScans:
		return "OCR scans: " + base
	case TaskTranscribeAudio:
		return "Transcribe audio: " + base
	case TaskTagSummarize:
		return "Tag & summarize: " + base
	default:
		return base
	}
}
