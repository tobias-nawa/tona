// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"database/sql"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"time"
)

var idPattern = regexp.MustCompile(`^[0-9a-f]{32}$`)

// CreateInput holds the fields for a new scheduled entry.
type CreateInput struct {
	Title               string
	Details             string
	Kind                string // default: KindReminder
	Creator             string // default: CreatorYou
	RRule               string
	TZ                  string
	DTStart             time.Time
	DueAt               time.Time
	MissedPolicy        string // default: MissedCatchUp
	SourceRef           string
	Prompt              string
	Model               string
	Permissions         Permissions
	ExpectedDurationSec int
}

// UpdateInput holds editable fields for an existing scheduled entry.
type UpdateInput struct {
	Title        *string
	Details      *string
	RRule        *string
	DTStart      *time.Time
	DueAt        *time.Time
	MissedPolicy *string
	Paused       *bool
	Prompt       *string
	Model        *string
	Permissions  *Permissions
}

// RunResult records the outcome of one agent job execution (#292).
type RunResult struct {
	At               time.Time
	StartedAt        time.Time
	Model            string
	Summary          string
	DurationMS       int64
	ResultRef        string
	Status           string // "ok", "error", "skipped", "capped", "needs_approval"
	TaskID           string
	UndoSnapshotJSON string
	// Reserved marks a run whose daily-cap slot was taken with ReserveAgentRun before it started, so recording the
	// result must not be refused after the run already changed notes.
	Reserved bool
}

const selectCols = `id, title, details, kind, creator, rrule, tz, dtstart, due_at, missed_policy,
	paused, done, snoozed_until, last_run_at, last_run_summary, last_run_duration_ms,
	last_run_result_ref, last_run_status, source_ref, prompt, model, permissions_json,
	expected_duration_sec, created_at, updated_at`

// List returns all non-done entries (plus paused entries), ordered by next due time ascending.
func (s *Store) List() ([]Job, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rows, err := s.db.Query(`SELECT ` + selectCols + ` FROM jobs WHERE done = 0 ORDER BY paused ASC, due_at ASC, id ASC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	return scanJobs(rows)
}

// Get reads one scheduled entry by id.
func (s *Store) Get(id string) (Job, error) {
	if !idPattern.MatchString(id) {
		return Job{}, ErrNotFound
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.getLocked(id)
}

func (s *Store) getLocked(id string) (Job, error) {
	row := s.db.QueryRow(`SELECT `+selectCols+` FROM jobs WHERE id = ?`, id)
	j, err := scanJob(row)
	if errors.Is(err, sql.ErrNoRows) {
		return Job{}, ErrNotFound
	}
	return j, err
}

// Create validates and inserts a new scheduled entry.
func (s *Store) Create(in CreateInput) (Job, error) {
	j, err := s.buildJob(in)
	if err != nil {
		return Job{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.checkCapsLocked(j.Kind); err != nil {
		return Job{}, err
	}
	if err := s.insertLocked(j); err != nil {
		return Job{}, err
	}
	return j, nil
}

func (s *Store) checkCapsLocked(kind string) error {
	var total int
	if err := s.db.QueryRow(`SELECT COUNT(*) FROM jobs WHERE done = 0`).Scan(&total); err != nil {
		return err
	}
	if total >= MaxActiveJobs {
		return fmt.Errorf("%w: limit %d active entries", ErrJobCap, MaxActiveJobs)
	}
	if kind == KindAgent {
		var agents int
		if err := s.db.QueryRow(`SELECT COUNT(*) FROM jobs WHERE done = 0 AND kind = ?`, KindAgent).Scan(&agents); err != nil {
			return err
		}
		if agents >= MaxActiveAgentJobs {
			return fmt.Errorf("%w: limit %d active agent jobs", ErrJobCap, MaxActiveAgentJobs)
		}
	}
	return nil
}

func (s *Store) buildJob(in CreateInput) (Job, error) {
	title, err := cleanText(in.Title, MaxTitle, false)
	if err != nil {
		return Job{}, err
	}
	details, err := cleanText(in.Details, MaxDetails, true)
	if err != nil {
		return Job{}, err
	}
	prompt, err := cleanMultiline(in.Prompt, MaxPrompt)
	if err != nil {
		return Job{}, err
	}
	model, err := cleanText(in.Model, MaxModel, true)
	if err != nil {
		return Job{}, err
	}
	kind := defaultIfEmpty(in.Kind, KindReminder)
	creator := defaultIfEmpty(in.Creator, CreatorYou)
	policy := defaultIfEmpty(in.MissedPolicy, MissedCatchUp)
	if !validKind(kind) || !validCreator(creator) || !validPolicy(policy) {
		return Job{}, ErrInvalid
	}
	rrule, err := normalizeRRule(in.RRule)
	if err != nil {
		return Job{}, err
	}
	if in.DueAt.IsZero() {
		return Job{}, fmt.Errorf("%w: due_at is required", ErrInvalid)
	}
	dtstart := in.DTStart
	if dtstart.IsZero() {
		dtstart = in.DueAt
	}
	id, err := newID()
	if err != nil {
		return Job{}, err
	}
	now := s.now()
	return Job{
		ID:                  id,
		Title:               title,
		Details:             details,
		Kind:                kind,
		Creator:             creator,
		RRule:               rrule,
		TZ:                  defaultIfEmpty(in.TZ, "Local"),
		DTStart:             dtstart.UTC(),
		DueAt:               in.DueAt.UTC(),
		MissedPolicy:        policy,
		SourceRef:           strings.TrimSpace(in.SourceRef),
		Prompt:              prompt,
		Model:               model,
		Permissions:         in.Permissions,
		ExpectedDurationSec: max(0, in.ExpectedDurationSec),
		CreatedAt:           now,
		UpdatedAt:           now,
	}, nil
}

func normalizeRRule(raw string) (string, error) {
	rrule := strings.TrimSpace(raw)
	if rrule == "" {
		return "", nil
	}
	r, err := ParseRule(rrule)
	if err != nil {
		return "", err
	}
	return r.String(), nil
}

func (s *Store) insertLocked(j Job) error {
	_, err := s.db.Exec(`INSERT INTO jobs (`+selectCols+`)
		VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`,
		j.ID, j.Title, j.Details, j.Kind, j.Creator, j.RRule, j.TZ,
		fmtTime(j.DTStart), fmtTime(j.DueAt), j.MissedPolicy,
		boolInt(j.Paused), boolInt(j.Done), fmtTime(j.SnoozedUntil),
		fmtTime(j.LastRunAt), j.LastRunSummary, j.LastRunDurationMS,
		j.LastRunResultRef, j.LastRunStatus, j.SourceRef,
		j.Prompt, j.Model, marshalPermissions(j.Permissions), j.ExpectedDurationSec,
		fmtTime(j.CreatedAt), fmtTime(j.UpdatedAt))
	return err
}

// Update modifies editable fields of an existing entry.
func (s *Store) Update(id string, in UpdateInput) (Job, error) {
	if !idPattern.MatchString(id) {
		return Job{}, ErrNotFound
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	j, err := s.getLocked(id)
	if err != nil {
		return Job{}, err
	}
	if err := applyUpdate(&j, in); err != nil {
		return Job{}, err
	}
	j.UpdatedAt = s.now()
	if err := s.saveLocked(j); err != nil {
		return Job{}, err
	}
	return j, nil
}

func applyUpdate(j *Job, in UpdateInput) error {
	if in.Title != nil {
		t, err := cleanText(*in.Title, MaxTitle, false)
		if err != nil {
			return err
		}
		j.Title = t
	}
	if in.Details != nil {
		d, err := cleanText(*in.Details, MaxDetails, true)
		if err != nil {
			return err
		}
		j.Details = d
	}
	if in.RRule != nil {
		rr := strings.TrimSpace(*in.RRule)
		if rr != "" {
			r, err := ParseRule(rr)
			if err != nil {
				return err
			}
			rr = r.String()
		}
		j.RRule = rr
	}
	if in.DTStart != nil {
		j.DTStart = in.DTStart.UTC()
	}
	if in.DueAt != nil {
		if in.DueAt.IsZero() {
			return ErrInvalid
		}
		j.DueAt = in.DueAt.UTC()
		j.SnoozedUntil = time.Time{}
	}
	if in.MissedPolicy != nil {
		if !validPolicy(*in.MissedPolicy) {
			return ErrInvalid
		}
		j.MissedPolicy = *in.MissedPolicy
	}
	if in.Paused != nil {
		j.Paused = *in.Paused
	}
	return applyJobAgentFields(j, in)
}

func applyJobAgentFields(j *Job, in UpdateInput) error {
	if in.Prompt != nil {
		p, err := cleanMultiline(*in.Prompt, MaxPrompt)
		if err != nil {
			return err
		}
		j.Prompt = p
	}
	if in.Model != nil {
		m, err := cleanText(*in.Model, MaxModel, true)
		if err != nil {
			return err
		}
		j.Model = m
	}
	if in.Permissions != nil {
		j.Permissions = *in.Permissions
	}
	return nil
}

// Delete removes a scheduled entry permanently.
func (s *Store) Delete(id string) error {
	if !idPattern.MatchString(id) {
		return ErrNotFound
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	res, err := s.db.Exec("DELETE FROM jobs WHERE id = ?", id)
	if err != nil {
		return err
	}
	n, _ := res.RowsAffected()
	if n == 0 {
		return ErrNotFound
	}
	return nil
}

// MarkDone completes a one-off entry or advances a recurring entry to its next occurrence after now.
// For document-backed deadlines, it also notifies the registered document hook.
func (s *Store) MarkDone(id string, now time.Time) (Job, error) {
	if !idPattern.MatchString(id) {
		return Job{}, ErrNotFound
	}
	s.mu.Lock()
	j, err := s.getLocked(id)
	if err != nil {
		s.mu.Unlock()
		return Job{}, err
	}
	advanceOrComplete(&j, now)
	j.UpdatedAt = s.now()
	if err := s.saveLocked(j); err != nil {
		s.mu.Unlock()
		return Job{}, err
	}
	hook := s.onDocumentDone
	s.mu.Unlock()
	if j.Kind == KindDocument && j.SourceRef != "" && hook != nil {
		if err := hook(j.SourceRef, j.Done); err != nil {
			return j, err
		}
	}
	return j, nil
}

func advanceOrComplete(j *Job, now time.Time) {
	j.SnoozedUntil = time.Time{}
	if j.RRule == "" {
		j.Done = true
		return
	}
	r, err := ParseRule(j.RRule)
	if err != nil {
		j.Done = true
		return
	}
	loc := loadTZ(j.TZ)
	dtstart := j.DTStart.In(loc)
	anchor := now.In(loc)
	if j.DueAt.In(loc).After(anchor) {
		anchor = j.DueAt.In(loc)
	}
	next, ok := NextAfter(r, dtstart, anchor)
	if !ok {
		j.Done = true
		return
	}
	j.DueAt = next.UTC()
}

// Snooze delays a due reminder until `until` without altering its underlying recurrence rule.
func (s *Store) Snooze(id string, until time.Time) (Job, error) {
	if !idPattern.MatchString(id) {
		return Job{}, ErrNotFound
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	j, err := s.getLocked(id)
	if err != nil {
		return Job{}, err
	}
	j.SnoozedUntil = until.UTC()
	j.UpdatedAt = s.now()
	if err := s.saveLocked(j); err != nil {
		return Job{}, err
	}
	return j, nil
}

// SetPaused pauses or resumes an entry.
func (s *Store) SetPaused(id string, paused bool) (Job, error) {
	return s.Update(id, UpdateInput{Paused: &paused})
}

// RecordRun saves the latest execution summary/duration/result for an agent job, records run history, and advances
// the job to its next occurrence.
func (s *Store) RecordRun(id string, res RunResult) (Job, error) {
	j, _, err := s.RecordRunHistory(id, res)
	return j, err
}

func (s *Store) saveLocked(j Job) error {
	_, err := s.db.Exec(`UPDATE jobs SET
		title=?, details=?, kind=?, creator=?, rrule=?, tz=?, dtstart=?, due_at=?, missed_policy=?,
		paused=?, done=?, snoozed_until=?, last_run_at=?, last_run_summary=?, last_run_duration_ms=?,
		last_run_result_ref=?, last_run_status=?, source_ref=?, prompt=?, model=?, permissions_json=?,
		expected_duration_sec=?, updated_at=?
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

func (s *Store) setMeta(key, val string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, err := s.db.Exec(`INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)`, key, val)
	return err
}
