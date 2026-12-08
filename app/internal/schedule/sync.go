// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"errors"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

// UpsertDocumentDeadline creates or updates a scheduled entry backed by a document deadline (#280).
func (s *Store) UpsertDocumentDeadline(dl DocumentDeadline) (Job, error) {
	ref := strings.TrimSpace(dl.SourceRef)
	if ref == "" || dl.DueAt.IsZero() {
		return Job{}, ErrInvalid
	}
	title, err := cleanText(dl.Title, MaxTitle, false)
	if err != nil {
		return Job{}, err
	}
	details, err := cleanText(dl.Details, MaxDetails, true)
	if err != nil {
		return Job{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	row := s.db.QueryRow(`SELECT `+selectCols+` FROM jobs WHERE source_ref = ?`, ref)
	existing, err := scanJob(row)
	if err == nil {
		existing.Title = title
		existing.Details = details
		existing.DueAt = dl.DueAt.UTC()
		existing.DTStart = dl.DueAt.UTC()
		existing.Done = dl.Done
		existing.UpdatedAt = s.now()
		if err := s.saveLocked(existing); err != nil {
			return Job{}, err
		}
		return existing, nil
	}
	if !errors.Is(err, sql.ErrNoRows) {
		return Job{}, err
	}
	return s.insertDocumentDeadlineLocked(ref, title, details, dl)
}

func (s *Store) insertDocumentDeadlineLocked(ref, title, details string, dl DocumentDeadline) (Job, error) {
	id, err := newID()
	if err != nil {
		return Job{}, err
	}
	now := s.now()
	j := Job{
		ID:           id,
		Title:        title,
		Details:      details,
		Kind:         KindDocument,
		Creator:      CreatorDocument,
		TZ:           "Local",
		DTStart:      dl.DueAt.UTC(),
		DueAt:        dl.DueAt.UTC(),
		MissedPolicy: MissedCatchUp,
		Done:         dl.Done,
		SourceRef:    ref,
		CreatedAt:    now,
		UpdatedAt:    now,
	}
	if err := s.insertLocked(j); err != nil {
		return Job{}, err
	}
	return j, nil
}

// SetDocumentDeadlineDone updates the done state of a document deadline when changed from the Documents view (#280).
func (s *Store) SetDocumentDeadlineDone(sourceRef string, done bool) error {
	ref := strings.TrimSpace(sourceRef)
	if ref == "" {
		return ErrInvalid
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	res, err := s.db.Exec(`UPDATE jobs SET done = ?, snoozed_until = '', updated_at = ? WHERE source_ref = ?`,
		boolInt(done), fmtTime(s.now()), ref)
	if err != nil {
		return err
	}
	n, _ := res.RowsAffected()
	if n == 0 {
		return ErrNotFound
	}
	return nil
}

// DeleteDocumentDeadline removes any scheduled reminder backed by sourceRef (e.g. "doc:<id>").
func (s *Store) DeleteDocumentDeadline(sourceRef string) error {
	ref := strings.TrimSpace(sourceRef)
	if ref == "" {
		return ErrInvalid
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	_, err := s.db.Exec(`DELETE FROM jobs WHERE source_ref = ?`, ref)
	return err
}

type scanner interface {
	Scan(dest ...any) error
}

func scanJob(sc scanner) (Job, error) {
	var j Job
	var dtstart, dueAt, snoozed, lastRun, permsJSON, created, updated string
	var paused, done int
	err := sc.Scan(
		&j.ID, &j.Title, &j.Details, &j.Kind, &j.Creator, &j.RRule, &j.TZ,
		&dtstart, &dueAt, &j.MissedPolicy, &paused, &done, &snoozed,
		&lastRun, &j.LastRunSummary, &j.LastRunDurationMS, &j.LastRunResultRef,
		&j.LastRunStatus, &j.SourceRef, &j.Prompt, &j.Model, &permsJSON,
		&j.ExpectedDurationSec, &created, &updated,
	)
	if err != nil {
		return Job{}, err
	}
	j.Paused = paused != 0
	j.Done = done != 0
	j.DTStart = parseTime(dtstart)
	j.DueAt = parseTime(dueAt)
	j.SnoozedUntil = parseTime(snoozed)
	j.LastRunAt = parseTime(lastRun)
	j.Permissions = parsePermissions(permsJSON)
	j.CreatedAt = parseTime(created)
	j.UpdatedAt = parseTime(updated)
	return j, nil
}

func scanJobs(rows *sql.Rows) ([]Job, error) {
	var out []Job
	for rows.Next() {
		j, err := scanJob(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, j)
	}
	return out, rows.Err()
}

func cleanText(s string, maxRunes int, allowEmpty bool) (string, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		if allowEmpty {
			return "", nil
		}
		return "", ErrInvalid
	}
	if !utf8.ValidString(s) || utf8.RuneCountInString(s) > maxRunes {
		return "", ErrInvalid
	}
	for _, r := range s {
		if unicode.IsControl(r) || unicode.Is(unicode.Cf, r) {
			return "", ErrInvalid
		}
	}
	return s, nil
}

func cleanMultiline(s string, maxRunes int) (string, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return "", nil
	}
	if !utf8.ValidString(s) || utf8.RuneCountInString(s) > maxRunes {
		return "", ErrInvalid
	}
	for _, r := range s {
		if r == '\n' || r == '\t' {
			continue
		}
		if unicode.IsControl(r) || unicode.Is(unicode.Cf, r) {
			return "", ErrInvalid
		}
	}
	return s, nil
}

func validKind(k string) bool    { return k == KindReminder || k == KindAgent || k == KindDocument }
func validCreator(c string) bool { return c == CreatorYou || c == CreatorAgent || c == CreatorDocument }
func validPolicy(p string) bool  { return p == MissedCatchUp || p == MissedSkip }

func defaultIfEmpty(v, def string) string {
	if strings.TrimSpace(v) == "" {
		return def
	}
	return strings.TrimSpace(v)
}

func newID() (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(b[:]), nil
}

func fmtTime(t time.Time) string {
	if t.IsZero() {
		return ""
	}
	return t.UTC().Format(time.RFC3339Nano)
}

func parseTime(s string) time.Time {
	if s == "" {
		return time.Time{}
	}
	t, _ := time.Parse(time.RFC3339Nano, s)
	return t
}

func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

func loadTZ(name string) *time.Location {
	if name == "" || name == "Local" {
		return time.Local
	}
	loc, err := time.LoadLocation(name)
	if err != nil {
		return time.Local
	}
	return loc
}
