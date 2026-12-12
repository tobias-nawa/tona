// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"database/sql"
	"errors"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/migrate"
)

func createUndoableRun(t *testing.T, s *Store, summary string) (Job, RunRecord) {
	t.Helper()
	now := time.Date(2026, 12, 10, 9, 0, 0, 0, time.UTC)
	job := createJob(t, s, CreateInput{
		Title:   "Weekly summary",
		Kind:    KindAgent,
		Creator: CreatorAgent,
		RRule:   "FREQ=WEEKLY;BYDAY=FR",
		DueAt:   now,
		Model:   "Coder small",
	})
	_, rec, err := s.RecordRunHistory(job.ID, RunResult{
		StartedAt:        now,
		At:               now.Add(time.Second),
		Status:           "ok",
		Summary:          summary,
		UndoSnapshotJSON: `{"notes":[{"path":"Home","existed_before":true,"previous_text":"before"}]}`,
	})
	if err != nil {
		t.Fatalf("RecordRunHistory: %v", err)
	}
	return job, rec
}

func TestUndoRunConcurrentSerializesRevert(t *testing.T) {
	s := openTestStore(t)
	job, rec := createUndoableRun(t, s, "Updated weekly notes.")

	entered := make(chan struct{}, 2)
	release := make(chan struct{})
	var calls atomic.Int32
	revert := func(UndoSnapshot) error {
		calls.Add(1)
		entered <- struct{}{}
		<-release
		return nil
	}

	var (
		wg   sync.WaitGroup
		errs [2]error
		recs [2]RunRecord
	)
	wg.Add(2)
	go func() {
		defer wg.Done()
		recs[0], errs[0] = s.UndoRun(job.ID, rec.RunID, revert)
	}()
	<-entered

	started := make(chan struct{})
	go func() {
		defer wg.Done()
		close(started)
		recs[1], errs[1] = s.UndoRun(job.ID, rec.RunID, revert)
	}()
	<-started
	select {
	case <-entered:
		t.Error("second caller entered revert while first undo was still running")
	case <-time.After(30 * time.Millisecond):
	}
	close(release)
	wg.Wait()

	if got := calls.Load(); got != 1 {
		t.Fatalf("revert called %d times, want 1", got)
	}
	okCount, alreadyCount := 0, 0
	for i := range errs {
		switch {
		case errs[i] == nil:
			okCount++
			if recs[i].Status != "undone" || recs[i].CanUndo {
				t.Fatalf("winner record = %+v, want undone and CanUndo=false", recs[i])
			}
		case errors.Is(errs[i], ErrAlreadyUndone):
			alreadyCount++
		default:
			t.Fatalf("caller %d unexpected error: %v", i, errs[i])
		}
	}
	if okCount != 1 || alreadyCount != 1 {
		t.Fatalf("outcomes ok=%d alreadyUndone=%d, want 1 and 1", okCount, alreadyCount)
	}

	gotJob, err := s.Get(job.ID)
	if err != nil {
		t.Fatalf("Get job: %v", err)
	}
	wantSummary := "Undone: Updated weekly notes."
	if gotJob.LastRunStatus != "undone" || gotJob.LastRunSummary != wantSummary {
		t.Fatalf("job after undo: status=%q summary=%q, want undone / %q", gotJob.LastRunStatus, gotJob.LastRunSummary, wantSummary)
	}
	if strings.Count(gotJob.LastRunSummary, "Undone: ") != 1 {
		t.Fatalf("duplicate Undone prefix in %q", gotJob.LastRunSummary)
	}
}

func TestMarkUndoneRejectsAlreadyUndoneRow(t *testing.T) {
	s := openTestStore(t)
	job, rec := createUndoableRun(t, s, "Synced inbox.")

	if _, err := s.markUndone(job.ID, rec.RunID); err != nil {
		t.Fatalf("first markUndone: %v", err)
	}
	if _, err := s.markUndone(job.ID, rec.RunID); !errors.Is(err, ErrAlreadyUndone) {
		t.Fatalf("second markUndone err = %v, want ErrAlreadyUndone", err)
	}
	gotJob, err := s.Get(job.ID)
	if err != nil {
		t.Fatalf("Get job: %v", err)
	}
	if gotJob.LastRunSummary != "Undone: Synced inbox." {
		t.Fatalf("LastRunSummary = %q, want single Undone prefix", gotJob.LastRunSummary)
	}
}

func TestSubSecondTimestampsDayCountCapAndListOrder(t *testing.T) {
	s := openTestStore(t)
	day := time.Date(2026, 6, 15, 0, 0, 0, 0, time.UTC)
	job := createJob(t, s, CreateInput{
		Title:   "Sub-second cadence",
		Kind:    KindAgent,
		Creator: CreatorAgent,
		RRule:   "FREQ=DAILY",
		DueAt:   day,
		Model:   "Coder small",
	})

	t0 := time.Date(2026, 6, 15, 0, 0, 0, 123456000, time.UTC)
	t1 := time.Date(2026, 6, 15, 12, 0, 0, 0, time.UTC)
	t2 := time.Date(2026, 6, 15, 12, 0, 0, 100000000, time.UTC)
	t3 := time.Date(2026, 6, 15, 12, 0, 0, 120000000, time.UTC)
	// Insert out of chronological order to verify SQLite ORDER BY started_at DESC.
	for _, ts := range []time.Time{t1, t3, t0, t2} {
		if _, _, err := s.RecordRunHistory(job.ID, RunResult{
			StartedAt: ts,
			At:        ts.Add(time.Millisecond),
			Status:    "ok",
			Summary:   "ok",
		}); err != nil {
			t.Fatalf("RecordRunHistory(%v): %v", ts, err)
		}
	}

	gotDay, err := s.CountAgentRunsOnDay(day)
	if err != nil || gotDay != 4 {
		t.Fatalf("CountAgentRunsOnDay(2026-06-15) = %d (err %v), want 4", gotDay, err)
	}
	prevDay, err := s.CountAgentRunsOnDay(day.AddDate(0, 0, -1))
	if err != nil || prevDay != 0 {
		t.Fatalf("CountAgentRunsOnDay(2026-06-14) = %d (err %v), want 0", prevDay, err)
	}

	runs, err := s.ListRuns(job.ID, 10)
	if err != nil || len(runs) != 4 {
		t.Fatalf("ListRuns = %d rows (err %v), want 4", len(runs), err)
	}
	wantOrder := []time.Time{t3, t2, t1, t0}
	for i, want := range wantOrder {
		if !runs[i].StartedAt.Equal(want) {
			t.Fatalf("ListRuns[%d].StartedAt = %v, want %v", i, runs[i].StartedAt, want)
		}
	}

	for i := 4; i < MaxAgentRunsPerDay; i++ {
		ts := day.Add(time.Duration(i) * time.Minute)
		if _, _, err := s.RecordRunHistory(job.ID, RunResult{
			StartedAt: ts,
			At:        ts.Add(time.Second),
			Status:    "ok",
			Summary:   "ok",
		}); err != nil {
			t.Fatalf("run %d failed: %v", i+1, err)
		}
	}
	blockedAt := time.Date(2026, 6, 15, 0, 0, 0, 500000000, time.UTC)
	if _, _, err := s.RecordRunHistory(job.ID, RunResult{
		StartedAt: blockedAt,
		At:        blockedAt.Add(time.Second),
		Status:    "ok",
		Summary:   "should be blocked",
	}); !errors.Is(err, ErrDailyCap) {
		t.Fatalf("21st run at 00:00:00.5Z err = %v, want ErrDailyCap", err)
	}
}

func seedLegacyV3DB(t *testing.T, jobID string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "v3.db")
	raw, err := sql.Open("sqlite", migrate.SQLiteDSN(path, ""))
	if err != nil {
		t.Fatal(err)
	}
	v3SQL := ddl + `
	INSERT INTO jobs (
	  id, title, kind, creator, dtstart, due_at, snoozed_until, last_run_at, created_at, updated_at
	) VALUES (
	  '` + jobID + `', 'Legacy job', 'agent', 'agent',
	  '2026-06-15T09:00:00Z', '2026-06-15T09:00:00Z', '2026-06-15T09:30:00.5Z',
	  '2026-06-15T00:00:00.123456Z', '2026-06-14T08:00:00Z', '2026-06-15T09:00:00Z'
	);
	INSERT INTO schedule_runs (run_id, job_id, started_at, finished_at, status, undone_at) VALUES
	  ('11111111111111111111111111111111', '` + jobID + `', '2026-06-15T12:00:00Z', '2026-06-15T12:00:01Z', 'ok', ''),
	  ('22222222222222222222222222222222', '` + jobID + `', '2026-06-15T12:00:00.1Z', '2026-06-15T12:00:01.1Z', 'ok', '2026-06-15T12:01:00Z');
	PRAGMA user_version = 3;`
	if _, err := raw.Exec(v3SQL); err != nil {
		t.Fatal(err)
	}
	_ = raw.Close()
	return path
}

func TestSchemaV3ToV4NormalizesLegacyTimestamps(t *testing.T) {
	jobID := "0123456789abcdef0123456789abcdef"
	s, err := Open(seedLegacyV3DB(t, jobID))
	if err != nil {
		t.Fatalf("Open v3 DB failed: %v", err)
	}
	defer s.Close()

	var ver int
	if err := s.db.QueryRow(`PRAGMA user_version`).Scan(&ver); err != nil || ver != schemaVersion {
		t.Fatalf("user_version = %d (err %v), want %d", ver, err, schemaVersion)
	}
	var rawDue string
	if err := s.db.QueryRow(`SELECT due_at FROM jobs WHERE id = ?`, jobID).Scan(&rawDue); err != nil {
		t.Fatal(err)
	}
	if rawDue != "2026-06-15T09:00:00.000000000Z" {
		t.Fatalf("migrated due_at = %q, want fixed-width UTC timestamp", rawDue)
	}

	dueAt := time.Date(2026, 6, 15, 9, 0, 0, 0, time.UTC)
	claimed, err := s.ClaimJob(jobID, "owner-1", dueAt, dueAt.Add(time.Minute), DefaultLeaseTTL)
	if err != nil || !claimed {
		t.Fatalf("ClaimJob on migrated v3 row = (%v, %v), want (true, nil)", claimed, err)
	}
	runs, err := s.ListRuns(jobID, 10)
	if err != nil || len(runs) != 2 {
		t.Fatalf("ListRuns = %d rows (err %v), want 2", len(runs), err)
	}
	if runs[0].RunID != "22222222222222222222222222222222" || runs[1].RunID != "11111111111111111111111111111111" {
		t.Fatalf("migrated ListRuns order = [%s, %s], want newest fractional run first", runs[0].RunID, runs[1].RunID)
	}
	cnt, err := s.CountAgentRunsOnDay(time.Date(2026, 6, 15, 0, 0, 0, 0, time.UTC))
	if err != nil || cnt != 2 {
		t.Fatalf("CountAgentRunsOnDay after migration = %d (err %v), want 2", cnt, err)
	}
}
