// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"errors"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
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
