// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"context"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestConcurrentStoresClaimJobOnce(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "scheduled.db")
	s1, err := Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer s1.Close()
	s2, err := Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer s2.Close()

	now := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)
	past := now.Add(-10 * time.Minute)
	j, err := s1.Create(CreateInput{
		Title:        "Daily summary",
		Kind:         KindAgent,
		Creator:      CreatorAgent,
		RRule:        "FREQ=DAILY",
		TZ:           "UTC",
		DTStart:      past,
		DueAt:        past,
		MissedPolicy: MissedCatchUp,
	})
	if err != nil {
		t.Fatal(err)
	}

	var runs atomic.Int32
	runFn := func(st *Store) func(context.Context, Job) {
		return func(_ context.Context, job Job) {
			runs.Add(1)
			_, _, err := st.RecordRunHistory(job.ID, RunResult{
				StartedAt: now,
				At:        now,
				Status:    "ok",
				Summary:   "done once",
			})
			if err != nil {
				t.Errorf("RecordRunHistory: %v", err)
			}
		}
	}
	c1 := NewClock(s1, runFn(s1))
	c1.now = func() time.Time { return now }
	c2 := NewClock(s2, runFn(s2))
	c2.now = func() time.Time { return now }

	var wg sync.WaitGroup
	wg.Add(2)
	go func() { defer wg.Done(); c1.Tick(context.Background()) }()
	go func() { defer wg.Done(); c2.Tick(context.Background()) }()
	wg.Wait()

	if runs.Load() != 1 {
		t.Fatalf("expected exactly 1 execution across concurrent stores, got %d", runs.Load())
	}
	after, err := s1.Get(j.ID)
	if err != nil {
		t.Fatal(err)
	}
	wantNext := past.AddDate(0, 0, 1)
	if !after.DueAt.Equal(wantNext) {
		t.Fatalf("DueAt = %v; want %v (must not double-advance RRULE)", after.DueAt, wantNext)
	}
}
