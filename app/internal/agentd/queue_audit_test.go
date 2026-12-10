// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agentd

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/schedule"
)

func TestDaemonQueueFullClearsDispatchedAndRetries(t *testing.T) {
	base := time.Date(2026, 12, 10, 10, 0, 0, 0, time.UTC)
	d, store, _, cur := newTestDaemon(t, base)
	d.cfg.EnsureEngine = func(context.Context) error { return nil }
	var ran atomic.Int32
	d.cfg.JobRunner = func(_ context.Context, j schedule.Job) (schedule.Job, schedule.RunRecord, error) {
		ran.Add(1)
		return store.RecordRunHistory(j.ID, schedule.RunResult{At: *cur, Status: "ok", Summary: "ran"})
	}

	job, err := store.Create(schedule.CreateInput{
		Title:        "Queued retry job",
		Kind:         schedule.KindAgent,
		Creator:      schedule.CreatorAgent,
		DueAt:        base.Add(-time.Minute),
		MissedPolicy: schedule.MissedCatchUp,
	})
	if err != nil {
		t.Fatal(err)
	}

	// Artificially saturate the queue so enqueueAgentJob rejects the job.
	d.jobMu.Lock()
	d.jobRunning = true
	d.jobQueue = make([]queuedAgentJob, maxQueuedAgentJobs)
	d.jobMu.Unlock()

	d.Tick(context.Background())

	d.mu.Lock()
	_, stillDispatched := d.dispatched[job.ID]
	d.mu.Unlock()
	if stillDispatched {
		t.Fatal("expected dispatched map entry to be deleted when queue is full")
	}

	// Drain fake queue slots and tick again: job must now claim and run.
	d.jobMu.Lock()
	d.jobQueue = nil
	d.jobRunning = false
	d.jobMu.Unlock()

	d.Tick(context.Background())
	d.WaitJobs()
	if ran.Load() != 1 {
		t.Fatalf("expected job to run once after queue freed, got %d", ran.Load())
	}
}
