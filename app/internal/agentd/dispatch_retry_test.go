// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package agentd

import (
	"context"
	"errors"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/notify"
	"github.com/tobias-nawa/tona/app/internal/schedule"
)

func TestAgentDispatchRetriesAfterTransientRunnerError(t *testing.T) {
	base := time.Date(2026, 4, 15, 12, 0, 0, 0, time.UTC)
	d, store, _, _ := newTestDaemon(t, base)

	if _, err := store.Create(schedule.CreateInput{
		Title: "Morning briefing",
		Kind:  schedule.KindAgent,
		DueAt: base.Add(-time.Minute),
	}); err != nil {
		t.Fatalf("store.Create: %v", err)
	}

	var calls atomic.Int32
	d.cfg.EnsureEngine = func(context.Context) error { return nil }
	d.cfg.JobRunner = func(_ context.Context, j schedule.Job) (schedule.Job, schedule.RunRecord, error) {
		if calls.Add(1) == 1 {
			return j, schedule.RunRecord{}, errors.New("transient runner error")
		}
		return store.RecordRunHistory(j.ID, schedule.RunResult{
			At:      base,
			Status:  "ok",
			Summary: "Recovered on retry",
		})
	}

	d.Tick(context.Background())
	d.WaitJobs()
	if got := calls.Load(); got != 1 {
		t.Fatalf("after first tick calls = %d, want 1", got)
	}

	// Second tick must retry the same DueAt because transient error cleared dispatched + lease.
	d.Tick(context.Background())
	d.WaitJobs()
	if got := calls.Load(); got != 2 {
		t.Fatalf("after retry tick calls = %d, want 2", got)
	}
}

func TestAgentDispatchClearsOnPausedAcquireAndEngineRecordError(t *testing.T) {
	base := time.Date(2026, 4, 15, 12, 0, 0, 0, time.UTC)
	d, store, _, _ := newTestDaemon(t, base)

	job, err := store.Create(schedule.CreateInput{
		Title: "Digest",
		Kind:  schedule.KindAgent,
		DueAt: base.Add(-time.Minute),
	})
	if err != nil {
		t.Fatalf("store.Create: %v", err)
	}
	if !d.claimAgentDispatch(store, job, base) {
		t.Fatal("claimAgentDispatch failed")
	}
	d.storeMu.Lock()
	d.storesPaused = true
	d.storeMu.Unlock()

	d.runAndNotifyAgentJob(context.Background(), job)
	assertNotDispatched(t, d, job.ID, "acquireStore returned !ok")

	d.storeMu.Lock()
	d.storesPaused = false
	d.storeMu.Unlock()
	_ = store.ReleaseJobClaim(job.ID, d.owner)

	ghost := schedule.Job{ID: "sched_deadbeef", Title: "Missing", Kind: schedule.KindAgent, DueAt: base}
	d.mu.Lock()
	d.dispatched[ghost.ID] = ghost.DueAt
	d.mu.Unlock()
	d.cfg.EnsureEngine = func(context.Context) error { return errors.New("engine down") }

	d.runAndNotifyAgentJob(context.Background(), ghost)
	assertNotDispatched(t, d, ghost.ID, "RecordRunHistory failed on EnsureEngine error")
}

func assertNotDispatched(t *testing.T, d *Daemon, jobID, reason string) {
	t.Helper()
	d.mu.Lock()
	_, wedged := d.dispatched[jobID]
	d.mu.Unlock()
	if wedged {
		t.Fatalf("dispatched[%s] remained wedged after %s", jobID, reason)
	}
}

func newResumableTestDaemon(t *testing.T, base time.Time) (*Daemon, *schedule.Store, *stubNotifier, *atomic.Int32) {
	t.Helper()
	dir := t.TempDir()
	store, err := schedule.Open(filepath.Join(dir, "scheduled.db"))
	if err != nil {
		t.Fatalf("open schedule: %v", err)
	}
	pol, err := notify.OpenPolicy(filepath.Join(dir, "notify-policy.json"))
	if err != nil {
		t.Fatalf("open policy: %v", err)
	}
	notif := &stubNotifier{}
	var runnerCalls atomic.Int32
	d, err := New(Config{
		Port:         "8668",
		DataDir:      dir,
		Store:        store,
		Policy:       pol,
		Notifier:     notif,
		EnsureEngine: func(context.Context) error { return nil },
		JobRunner: func(_ context.Context, j schedule.Job) (schedule.Job, schedule.RunRecord, error) {
			runnerCalls.Add(1)
			return j, schedule.RunRecord{Summary: "ok"}, nil
		},
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	d.now = func() time.Time { return base }
	t.Cleanup(func() { _ = d.Close() })
	return d, store, notif, &runnerCalls
}

func TestResumeStoresClearsDedupMapsForRestoredJobs(t *testing.T) {
	base := time.Date(2026, 4, 15, 12, 0, 0, 0, time.UTC)
	d, store, notif, runnerCalls := newResumableTestDaemon(t, base)

	dueAt := base.Add(-time.Minute)
	if _, err := store.Create(schedule.CreateInput{
		Title: "Pay rent", Kind: schedule.KindReminder, DueAt: dueAt,
	}); err != nil {
		t.Fatalf("create reminder: %v", err)
	}
	agentJob, err := store.Create(schedule.CreateInput{
		Title: "Daily summary", Kind: schedule.KindAgent, DueAt: dueAt,
	})
	if err != nil {
		t.Fatalf("create agent job: %v", err)
	}

	d.Tick(context.Background())
	d.WaitJobs()
	if notif.count() != 2 || runnerCalls.Load() != 1 {
		t.Fatalf("pre-pause state: notif=%d calls=%d, want 2 and 1", notif.count(), runnerCalls.Load())
	}

	// Simulate restoring a pre-run backup snapshot across PauseStores -> ResumeStores.
	_ = store.ReleaseJobClaim(agentJob.ID, d.owner)
	if err := d.PauseStores(context.Background()); err != nil {
		t.Fatalf("PauseStores: %v", err)
	}
	if err := d.ResumeStores(); err != nil {
		t.Fatalf("ResumeStores: %v", err)
	}

	d.mu.Lock()
	remCached, dispCached := len(d.notifiedDue), len(d.dispatched)
	d.mu.Unlock()
	if remCached != 0 || dispCached != 0 {
		t.Fatalf("dedup maps not cleared on ResumeStores: notifiedDue=%d dispatched=%d", remCached, dispCached)
	}

	d.Tick(context.Background())
	d.WaitJobs()
	if runnerCalls.Load() != 2 || notif.count() < 4 {
		t.Fatalf("post-resume dispatch failed: calls=%d notif=%d", runnerCalls.Load(), notif.count())
	}
}
