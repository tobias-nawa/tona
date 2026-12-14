// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agentd

import (
	"context"
	"log"
	"path/filepath"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/notify"
	"github.com/tobias-nawa/tona/app/internal/schedule"
)

const maxQueuedAgentJobs = 32

type queuedAgentJob struct {
	ctx context.Context
	job schedule.Job
}

// enqueueAgentJob dispatches job onto a bounded concurrency-1 background worker so slow or hung
// agent runs never block Tick or CatchUp reminder delivery. It returns false when stores are paused or the queue is full.
func (d *Daemon) enqueueAgentJob(ctx context.Context, job schedule.Job) bool {
	d.storeMu.RLock()
	if d.storesPaused {
		d.storeMu.RUnlock()
		return false
	}
	d.jobMu.Lock()
	if len(d.jobQueue) >= maxQueuedAgentJobs {
		d.jobMu.Unlock()
		d.storeMu.RUnlock()
		log.Printf("agentd: agent job queue full; deferring %s (%q)", job.ID, job.Title)
		return false
	}
	d.jobQueue = append(d.jobQueue, queuedAgentJob{ctx: ctx, job: job})
	d.jobWG.Add(1)
	if !d.jobRunning {
		d.jobRunning = true
		d.jobDone = make(chan struct{})
		go d.drainAgentJobs()
	}
	d.jobMu.Unlock()
	d.storeMu.RUnlock()
	return true
}

func (d *Daemon) drainAgentJobs() {
	for {
		d.jobMu.Lock()
		if len(d.jobQueue) == 0 {
			d.jobRunning = false
			if d.jobDone != nil {
				close(d.jobDone)
				d.jobDone = nil
			}
			d.jobMu.Unlock()
			return
		}
		item := d.jobQueue[0]
		d.jobQueue[0] = queuedAgentJob{}
		d.jobQueue = d.jobQueue[1:]
		if len(d.jobQueue) == 0 {
			d.jobQueue = nil
		}
		d.jobMu.Unlock()

		d.runAndNotifyAgentJob(item.ctx, item.job)
		d.jobWG.Done()
	}
}

// WaitJobs blocks until all enqueued background agent jobs have finished.
func (d *Daemon) WaitJobs() {
	d.jobWG.Wait()
}

// waitJobsContext blocks until all enqueued background agent jobs finish or ctx expires.
func (d *Daemon) waitJobsContext(ctx context.Context) error {
	for {
		d.jobMu.Lock()
		if !d.jobRunning {
			d.jobMu.Unlock()
			return nil
		}
		done := d.jobDone
		d.jobMu.Unlock()
		select {
		case <-done:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

func (d *Daemon) claimAgentDispatch(store *schedule.Store, j schedule.Job, now time.Time) bool {
	if store == nil {
		return false
	}
	d.mu.Lock()
	if prev, ok := d.dispatched[j.ID]; ok && prev.Equal(j.DueAt) {
		d.mu.Unlock()
		return false
	}
	d.mu.Unlock()
	claimed, err := store.ClaimJob(j.ID, d.owner, j.DueAt, now, schedule.DefaultLeaseTTL)
	if err != nil || !claimed {
		return false
	}
	d.mu.Lock()
	d.dispatched[j.ID] = j.DueAt
	d.mu.Unlock()
	return true
}

func (d *Daemon) clearDispatched(j schedule.Job) {
	d.mu.Lock()
	if prev, ok := d.dispatched[j.ID]; ok && prev.Equal(j.DueAt) {
		delete(d.dispatched, j.ID)
	}
	d.mu.Unlock()
}

func (d *Daemon) unclaimAgentDispatch(store *schedule.Store, j schedule.Job) {
	d.clearDispatched(j)
	if store != nil {
		_ = store.ReleaseJobClaim(j.ID, d.owner)
	}
}

// releaseDrainedJobClaim releases the SQLite lease for a queued job skipped while stores are paused or draining.
// Holding storeMu.RLock prevents PauseStores or Close from closing d.cfg.Store concurrently.
func (d *Daemon) releaseDrainedJobClaim(j schedule.Job) {
	d.clearDispatched(j)
	d.storeMu.RLock()
	store := d.cfg.Store
	if store != nil {
		_ = store.ReleaseJobClaim(j.ID, d.owner)
	}
	d.storeMu.RUnlock()
}

func (d *Daemon) runJobWithStore(ctx context.Context, store *schedule.Store, job schedule.Job) (schedule.Job, schedule.RunRecord, error) {
	// Open notes/documents stores on demand for the duration of this agent job so idle RSS stays minimal (#289).
	var noteStore *notes.Store
	var docStore *documents.Store
	if d.cfg.DataDir != "" {
		if ns, err := notes.Open(filepath.Join(d.cfg.DataDir, "notes")); err == nil {
			noteStore = ns
			defer ns.Close()
		}
		if ds, err := documents.Open(filepath.Join(d.cfg.DataDir, "documents")); err == nil {
			docStore = ds
			defer ds.Close()
		}
	}
	exec := &schedule.Executor{
		Store:     store,
		Engine:    d.cfg.Engine,
		Notes:     noteStore,
		Documents: docStore,
	}
	return exec.RunJob(ctx, job)
}

func (d *Daemon) runAndNotifyAgentJob(ctx context.Context, job schedule.Job) {
	store, release, ok := d.acquireStore()
	if !ok {
		d.releaseDrainedJobClaim(job)
		return
	}
	defer release()
	if err := d.cfg.EnsureEngine(ctx); err != nil {
		log.Printf("agentd: engine unavailable for job %s (%q): %v", job.ID, job.Title, err)
		if _, _, recErr := store.RecordRunHistory(job.ID, schedule.RunResult{
			StartedAt: d.now().UTC(),
			At:        d.now().UTC(),
			Model:     job.Model,
			Status:    "error",
			Summary:   "Could not reach or start Tona engine: " + err.Error(),
		}); recErr != nil {
			d.clearDispatched(job)
		}
		_ = store.ReleaseJobClaim(job.ID, d.owner)
		return
	}
	var (
		rec schedule.RunRecord
		err error
	)
	if d.cfg.JobRunner != nil {
		_, rec, err = d.cfg.JobRunner(ctx, job)
	} else {
		_, rec, err = d.runJobWithStore(ctx, store, job)
	}
	if err != nil {
		log.Printf("agentd: job %s (%q) failed: %v", job.ID, job.Title, err)
		d.unclaimAgentDispatch(store, job)
	}
	if d.cfg.Notifier == nil {
		return
	}
	now := d.now()
	if suppressed, _ := d.policyCurrent().Suppressed(now); suppressed {
		return
	}
	summary := rec.Summary
	if summary == "" && err != nil {
		summary = err.Error()
	}
	if summary == "" {
		summary = "Completed scheduled job."
	}
	n := notify.Notification{
		Title:   job.Title,
		Body:    summary,
		Actions: notify.DefaultActions,
		ItemIDs: []string{job.ID},
		Tag:     "tona-job-" + job.ID,
	}
	_, _ = d.cfg.Notifier.Send(ctx, n)
}
