// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package batchjobs

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

// BusyCheck reports whether foreground work (coding agent or active chat stream) should pause background batch jobs.
type BusyCheck func(ctx context.Context) (busy bool, reason string)

// Runner executes queued batch jobs politely one file at a time in the background (#61).
type Runner struct {
	Store     *Store
	Processor *Processor
	Engine    *engine.Client
	Busy      BusyCheck
	Now       func() time.Time

	mu     sync.Mutex
	wakeCh chan struct{}
}

// NewRunner constructs a background batch runner.
func NewRunner(store *Store, proc *Processor, eng *engine.Client, busy BusyCheck) *Runner {
	return &Runner{
		Store:     store,
		Processor: proc,
		Engine:    eng,
		Busy:      busy,
		Now:       time.Now,
		wakeCh:    make(chan struct{}, 1),
	}
}

// Wake nudges the background loop immediately after a job is created, resumed, or retried.
func (r *Runner) Wake() {
	if r == nil {
		return
	}
	select {
	case r.wakeCh <- struct{}{}:
	default:
	}
}

// Run polls and processes queued jobs until ctx is canceled.
func (r *Runner) Run(ctx context.Context, interval time.Duration) {
	if interval <= 0 {
		interval = time.Second
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		r.Step(ctx)
		select {
		case <-ctx.Done():
			return
		case <-r.wakeCh:
		case <-ticker.C:
		}
	}
}

// Step performs one scheduling pass: checks schedule windows and foreground busy state, then processes up to one item.
func (r *Runner) Step(ctx context.Context) bool {
	if r == nil || r.Store == nil || r.Processor == nil {
		return false
	}
	r.mu.Lock()
	defer r.mu.Unlock()

	jobs, err := r.Store.ListJobs()
	if err != nil {
		return false
	}
	ready := r.collectReadyJobs(jobs, r.now())
	if len(ready) == 0 {
		return false
	}
	if busy, busyReason := r.checkBusy(ctx); busy {
		r.markJobsBusy(ready, busyReason)
		return false
	}
	return r.runOneItem(ctx, ready[0])
}

func (r *Runner) collectReadyJobs(jobs []Job, now time.Time) []Job {
	var ready []Job
	for _, j := range jobs {
		if !isRunnableJobState(j.State) {
			continue
		}
		if j.ScheduleMode == ScheduleOvernight && !InOvernightWindow(now, j.OvernightStart, j.OvernightEnd) {
			msg := fmt.Sprintf("Waiting for overnight window (%02d:00-%02d:00)", j.OvernightStart, j.OvernightEnd)
			if j.State != StateWaitingWindow || j.PauseReason != msg {
				_ = r.Store.setJobState(j.ID, StateWaitingWindow, msg)
			}
			continue
		}
		ready = append(ready, j)
	}
	return ready
}

func (r *Runner) markJobsBusy(ready []Job, reason string) {
	for _, j := range ready {
		if j.State != StatePausedBusy || j.PauseReason != reason {
			_ = r.Store.setJobState(j.ID, StatePausedBusy, reason)
		}
	}
}

func (r *Runner) runOneItem(ctx context.Context, j Job) bool {
	if ctx.Err() != nil {
		return false
	}
	item, ok, err := r.Store.claimNextItem(j.ID)
	if err != nil {
		return false
	}
	if !ok {
		r.completeJob(ctx, j)
		return true
	}
	if j.State != StateRunning {
		_ = r.Store.setJobState(j.ID, StateRunning, "")
	}
	bgCtx := engine.WithBackgroundContext(ctx)
	r.ensureEngineJob(bgCtx, &j, item.RelPath)

	itemCtx := engine.WithScopedSessionID(ctx, "tona-agent-"+j.ID, false)
	outcome := r.Processor.ProcessFile(itemCtx, j.FolderPath, item.RelPath, j.Task, j.ModelID)
	if ctx.Err() != nil {
		return false
	}
	_ = r.Store.finishItem(item.ID, j.ID, outcome)
	r.maybeFinishJob(bgCtx, j.ID)
	return true
}

func (r *Runner) ensureEngineJob(bgCtx context.Context, j *Job, relPath string) {
	if j.EngineJobID != "" || r.Engine == nil {
		return
	}
	if ejid, err := r.Engine.RegisterJob(bgCtx, EngineJobKind(j.Task), j.Title, relPath); err == nil && ejid != "" {
		r.Store.setEngineJobID(j.ID, ejid)
		j.EngineJobID = ejid
	}
}

func (r *Runner) maybeFinishJob(bgCtx context.Context, jobID string) {
	latest, err := r.Store.GetJob(jobID)
	if err != nil {
		return
	}
	if latest.State == StatePaused || latest.State == StateCancelled {
		if latest.State == StateCancelled && latest.EngineJobID != "" && r.Engine != nil {
			_ = r.Engine.CancelJob(bgCtx, latest.EngineJobID)
		}
		return
	}
	processed := latest.DoneFiles + latest.ReviewFiles + latest.FailedFiles + latest.SkippedFiles
	if latest.TotalFiles-processed <= 0 {
		r.completeJob(bgCtx, latest)
	}
}

func (r *Runner) completeJob(ctx context.Context, j Job) {
	_ = r.Store.setJobState(j.ID, StateDone, "")
	if j.EngineJobID != "" && r.Engine != nil {
		_ = r.Engine.CancelJob(engine.WithBackgroundContext(ctx), j.EngineJobID)
		r.Store.setEngineJobID(j.ID, "")
	}
}

func (r *Runner) checkBusy(ctx context.Context) (bool, string) {
	if r.Busy != nil {
		if busy, reason := r.Busy(ctx); busy {
			if reason == "" {
				reason = "Paused while you work"
			}
			return true, reason
		}
	}
	if r.Engine != nil {
		st := r.Engine.StatusInfo(ctx)
		if st.CodingActive || (st.Scheduler != nil && (st.Scheduler.CodingActive || st.Scheduler.CodingWaiting > 0)) {
			return true, "Paused while coding agent is active"
		}
	}
	return false, ""
}

func (r *Runner) now() time.Time {
	if r.Now != nil {
		return r.Now()
	}
	return time.Now()
}

func isRunnableJobState(state string) bool {
	switch state {
	case StateQueued, StateRunning, StatePausedBusy, StateWaitingWindow:
		return true
	}
	return false
}

// InOvernightWindow reports whether local time t falls within [startHour, endHour), handling midnight wrap-around.
func InOvernightWindow(t time.Time, startHour, endHour int) bool {
	h := t.Hour()
	if startHour == endHour {
		return true
	}
	if startHour < endHour {
		return h >= startHour && h < endHour
	}
	return h >= startHour || h < endHour
}
