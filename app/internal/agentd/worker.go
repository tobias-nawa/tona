// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agentd

import (
	"context"
	"log"

	"github.com/tobias-nawa/tona/app/internal/schedule"
)

const maxQueuedAgentJobs = 32

type queuedAgentJob struct {
	ctx context.Context
	job schedule.Job
}

// enqueueAgentJob dispatches job onto a bounded concurrency-1 background worker so slow or hung
// agent runs never block Tick or CatchUp reminder delivery.
func (d *Daemon) enqueueAgentJob(ctx context.Context, job schedule.Job) {
	d.jobMu.Lock()
	if len(d.jobQueue) >= maxQueuedAgentJobs {
		d.jobMu.Unlock()
		log.Printf("agentd: agent job queue full; deferring %s (%q)", job.ID, job.Title)
		return
	}
	d.jobQueue = append(d.jobQueue, queuedAgentJob{ctx: ctx, job: job})
	d.jobWG.Add(1)
	if !d.jobRunning {
		d.jobRunning = true
		go d.drainAgentJobs()
	}
	d.jobMu.Unlock()
}

func (d *Daemon) drainAgentJobs() {
	for {
		d.jobMu.Lock()
		if len(d.jobQueue) == 0 {
			d.jobRunning = false
			d.jobMu.Unlock()
			return
		}
		item := d.jobQueue[0]
		d.jobQueue = d.jobQueue[1:]
		d.jobMu.Unlock()

		d.runAndNotifyAgentJob(item.ctx, item.job)
		d.jobWG.Done()
	}
}

// WaitJobs blocks until all enqueued background agent jobs have finished.
func (d *Daemon) WaitJobs() {
	d.jobWG.Wait()
}
