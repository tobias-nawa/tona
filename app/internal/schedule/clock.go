// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"time"
)

// CatchUpSummary describes what fell due while tona-app was closed, shown once at startup.
type CatchUpSummary struct {
	Reminders int       `json:"reminders"`
	Jobs      int       `json:"jobs"`
	Text      string    `json:"text"`
	At        time.Time `json:"at"`
	Dismissed bool      `json:"dismissed"`
}

// Clock runs the stage-1 in-app scheduler while tona-app is open.
// Stage 2 (#292) plugs its agent runner into OnAgentJobDue; Stage 3 (#289) moves the clock to tona-agent.
type Clock struct {
	store         *Store
	owner         string
	now           func() time.Time
	onAgentJobDue func(context.Context, Job)

	mu        sync.Mutex
	catchUp   *CatchUpSummary
	triggered map[string]time.Time // job id -> due_at already dispatched to onAgentJobDue
}

// NewClock builds a clock over store. onAgentJobDue may be nil in stage 1.
func NewClock(store *Store, onAgentJobDue func(context.Context, Job)) *Clock {
	return &Clock{
		store:         store,
		owner:         NewLeaseOwner("tona-app"),
		now:           func() time.Time { return time.Now().UTC() },
		onAgentJobDue: onAgentJobDue,
		triggered:     map[string]time.Time{},
	}
}

// CatchUp evaluates everything that fell due while tona-app was closed.
// Agent jobs with MissedSkip are advanced without running; those with MissedCatchUp are counted and dispatched once.
func (c *Clock) CatchUp(ctx context.Context) (*CatchUpSummary, error) {
	now := c.now()
	jobs, err := c.store.List()
	if err != nil {
		return nil, err
	}
	var reminders, agentJobs int
	var toDispatch []Job
	for _, j := range jobs {
		remInc, jobInc, dispatch, err := c.evalCatchUpJob(j, now)
		if err != nil {
			return nil, err
		}
		reminders += remInc
		agentJobs += jobInc
		if dispatch {
			toDispatch = append(toDispatch, j)
		}
	}
	_ = c.store.setMeta("last_tick_at", fmtTime(now))
	var summary *CatchUpSummary
	if reminders+agentJobs > 0 {
		summary = &CatchUpSummary{
			Reminders: reminders,
			Jobs:      agentJobs,
			Text:      formatCatchUpText(reminders, agentJobs),
			At:        now,
		}
	}
	c.mu.Lock()
	c.catchUp = summary
	for _, j := range toDispatch {
		c.triggered[j.ID] = j.DueAt
	}
	c.mu.Unlock()
	if c.onAgentJobDue != nil {
		for _, j := range toDispatch {
			c.onAgentJobDue(ctx, j)
		}
	}
	return summary, nil
}

func (c *Clock) evalCatchUpJob(j Job, now time.Time) (reminders, agentJobs int, dispatch bool, err error) {
	if !j.IsDue(now) {
		return 0, 0, false, nil
	}
	if j.MissedPolicy == MissedSkip {
		claimed, err := c.store.ClaimJob(j.ID, c.owner, j.DueAt, now, DefaultLeaseTTL)
		if err != nil || !claimed {
			return 0, 0, false, err
		}
		if _, err := c.store.RecordRun(j.ID, RunResult{At: now, Status: "skipped", Summary: "Skipped while tona was closed"}); err != nil {
			_ = c.store.ReleaseJobClaim(j.ID, c.owner)
			return 0, 0, false, err
		}
		return 0, 0, false, nil
	}
	if j.Kind != KindAgent {
		return 1, 0, false, nil
	}
	if c.onAgentJobDue != nil {
		claimed, err := c.store.ClaimJob(j.ID, c.owner, j.DueAt, now, DefaultLeaseTTL)
		if err != nil || !claimed {
			return 0, 0, false, err
		}
		return 0, 1, true, nil
	}
	return 0, 1, false, nil
}

// Run ticks the in-app clock at interval until ctx is cancelled.
func (c *Clock) Run(ctx context.Context, interval time.Duration) {
	if interval <= 0 {
		interval = 15 * time.Second
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			c.Tick(ctx)
		}
	}
}

// Tick checks for newly due agent jobs without writing to SQLite when idle.
func (c *Clock) Tick(ctx context.Context) {
	if c.onAgentJobDue == nil {
		return
	}
	now := c.now()
	jobs, err := c.store.List()
	if err != nil {
		return
	}
	var candidates []Job
	active := make(map[string]struct{}, len(jobs))
	c.mu.Lock()
	for _, j := range jobs {
		active[j.ID] = struct{}{}
		if j.Kind != KindAgent || !j.IsDue(now) {
			continue
		}
		if prev, ok := c.triggered[j.ID]; ok && prev.Equal(j.DueAt) {
			continue
		}
		candidates = append(candidates, j)
	}
	for id := range c.triggered {
		if _, ok := active[id]; !ok {
			delete(c.triggered, id)
		}
	}
	c.mu.Unlock()
	var dispatch []Job
	for _, j := range candidates {
		claimed, err := c.store.ClaimJob(j.ID, c.owner, j.DueAt, now, DefaultLeaseTTL)
		if err != nil || !claimed {
			continue
		}
		c.mu.Lock()
		c.triggered[j.ID] = j.DueAt
		c.mu.Unlock()
		dispatch = append(dispatch, j)
	}
	for _, j := range dispatch {
		c.onAgentJobDue(ctx, j)
	}
}

// CatchUpSummary returns the startup summary if present and not yet dismissed.
func (c *Clock) CatchUpSummary() *CatchUpSummary {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.catchUp == nil || c.catchUp.Dismissed {
		return nil
	}
	cp := *c.catchUp
	return &cp
}

// DismissCatchUp marks the startup summary as dismissed for this session.
func (c *Clock) DismissCatchUp() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.catchUp != nil {
		c.catchUp.Dismissed = true
	}
}

func formatCatchUpText(reminders, jobs int) string {
	var parts []string
	if reminders == 1 {
		parts = append(parts, "1 reminder")
	} else if reminders > 1 {
		parts = append(parts, fmt.Sprintf("%d reminders", reminders))
	}
	if jobs == 1 {
		parts = append(parts, "1 job")
	} else if jobs > 1 {
		parts = append(parts, fmt.Sprintf("%d jobs", jobs))
	}
	return "While tona was closed: " + strings.Join(parts, ", ")
}
