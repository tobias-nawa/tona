// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"context"
	"sync"
	"time"
)

// DefaultApprovalWait matches the chat confirmation timeout; unanswered requests decline cleanly.
const DefaultApprovalWait = 10 * time.Minute

// ProposalItem describes one recurring reminder or agent job shown on the "Schedule these?" card (#292).
type ProposalItem struct {
	Title            string `json:"title"`
	Kind             string `json:"kind"`
	WhenSummary      string `json:"when_summary"`
	RRule            string `json:"rrule,omitempty"`
	Reads            string `json:"reads"`
	Writes           string `json:"writes"`
	Model            string `json:"model,omitempty"`
	ExpectedDuration string `json:"expected_duration,omitempty"`
	MissedPolicy     string `json:"missed_policy"`
	Prompt           string `json:"prompt,omitempty"`
}

// ApprovalRequest is emitted to the browser via SSE event "schedule_approval" before applying approved entries.
type ApprovalRequest struct {
	ID     string         `json:"id"`
	Action string         `json:"action,omitempty"`
	Items  []ProposalItem `json:"items"`
}

// Approvals coordinates pending "Schedule these?" approval cards between the streaming chat loop and HTTP handlers.
type Approvals struct {
	mu      sync.Mutex
	pending map[string]chan bool
}

// Ask registers a pending approval, emits it via announce, and waits for Resolve, cancel, or timeout.
// Cancellation, timeout, or an unknown id always returns false (nothing scheduled).
func (a *Approvals) Ask(ctx context.Context, req ApprovalRequest, announce func(ApprovalRequest), wait time.Duration) bool {
	if wait <= 0 {
		wait = DefaultApprovalWait
	}
	id, err := newID()
	if err != nil {
		return false
	}
	req.ID = id
	ch := make(chan bool, 1)
	a.mu.Lock()
	if a.pending == nil {
		a.pending = map[string]chan bool{}
	}
	a.pending[id] = ch
	a.mu.Unlock()
	defer func() {
		a.mu.Lock()
		delete(a.pending, id)
		a.mu.Unlock()
	}()
	if announce != nil {
		announce(req)
	}
	timer := time.NewTimer(wait)
	defer timer.Stop()
	select {
	case ok := <-ch:
		return ok
	case <-ctx.Done():
	case <-timer.C:
	}
	return false
}

// Resolve answers a pending approval card; returns false if the id is unknown or already resolved.
func (a *Approvals) Resolve(id string, allow bool) bool {
	a.mu.Lock()
	ch, ok := a.pending[id]
	delete(a.pending, id)
	a.mu.Unlock()
	if ok {
		ch <- allow
	}
	return ok
}
