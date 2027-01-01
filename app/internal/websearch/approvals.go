// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package websearch

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"strings"
	"sync"
	"time"
	"unicode"
)

const (
	// KindSearch identifies a search query list approval request.
	KindSearch = "search"
	// KindFetch identifies a single arbitrary URL fetch approval request.
	KindFetch = "fetch"
	// DefaultApprovalWait matches agent confirmWait so unanswered prompts expire safely.
	DefaultApprovalWait = 10 * time.Minute
	// MaxQueries caps the number of queries in one search call.
	MaxQueries = 8
	// MaxQueryRunes caps the length of a single outgoing search query.
	MaxQueryRunes = 300
)

// ApprovalRequest is emitted to the browser via SSE when a web search or non-result URL fetch requires user approval.
type ApprovalRequest struct {
	ID             string      `json:"id"`
	Kind           string      `json:"kind"` // "search" or "fetch"
	Queries        []string    `json:"queries,omitempty"`
	URL            string      `json:"url,omitempty"`
	Provider       string      `json:"provider,omitempty"`
	Host           string      `json:"host,omitempty"`
	Reason         string      `json:"reason,omitempty"`
	AutoApprove    bool        `json:"auto_approve,omitempty"`
	GuardTriggered bool        `json:"guard_triggered,omitempty"`
	GuardReason    string      `json:"guard_reason,omitempty"`
	GuardMatches   []LeakMatch `json:"guard_matches,omitempty"`
}

// ApprovalResponse is posted by the browser to allow (with edited queries) or decline a pending request.
type ApprovalResponse struct {
	Allow      bool     `json:"allow"`
	Queries    []string `json:"queries,omitempty"`
	AlwaysSkip bool     `json:"always_skip,omitempty"`
	NeverAllow bool     `json:"never_allow,omitempty"`
}

// Approvals coordinates pending web search and URL fetch approvals between the streaming agent loop and HTTP handlers.
type Approvals struct {
	mu      sync.Mutex
	pending map[string]chan ApprovalResponse
}

// Ask registers a pending approval, emits it via announce, and waits for Resolve, context cancellation, or timeout.
// Cancellation, timeout, or an unregistered id always returns Allow=false.
func (a *Approvals) Ask(ctx context.Context, req ApprovalRequest, announce func(ApprovalRequest), wait time.Duration) ApprovalResponse {
	if wait <= 0 {
		wait = DefaultApprovalWait
	}
	id, err := newApprovalID()
	if err != nil {
		return ApprovalResponse{Allow: false}
	}
	req.ID = id
	ch := make(chan ApprovalResponse, 1)
	a.mu.Lock()
	if a.pending == nil {
		a.pending = map[string]chan ApprovalResponse{}
	}
	a.pending[id] = ch
	a.mu.Unlock()
	defer func() {
		a.mu.Lock()
		delete(a.pending, id)
		a.mu.Unlock()
	}()
	announce(req)
	timer := time.NewTimer(wait)
	defer timer.Stop()
	select {
	case resp := <-ch:
		return resp
	case <-ctx.Done():
	case <-timer.C:
	}
	return ApprovalResponse{Allow: false}
}

// Resolve answers a pending approval request; returns false when the id is unknown or already resolved.
func (a *Approvals) Resolve(id string, resp ApprovalResponse) bool {
	a.mu.Lock()
	ch, ok := a.pending[id]
	delete(a.pending, id)
	a.mu.Unlock()
	if ok {
		ch <- resp
	}
	return ok
}

func newApprovalID() (string, error) {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(b[:]), nil
}

// CleanQueries trims whitespace, removes control characters, drops empty or duplicate entries, and enforces caps.
func CleanQueries(in []string) []string {
	out := make([]string, 0, min(len(in), MaxQueries))
	seen := map[string]bool{}
	for _, raw := range in {
		s := cleanQuery(raw)
		if s == "" || seen[strings.ToLower(s)] {
			continue
		}
		seen[strings.ToLower(s)] = true
		out = append(out, s)
		if len(out) >= MaxQueries {
			break
		}
	}
	return out
}

func cleanQuery(s string) string {
	var b strings.Builder
	for _, r := range s {
		if unicode.IsControl(r) {
			b.WriteByte(' ')
			continue
		}
		b.WriteRune(r)
	}
	clean := strings.Join(strings.Fields(b.String()), " ")
	runes := []rune(clean)
	if len(runes) > MaxQueryRunes {
		clean = strings.TrimSpace(string(runes[:MaxQueryRunes]))
	}
	return clean
}
