// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

const slowGateTimeout = 15 * time.Second

func waitCtx(ctx context.Context, d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}

type slowLatch struct {
	prefill chan struct{}
	tail    chan struct{}
	abort   chan struct{}
}

type slowGate struct {
	mu     sync.Mutex
	armed  *slowLatch
	active *slowLatch
}

func closeOnce(ch chan struct{}) {
	if ch == nil {
		return
	}
	select {
	case <-ch:
	default:
		close(ch)
	}
}

func (g *slowGate) hold(prefill, tail bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	l := &slowLatch{abort: make(chan struct{})}
	if prefill {
		l.prefill = make(chan struct{})
	}
	if tail {
		l.tail = make(chan struct{})
	}
	g.armed = l
}

func (g *slowGate) take() *slowLatch {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.armed == nil {
		return nil
	}
	l := g.armed
	g.armed = nil
	g.active = l
	return l
}

func (g *slowGate) release(phase string) {
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, l := range []*slowLatch{g.active, g.armed} {
		if l == nil {
			continue
		}
		if phase == "prefill" || phase == "all" {
			closeOnce(l.prefill)
		}
		if phase == "tail" || phase == "all" {
			closeOnce(l.tail)
		}
	}
}

func (g *slowGate) reset() {
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, l := range []*slowLatch{g.active, g.armed} {
		if l == nil {
			continue
		}
		closeOnce(l.abort)
	}
	g.active = nil
	g.armed = nil
}

func waitCtxOrLatch(ctx context.Context, ch, abort <-chan struct{}, fallback time.Duration) bool {
	if ch == nil {
		return waitCtx(ctx, fallback)
	}
	t := time.NewTimer(slowGateTimeout)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-abort:
		return false
	case <-ch:
		return true
	case <-t.C:
		return true
	}
}

// slowTimings returns fallback (prefill, tail) delays when no control-port latch is armed.
func slowTimings(body string) (time.Duration, time.Duration) {
	prefill := 450 * time.Millisecond
	tail := 700 * time.Millisecond
	if strings.Contains(body, "First slow question") {
		prefill = 1500 * time.Millisecond
		tail = 5 * time.Second
	} else if strings.Contains(body, "Another slow prompt") ||
		strings.Contains(body, "Tell me about quokkas") ||
		strings.Contains(body, "Erste Streaming-Frage") {
		tail = 5 * time.Second
	}
	return prefill, tail
}

func (e *fakeEngine) slowControl(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	switch q.Get("action") {
	case "hold":
		e.slow.hold(q.Get("prefill") == "1", q.Get("tail") == "1")
	case "release":
		phase := q.Get("phase")
		if phase == "" {
			phase = "all"
		}
		e.slow.release(phase)
	default:
		http.Error(w, "unknown slow action", http.StatusBadRequest)
	}
}

func (e *fakeEngine) streamSlow(w http.ResponseWriter, r *http.Request) {
	latch := e.slow.take()
	raw, _ := io.ReadAll(io.LimitReader(r.Body, 64<<10))
	body := string(raw)
	reply := "on islands off Western Australia."
	if strings.Contains(body, "Urgent now") {
		reply = "immediately after Send now."
	} else if strings.Contains(body, "Queued follow-up") {
		reply = "from the queued follow-up turn."
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.WriteHeader(http.StatusOK)
	rc := http.NewResponseController(w)
	_ = rc.Flush()
	prefillWait, tailWait := slowTimings(body)
	var prefillCh, tailCh, abortCh <-chan struct{}
	if latch != nil {
		prefillCh, tailCh, abortCh = latch.prefill, latch.tail, latch.abort
		prefillWait, tailWait = 0, 0
	}
	if prefillCh != nil || prefillWait > 0 {
		if !waitCtxOrLatch(r.Context(), prefillCh, abortCh, prefillWait) {
			return
		}
	}
	_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Answer \"}}]}\n\n"))
	_ = rc.Flush()
	if tailCh != nil || tailWait > 0 {
		if !waitCtxOrLatch(r.Context(), tailCh, abortCh, tailWait) {
			return
		}
	}
	_, _ = fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n\ndata: [DONE]\n\n", reply)
	_ = rc.Flush()
}
