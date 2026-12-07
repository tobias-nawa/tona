// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"sync"
	"time"
)

// confirmWait is how long a question waits for the user.
const confirmWait = 10 * time.Minute

// Confirms holds the questions that wait for an answer from the browser.
type Confirms struct {
	mu      sync.Mutex
	pending map[string]chan bool
}

// Ask registers a question, tells the caller its id through announce, and waits for Resolve. No answer, a closed
// request or a timeout is a no.
func (c *Confirms) Ask(ctx context.Context, announce func(id string), wait time.Duration) bool {
	id, err := newID()
	if err != nil {
		return false
	}
	ch := make(chan bool, 1)
	c.mu.Lock()
	if c.pending == nil {
		c.pending = map[string]chan bool{}
	}
	c.pending[id] = ch
	c.mu.Unlock()
	defer func() {
		c.mu.Lock()
		delete(c.pending, id)
		c.mu.Unlock()
	}()
	announce(id)
	t := time.NewTimer(wait)
	defer t.Stop()
	select {
	case ok := <-ch:
		return ok
	case <-ctx.Done():
	case <-t.C:
	}
	return false
}

// Resolve answers a question; false when there is no such question (any more).
func (c *Confirms) Resolve(id string, allow bool) bool {
	c.mu.Lock()
	ch, ok := c.pending[id]
	delete(c.pending, id)
	c.mu.Unlock()
	if ok {
		ch <- allow
	}
	return ok
}
