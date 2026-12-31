// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// forgetRetryEvery is how often the queue tries again while a wish waits. The engine may be off for days; a try is one
// small local request, and it only runs while something waits.
const forgetRetryEvery = 30 * time.Second

// forgetCallTimeout bounds one delete call: the engine removes files of up to the size of the prompt cache folder.
const forgetCallTimeout = 60 * time.Second

type forgetFile struct {
	Version  int      `json:"version"`
	Sessions []string `json:"sessions,omitempty"`
	All      bool     `json:"all,omitempty"`
}

// ForgetQueue keeps the wish to delete what the engine stored for a chat (or for all chats) until the engine has done
// it: the user deleted the chat in the app, the engine was off or answered with an error. Stored in the app's data
// folder, mode 0600; it holds chat ids only, no text.
type ForgetQueue struct {
	path    string
	mu      sync.Mutex
	gen     uint64
	sessGen map[string]uint64
}

// NewForgetQueue opens the queue file at path; a missing file is an empty queue.
func NewForgetQueue(path string) *ForgetQueue { return &ForgetQueue{path: path} }

func (q *ForgetQueue) read() (forgetFile, error) {
	f := forgetFile{Version: 1}
	raw, err := os.ReadFile(q.path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return f, nil
		}
		log.Printf("forget queue: read %s: %v", q.path, err)
		return forgetFile{}, err
	}
	if err := json.Unmarshal(raw, &f); err != nil {
		log.Printf("forget queue: corrupt %s (%v); preserving file", q.path, err)
		return forgetFile{}, err
	}
	if f.Version != 1 {
		err := fmt.Errorf("unsupported version %d", f.Version)
		log.Printf("forget queue: corrupt %s (%v); preserving file", q.path, err)
		return forgetFile{}, err
	}
	return f, nil
}

func (q *ForgetQueue) write(f forgetFile) error {
	if len(f.Sessions) == 0 && !f.All {
		if err := os.Remove(q.path); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		return nil
	}
	f.Version = 1
	raw, err := json.Marshal(f)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(q.path), 0o700); err != nil {
		return err
	}
	tmp := q.path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, q.path)
}

func (q *ForgetQueue) bumpSession(session string) {
	if q.sessGen == nil {
		q.sessGen = make(map[string]uint64)
	}
	q.sessGen[session]++
}

// Add keeps the wish for one chat (the session name, see ChatSessionName), once.
func (q *ForgetQueue) Add(session string) error {
	q.mu.Lock()
	defer q.mu.Unlock()
	f, err := q.read()
	if err != nil {
		return err
	}
	for _, s := range f.Sessions {
		if s == session {
			q.bumpSession(session)
			return nil
		}
	}
	f.Sessions = append(f.Sessions, session)
	if err := q.write(f); err != nil {
		return err
	}
	q.bumpSession(session)
	return nil
}

// AddAll keeps the wish to delete every stored chat; it covers the single wishes.
func (q *ForgetQueue) AddAll() error {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.gen++
	return q.write(forgetFile{All: true})
}

// Pending reports how many wishes wait (all chats count as one).
func (q *ForgetQueue) Pending() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	f, err := q.read()
	if err != nil {
		return 0
	}
	if f.All {
		return 1
	}
	return len(f.Sessions)
}

// Flush sends the waiting wishes to the engine, oldest first, and keeps those that did not go through. It stops at the
// first failure (the engine is off, busy, or broken) and returns it; the wishes it could not send stay. An engine that
// has no delete call gets nothing sent and the wishes are dropped: they cannot be done there.
func (q *ForgetQueue) Flush(ctx context.Context, c *Client) (ForgetResult, error) {
	var sum ForgetResult
	q.mu.Lock()
	f, err := q.read()
	gen := q.gen
	snap := make(map[string]uint64, len(f.Sessions))
	for _, s := range f.Sessions {
		snap[s] = q.sessGen[s]
	}
	q.mu.Unlock()
	if err != nil {
		return sum, err
	}
	if f.All {
		r, err := q.send(ctx, c, "", true)
		if err != nil && !refusedForGood(err) {
			return sum, err
		}
		sum = addForgot(sum, r)
		q.mu.Lock()
		defer q.mu.Unlock()
		cur, rerr := q.read()
		if rerr != nil {
			return sum, rerr
		}
		if q.gen == gen {
			cur.All = false
		}
		return sum, q.write(cur)
	}
	for _, s := range f.Sessions {
		r, err := q.send(ctx, c, s, false)
		if err != nil && !refusedForGood(err) {
			return sum, err
		}
		sum = addForgot(sum, r)
		q.mu.Lock()
		cur, rerr := q.read()
		if rerr != nil {
			q.mu.Unlock()
			return sum, rerr
		}
		var werr error
		if q.sessGen[s] == snap[s] {
			cur.Sessions = without(cur.Sessions, s)
			werr = q.write(cur)
			if werr == nil {
				delete(q.sessGen, s)
			}
		}
		q.mu.Unlock()
		if werr != nil {
			return sum, werr
		}
	}
	return sum, nil
}

func (q *ForgetQueue) send(ctx context.Context, c *Client, session string, all bool) (ForgetResult, error) {
	cctx, cancel := context.WithTimeout(ctx, forgetCallTimeout)
	defer cancel()
	r, err := c.Forget(cctx, session, all)
	if errors.Is(err, ErrForgetUnsupported) {
		return ForgetResult{}, nil
	}
	return r, err
}

// refusedForGood is an answer that asking again cannot change: the engine says the request itself is wrong (400).
func refusedForGood(err error) bool {
	var he *HTTPError
	return errors.As(err, &he) && he.Status == http.StatusBadRequest
}

func addForgot(a, b ForgetResult) ForgetResult {
	a.Files += b.Files
	a.Stash += b.Stash
	a.Bytes += b.Bytes
	a.Lookback += b.Lookback
	a.Memory += b.Memory
	a.MemoryKept += b.MemoryKept
	return a
}

func without(list []string, s string) []string {
	out := list[:0:0]
	for _, v := range list {
		if v != s {
			out = append(out, v)
		}
	}
	return out
}

// Start tries the waiting wishes once at once and then every forgetRetryEvery while any wait; the returned function
// stops it. A wish the engine refuses as malformed (400) is dropped after that answer, so a broken request never
// retries forever.
func (q *ForgetQueue) Start(c *Client) (stop func()) {
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		t := time.NewTicker(forgetRetryEvery)
		defer t.Stop()
		for {
			if q.Pending() > 0 {
				_, _ = q.Flush(ctx, c)
			}
			select {
			case <-ctx.Done():
				return
			case <-t.C:
			}
		}
	}()
	return func() { cancel(); <-done }
}
