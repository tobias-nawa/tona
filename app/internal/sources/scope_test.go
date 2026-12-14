// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sources

import (
	"bytes"
	"errors"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

func assertLocalSourceIsolated(t *testing.T, s *Store, dir, id, owner string) {
	t.Helper()
	if shared, err := s.List(Filter{SharedOnly: true}); err != nil || len(shared) != 0 {
		t.Fatalf("local source leaked into SharedOnly list: %+v err=%v", shared, err)
	}
	if other, err := s.List(Filter{VisibleTo: "chat-b"}); err != nil || len(other) != 0 {
		t.Fatalf("local source visible to chat-b: %+v err=%v", other, err)
	}
	if own, err := s.List(Filter{VisibleTo: owner}); err != nil || len(own) != 1 {
		t.Fatalf("local source missing for owner %s: %+v err=%v", owner, own, err)
	}
	reopened, err := Open(dir)
	if err != nil {
		t.Fatalf("reopen store: %v", err)
	}
	got, err := reopened.Get(id)
	if err != nil || !got.IsLocal() || got.ScopeOwner != owner {
		t.Fatalf("reopened source lost local scope: %+v err=%v", got, err)
	}
}

func TestAddScopedLocalAtomicAndSkipsSearchIndex(t *testing.T) {
	s, dir := open(t)
	idx := &fakeIndex{}
	s.Index = idx

	src, err := s.AddScoped("secret-memo.txt", Uploaded, "Attached in chat",
		strings.NewReader("CANARY_ATOMIC_LOCAL_SOURCE_1043"), ScopeLocal, "chat-a")
	if err != nil {
		t.Fatalf("AddScoped local: %v", err)
	}
	if !src.IsLocal() || src.ScopeOwner != "chat-a" {
		t.Fatalf("expected local source owned by chat-a, got %+v", src)
	}
	if len(idx.put) != 0 {
		t.Fatalf("local source must not be indexed in shared search, got puts=%v", idx.put)
	}
	assertLocalSourceIsolated(t, s, dir, src.ID, "chat-a")

	if _, err := s.AddScoped("bad.txt", Uploaded, "test", strings.NewReader("x"), "private", "chat-a"); !errors.Is(err, ErrInvalid) {
		t.Fatalf("invalid scope err = %v, want ErrInvalid", err)
	}
}

func TestAddScopedLocalNoSharedRaceWindow(t *testing.T) {
	s, _ := open(t)
	var stop atomic.Bool
	var leakCount atomic.Int64
	var wg sync.WaitGroup

	// Concurrent readers continuously poll SharedOnly and cross-chat visibility while local sources are created.
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for !stop.Load() {
				shared, err := s.List(Filter{SharedOnly: true})
				if err == nil && len(shared) > 0 {
					leakCount.Add(int64(len(shared)))
				}
				other, err := s.List(Filter{VisibleTo: "chat-other"})
				if err == nil && len(other) > 0 {
					leakCount.Add(int64(len(other)))
				}
			}
		}()
	}

	payload := bytes.Repeat([]byte("private-image-bytes"), 32)
	for i := 0; i < 20; i++ {
		src, err := s.AddScoped("shot.png", Uploaded, "Attached in chat", bytes.NewReader(payload), ScopeLocal, "chat-owner")
		if err != nil {
			stop.Store(true)
			wg.Wait()
			t.Fatalf("AddScoped iter %d: %v", i, err)
		}
		if !src.IsLocal() || src.ScopeOwner != "chat-owner" {
			stop.Store(true)
			wg.Wait()
			t.Fatalf("iter %d unexpected scope: %+v", i, src)
		}
	}
	stop.Store(true)
	wg.Wait()

	if leaks := leakCount.Load(); leaks != 0 {
		t.Fatalf("observed %d transient shared/cross-chat visibility leaks during concurrent AddScoped", leaks)
	}
}
