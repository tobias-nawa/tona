// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package websearch

import (
	"context"
	"sync"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/sources"
)

type recordingSourceIndex struct {
	mu  sync.Mutex
	put []string
}

func (r *recordingSourceIndex) Put(id, _, _ string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.put = append(r.put, id)
	return nil
}

func (r *recordingSourceIndex) Purge(string) error { return nil }

func (r *recordingSourceIndex) puts() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]string(nil), r.put...)
}

func TestWithLocalScopeMonotonic(t *testing.T) {
	base := context.Background()
	if LocalScopeFromContext(base) {
		t.Fatal("default context should not be local")
	}
	if LocalScopeFromContext(WithLocalScope(base, false)) {
		t.Fatal("WithLocalScope(false) should keep context shared")
	}
	localCtx := WithLocalScope(base, true)
	if !LocalScopeFromContext(localCtx) {
		t.Fatal("WithLocalScope(true) should mark context local")
	}
	if !LocalScopeFromContext(WithLocalScope(localCtx, false)) {
		t.Fatal("WithLocalScope(false) must not downgrade an already-local context")
	}
}

func mustFetchSourceID(t *testing.T, svc *Service, ctx context.Context, chatID, rawURL string, onApprove func(ApprovalRequest)) string {
	t.Helper()
	out, err := svc.Fetch(ctx, chatID, rawURL, onApprove)
	if err != nil || out.Denied || out.Source == nil || out.Source.ID == "" {
		t.Fatalf("fetch %s failed: out=%+v err=%v", rawURL, out, err)
	}
	return out.Source.ID
}

func TestFetchLocalScopeSavesLocalSourceAndSkipsSharedIndex(t *testing.T) {
	svc, srcStore, _, approvals := newFetchTestService(t)
	idx := &recordingSourceIndex{}
	srcStore.Index = idx

	const chatA = "chat-local-owner"
	const chatB = "chat-other"
	localCtx := WithLocalScope(context.Background(), true)

	_, err := svc.Search(localCtx, chatA, []string{"quokka habitat"}, func(req ApprovalRequest) {
		go approvals.Resolve(req.ID, ApprovalResponse{Allow: true, Queries: req.Queries})
	})
	if err != nil {
		t.Fatal(err)
	}

	// HTML page and binary PDF fetched in a local context are saved as ScopeLocal owned by chatA.
	htmlID := mustFetchSourceID(t, svc, localCtx, chatA, "https://wildlife.example.org/quokka", func(_ ApprovalRequest) {})
	assertLocalFetchedSource(t, srcStore, idx, htmlID, chatA, chatB)

	pdfID := mustFetchSourceID(t, svc, localCtx, chatA, "https://papers.example.org/report.pdf", func(req ApprovalRequest) {
		go approvals.Resolve(req.ID, ApprovalResponse{Allow: true})
	})
	assertLocalFetchedSource(t, srcStore, idx, pdfID, chatA, chatB)

	// Non-regression: shared context still saves fetched page as shared and indexes it.
	sharedID := mustFetchSourceID(t, svc, context.Background(), chatA, "https://wildlife.example.org/quokka", func(_ ApprovalRequest) {})
	sharedSrc, err := srcStore.Get(sharedID)
	if err != nil || sharedSrc.IsLocal() || sharedSrc.ScopeOwner != "" {
		t.Fatalf("shared fetch should persist as shared source: src=%+v err=%v", sharedSrc, err)
	}
	if puts := idx.puts(); len(puts) != 1 || puts[0] != sharedSrc.ID {
		t.Fatalf("indexed source ids = %v, want only shared source [%s]", puts, sharedSrc.ID)
	}
}

func assertLocalFetchedSource(t *testing.T, store *sources.Store, idx *recordingSourceIndex, id, owner, other string) {
	t.Helper()
	got, err := store.Get(id)
	if err != nil {
		t.Fatalf("get fetched source %s: %v", id, err)
	}
	if !got.IsLocal() || got.ScopeOwner != owner {
		t.Fatalf("fetched source %s scope=%q owner=%q, want local / %q", id, got.Scope, got.ScopeOwner, owner)
	}
	sharedList, err := store.List(sources.Filter{SharedOnly: true})
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range sharedList {
		if s.ID == id {
			t.Fatalf("local fetched source %s leaked into SharedOnly list", id)
		}
	}
	otherList, err := store.List(sources.Filter{VisibleTo: other})
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range otherList {
		if s.ID == id {
			t.Fatalf("local fetched source %s visible to other chat %s", id, other)
		}
	}
	for _, indexedID := range idx.puts() {
		if indexedID == id {
			t.Fatalf("local fetched source %s was indexed in shared search", id)
		}
	}
}
