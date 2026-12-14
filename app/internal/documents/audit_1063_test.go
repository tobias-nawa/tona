// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

func seedVersionCandidatePair(t *testing.T, st *Store) (Document, Document) {
	t.Helper()
	a := mustIngestDoc(t, st, "secret-contract-v1.txt", []byte("Confidential Master Agreement v1 with Acme Corp."), nil)
	b := mustIngestDoc(t, st, "secret-contract-v2.txt", []byte("Confidential Master Agreement v2 with Acme Corp."), nil)
	if _, err := st.db.Exec(
		`UPDATE documents SET version_of=?, version_score=0.91, version_reason='updated draft', uncertain_json='["possible_version"]' WHERE id=?`,
		a.ID, b.ID,
	); err != nil {
		t.Fatalf("seed version link: %v", err)
	}
	return a, b
}

func TestSetScopeLocalClearsOutgoingVersionLinkAndRejectsAttach(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	docA, docB := seedVersionCandidatePair(t, st)

	// Trigger Path A: marking B local clears its version link and uncertain flag.
	updatedB, err := st.SetScope(docB.ID, ScopeLocal, "chat-b")
	if err != nil {
		t.Fatal(err)
	}
	if updatedB.VersionOf != "" || updatedB.VersionScore != 0 || updatedB.VersionReason != "" || slices.Contains(updatedB.Uncertain, "possible_version") {
		t.Fatalf("SetScope(local) left version link on B: %+v", updatedB)
	}
	if _, err := st.ResolveVersionCandidate(ctx, docB.ID, VersionResolveAttach, nil); err == nil {
		t.Fatal("ResolveVersionCandidate(attach) unexpectedly succeeded on local doc B")
	}

	// Defense-in-depth: even with a stale version_of row in an older DB, attach must fail.
	if _, err := st.db.Exec(`UPDATE documents SET version_of=?, uncertain_json='["possible_version"]' WHERE id=?`, docA.ID, docB.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := st.ResolveVersionCandidate(ctx, docB.ID, VersionResolveAttach, nil); err == nil {
		t.Fatal("ResolveVersionCandidate(attach) unexpectedly accepted stale local-doc version link")
	}
}

func TestSetScopeLocalClearsIncomingVersionLinkAndHidesLocalTargetMeta(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	docA, docB := seedVersionCandidatePair(t, st)

	// Trigger Path B: marking target A local clears incoming version link on shared doc B.
	if _, err := st.SetScope(docA.ID, ScopeLocal, "chat-a"); err != nil {
		t.Fatal(err)
	}
	gotB, err := st.Get(docB.ID)
	if err != nil {
		t.Fatal(err)
	}
	if gotB.VersionOf != "" || gotB.VersionOfTitle != "" || gotB.VersionOfNext != 0 || slices.Contains(gotB.Uncertain, "possible_version") {
		t.Fatalf("incoming version link on B not cleared when A became local: %+v", gotB)
	}

	// Defense-in-depth: even if a stale version_of link points to local A, Get(B) hides A's metadata and attach fails.
	if _, err := st.db.Exec(`UPDATE documents SET version_of=?, uncertain_json='["possible_version"]' WHERE id=?`, docA.ID, docB.ID); err != nil {
		t.Fatal(err)
	}
	staleB, err := st.Get(docB.ID)
	if err != nil {
		t.Fatal(err)
	}
	if staleB.VersionOfTitle != "" || staleB.VersionOfNext != 0 {
		t.Fatalf("populateVersionOfMeta leaked local target metadata: title=%q next=%d", staleB.VersionOfTitle, staleB.VersionOfNext)
	}
	if _, err := st.ResolveVersionCandidate(ctx, docB.ID, VersionResolveAttach, nil); err == nil {
		t.Fatal("ResolveVersionCandidate(attach) unexpectedly attached to local target A")
	}
}

func TestSetScopeLocalClearsDuplicateLinksAndRejectsCrossScopeResolve(t *testing.T) {
	st := mustOpen(t)
	body := []byte("Duplicate invoice body for Northwind Supplies total 520.00 EUR reference INV-1063.")
	docA := mustIngestDoc(t, st, "invoice-a.txt", body, nil)
	docB := mustIngestDoc(t, st, "invoice-b.txt", body, nil)
	if docB.DuplicateOf != docA.ID {
		t.Fatalf("expected docB.DuplicateOf=%q, got %q", docA.ID, docB.DuplicateOf)
	}

	// Trigger Path C: marking A local clears incoming duplicate link on B.
	if _, err := st.SetScope(docA.ID, ScopeLocal, "chat-a"); err != nil {
		t.Fatal(err)
	}
	gotB, err := st.Get(docB.ID)
	if err != nil {
		t.Fatal(err)
	}
	if gotB.DuplicateOf != "" || gotB.DuplicateKind != "" || gotB.DuplicateScore != 0 || slices.Contains(gotB.Uncertain, "duplicate") {
		t.Fatalf("incoming duplicate link on B not cleared when A became local: %+v", gotB)
	}

	// Defense-in-depth: with a stale duplicate_of pointing to local A, both keep_existing and keep_new fail without deleting A.
	assertStaleDuplicateResolveRejected(t, st, docB.ID, docA.ID)

	// Also verify a local doc B with a stale duplicate_of pointing to shared doc C rejects keep_existing and keep_new.
	docC := mustIngestDoc(t, st, "other-shared.txt", []byte("Completely unrelated shared contract text."), nil)
	if _, err := st.SetScope(docB.ID, ScopeLocal, "chat-b"); err != nil {
		t.Fatal(err)
	}
	assertStaleDuplicateResolveRejected(t, st, docB.ID, docC.ID)
}

func assertStaleDuplicateResolveRejected(t *testing.T, st *Store, dupID, targetID string) {
	t.Helper()
	if _, err := st.db.Exec(
		`UPDATE documents SET duplicate_of=?, duplicate_kind='exact_hash', duplicate_score=1.0, uncertain_json='["duplicate"]' WHERE id=?`,
		targetID, dupID,
	); err != nil {
		t.Fatal(err)
	}
	for _, action := range []string{ResolveKeepExisting, ResolveKeepNew} {
		if _, err := st.ResolveDuplicate(dupID, action); err == nil {
			t.Fatalf("ResolveDuplicate(%q) unexpectedly succeeded across local scope (dup=%s target=%s)", action, dupID, targetID)
		}
	}
	if _, err := st.Get(targetID); err != nil {
		t.Fatalf("target doc %s was deleted by rejected ResolveDuplicate: %v", targetID, err)
	}
}

type blockingPDFTool struct {
	stubPDFTool
	started chan struct{}
	release chan struct{}
	once    sync.Once
}

func (b *blockingPDFTool) RenderPDFPage(ctx context.Context, data []byte, page int, maxDim int) (*parseclient.RenderedPage, error) {
	b.renders.Add(1)
	b.once.Do(func() { close(b.started) })
	select {
	case <-b.release:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	raw := mustTestPNG(48, 64, uint8(page*40))
	return &parseclient.RenderedPage{
		Kind:        string(parseclient.PDFRender),
		Page:        page,
		PageCount:   b.pages,
		Width:       48,
		Height:      64,
		ImageMime:   "image/png",
		ImageBase64: base64.StdEncoding.EncodeToString(raw),
		ImageData:   raw,
	}, nil
}

func TestHistoricalPDFPreviewCacheBeforeDiskReadSingleflightAndLocalScope(t *testing.T) {
	st := openPreviewTestStore(t)
	ctx := context.Background()
	tool := &blockingPDFTool{
		stubPDFTool: stubPDFTool{pages: 2},
		started:     make(chan struct{}),
		release:     make(chan struct{}),
	}
	v1 := []byte("%PDF-1.4\n%hist-v1\n")
	v2 := []byte("%PDF-1.4\n%hist-v2\n")

	doc := mustIngestDoc(t, st, "report.pdf", v1, tool)
	if _, err := st.AddFileVersion(ctx, doc.ID, "report-v2.pdf", v2, "v2", tool); err != nil {
		t.Fatal(err)
	}

	// (b) Concurrent requests for historical v1 page 1 deduplicate through s.renders (singleflight).
	const workers = 6
	var wg sync.WaitGroup
	errs := make(chan error, workers)
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			prev, err := st.PreviewFileVersion(ctx, doc.ID, 1, 1, 0, tool)
			if err != nil {
				errs <- err
				return
			}
			if prev.Mime != "image/png" || !bytes.HasPrefix(prev.Data, pngHeader) {
				errs <- fmt.Errorf("unexpected preview: %+v", prev)
			}
		}()
	}
	<-tool.started
	close(tool.release)
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent historical preview failed: %v", err)
	}
	if got := tool.renders.Load(); got != 1 {
		t.Fatalf("concurrent renders = %d, want 1 (singleflight deduplication)", got)
	}

	// (a) Cached historical PDF preview does NOT re-render or even read the archived PDF bytes from disk.
	fv, err := st.loadArchivedVersion(doc.ID, 1)
	if err != nil {
		t.Fatal(err)
	}
	archFull, err := st.safeJoin(fv.StoredRelPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(archFull); err != nil {
		t.Fatalf("remove archived PDF to verify cache-first read: %v", err)
	}
	cachedPrev, err := st.PreviewFileVersion(ctx, doc.ID, 1, 1, 0, tool)
	if err != nil || !bytes.HasPrefix(cachedPrev.Data, pngHeader) {
		t.Fatalf("cached historical preview failed after archive removal: prev=%+v err=%v", cachedPrev, err)
	}
	if got := tool.renders.Load(); got != 1 {
		t.Fatalf("cached historical preview invoked renderer: renders=%d, want 1", got)
	}

	// (c) Local-scope historical PDF previews never write to .tona/thumbs/.
	assertLocalHistoricalPDFSkipsThumbCache(t, st)
}

func assertLocalHistoricalPDFSkipsThumbCache(t *testing.T, st *Store) {
	t.Helper()
	ctx := context.Background()
	tool := &stubPDFTool{pages: 2}
	doc := mustIngestDoc(t, st, "private-report.pdf", []byte("%PDF-1.4\n%loc-v1\n"), tool)
	if _, err := st.AddFileVersion(ctx, doc.ID, "private-report-v2.pdf", []byte("%PDF-1.4\n%loc-v2\n"), "v2", tool); err != nil {
		t.Fatal(err)
	}
	if _, err := st.SetScope(doc.ID, ScopeLocal, "chat-private"); err != nil {
		t.Fatal(err)
	}
	prev, err := st.PreviewFileVersion(ctx, doc.ID, 1, 1, 0, tool)
	if err != nil || !bytes.HasPrefix(prev.Data, pngHeader) {
		t.Fatalf("local historical preview failed: prev=%+v err=%v", prev, err)
	}
	cachePath := filepath.Join(st.Root(), ".tona", "thumbs", fmt.Sprintf("%s_v1_p1_%d.png", doc.ID, PreviewMaxDim))
	assertNotExists(t, cachePath)
	if tool.renders.Load() != 1 {
		t.Fatalf("expected 1 render for local historical preview, got %d", tool.renders.Load())
	}
	// Second call must render again because local docs are never cached on disk.
	if _, err := st.PreviewFileVersion(ctx, doc.ID, 1, 1, 0, tool); err != nil {
		t.Fatal(err)
	}
	if tool.renders.Load() != 2 {
		t.Fatalf("expected 2 renders for uncached local historical preview, got %d", tool.renders.Load())
	}
	assertNotExists(t, cachePath)
}
