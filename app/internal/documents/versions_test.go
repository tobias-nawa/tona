// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

type stubVersionDetector struct {
	resp VersionCheckResponse
	err  error
	hits int
}

func (d *stubVersionDetector) CheckNewVersion(_ context.Context, _ VersionCheckRequest) (VersionCheckResponse, error) {
	d.hits++
	return d.resp, d.err
}

func mustIngestDoc(t *testing.T, st *Store, name string, data []byte, parser Parser) Document {
	t.Helper()
	d, err := st.Ingest(context.Background(), name, data, parser)
	if err != nil {
		t.Fatalf("Ingest(%s): %v", name, err)
	}
	return d
}

func assertVersionBytes(t *testing.T, st *Store, docID string, verNum int, want []byte) {
	t.Helper()
	got, _, err := st.FileVersionBytes(docID, verNum)
	if err != nil || !bytes.Equal(got, want) {
		t.Fatalf("v%d bytes mismatch: err=%v", verNum, err)
	}
}

func TestFileVersionArchiveImmutabilityPermsAndThumbPurge(t *testing.T) {
	st := openPreviewTestStore(t)
	ctx := context.Background()
	tool := &stubPDFTool{pages: 2}
	v1Bytes := []byte("%PDF-1.4\n%version-one-original-bytes\n")
	v2Bytes := []byte("%PDF-1.4\n%version-two-updated-bytes\n")

	d1 := mustIngestDoc(t, st, "contract-policy.pdf", v1Bytes, tool)
	if _, err := st.Preview(ctx, d1.ID, tool); err != nil {
		t.Fatal(err)
	}
	thumbV1, err := st.thumbCachePath(d1.ID, 1, PreviewMaxDim)
	if err != nil {
		t.Fatal(err)
	}
	assertFileMode(t, thumbV1, 0o600)

	d2, err := st.AddFileVersion(ctx, d1.ID, "contract-policy-v2.pdf", v2Bytes, "Signed amendment", tool)
	if err != nil {
		t.Fatal(err)
	}
	if d2.VersionCount != 2 || d2.SHA256 != sha256Hex(v2Bytes) || d2.VersionNote != "Signed amendment" {
		t.Fatalf("unexpected v2 doc: %+v", d2)
	}
	assertNotExists(t, thumbV1)
	assertArchivePermsPreviewAndDelete(t, st, d1.ID, v1Bytes, v2Bytes, tool)
}

func assertArchivePermsPreviewAndDelete(t *testing.T, st *Store, docID string, v1Bytes, v2Bytes []byte, tool *stubPDFTool) {
	t.Helper()
	vers, err := st.ListFileVersions(docID)
	if err != nil || len(vers) != 2 {
		t.Fatalf("ListFileVersions len=%d err=%v", len(vers), err)
	}
	if vers[0].VersionNum != 2 || !vers[0].IsCurrent || vers[1].VersionNum != 1 || vers[1].IsCurrent {
		t.Fatalf("unexpected version ordering: %+v", vers)
	}
	archDir := filepath.Join(st.Root(), ".tona", "versions", docID)
	assertFileMode(t, archDir, 0o700)
	archFull, err := st.safeJoin(vers[1].StoredRelPath)
	if err != nil {
		t.Fatal(err)
	}
	assertFileMode(t, archFull, 0o600)
	assertVersionBytes(t, st, docID, 1, v1Bytes)
	assertVersionBytes(t, st, docID, 2, v2Bytes)

	prevV1, err := st.PreviewFileVersion(context.Background(), docID, 1, 1, 0, tool)
	if err != nil || prevV1.Mime != "image/png" || !bytes.HasPrefix(prevV1.Data, pngHeader) {
		t.Fatalf("historical preview failed: prev=%+v err=%v", prevV1, err)
	}
	if err := st.Delete(docID); err != nil {
		t.Fatal(err)
	}
	assertNotExists(t, archDir)
	var remaining int
	if err := st.db.QueryRow(`SELECT COUNT(*) FROM document_file_versions WHERE document_id = ?`, docID).Scan(&remaining); err != nil || remaining != 0 {
		t.Fatalf("expected 0 remaining version rows after delete, got %d (err=%v)", remaining, err)
	}
}

func TestRestoreAsLatestPreservesAllPriorVersions(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	v1 := []byte("# Helios-9 Manual\nOperating temperature: -5 C to +40 C.\nFilter interval: 400 hours.\n")
	v2 := []byte("# Helios-9 Manual\nOperating temperature: -10 C to +45 C.\nFilter interval: 500 hours.\n")

	doc := mustIngestDoc(t, st, "helios-9-manual.txt", v1, nil)
	if _, err := st.AddFileVersion(ctx, doc.ID, "helios-9-manual.txt", v2, "Rev 2", nil); err != nil {
		t.Fatal(err)
	}
	restored, err := st.RestoreFileVersion(ctx, doc.ID, 1, nil)
	if err != nil {
		t.Fatal(err)
	}
	if restored.VersionCount != 3 || restored.SHA256 != sha256Hex(v1) || restored.VersionNote != "Restored from v1" {
		t.Fatalf("unexpected restored doc: %+v", restored)
	}
	vers, err := st.ListFileVersions(doc.ID)
	if err != nil || len(vers) != 3 {
		t.Fatalf("expected 3 versions preserved, got %d err=%v", len(vers), err)
	}
	assertVersionBytes(t, st, doc.ID, 1, v1)
	assertVersionBytes(t, st, doc.ID, 2, v2)
	assertVersionBytes(t, st, doc.ID, 3, v1)
	if _, err := st.RestoreFileVersion(ctx, doc.ID, 3, nil); err == nil {
		t.Fatal("expected error restoring already-latest version")
	}
}

func TestVersionAutoDetectVsExactDuplicateAndSplitUndo(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	v1 := []byte("# Maintenance Policy Rev 4\nFrom: Nordstrom Industrial\nInspect seals every 90 days and log pressure readings.\n")
	v2 := []byte("# Maintenance Policy Rev 5\nFrom: Nordstrom Industrial\nInspect seals every 60 days and log pressure readings.\n")

	d1 := mustIngestDoc(t, st, "maintenance-policy-rev4.txt", v1, nil)
	dup := mustIngestDoc(t, st, "maintenance-policy-copy.txt", v1, nil)
	if dup.ID == d1.ID || dup.DuplicateOf != d1.ID || dup.DuplicateKind != DuplicateExactHash {
		t.Fatalf("expected exact duplicate, got %+v", dup)
	}
	if err := st.Delete(dup.ID); err != nil {
		t.Fatal(err)
	}

	auto := mustIngestDoc(t, st, "maintenance-policy-rev5.txt", v2, nil)
	if auto.ID != d1.ID || auto.VersionCount != 2 || auto.AutoAttachedVersion != 2 {
		t.Fatalf("expected auto-attach as v2 on %s, got %+v", d1.ID, auto)
	}
	assertVersionBytes(t, st, d1.ID, 1, v1)

	splitRes, err := st.SplitFileVersion(ctx, d1.ID, 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	assertSplitResult(t, st, splitRes, d1.ID, v1, v2)
}

func assertSplitResult(t *testing.T, st *Store, res SplitResult, parentID string, v1, v2 []byte) {
	t.Helper()
	if res.Parent.ID != parentID || res.Parent.VersionCount != 1 || res.Parent.SHA256 != sha256Hex(v1) {
		t.Fatalf("unexpected parent after split: %+v", res.Parent)
	}
	if res.Document.ID == parentID || res.Document.VersionCount != 1 || res.Document.SHA256 != sha256Hex(v2) {
		t.Fatalf("unexpected standalone doc after split: %+v", res.Document)
	}
	if _, _, err := st.FileVersionBytes(parentID, 2); !errors.Is(err, ErrVersionNotFound) {
		t.Fatalf("expected v2 gone from parent after split, err=%v", err)
	}
}

func TestUncertainPossibleVersionAttachKeepSeparateAndLLM(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	orig := []byte("# Helios-9 Compressor Manual\nFrom: Nordstrom Engineering\nOperating and maintenance handbook for the Helios-9 rotary compressor.\n" +
		"Check oil level weekly, clean intake strainer monthly, inspect belt tension quarterly, and log discharge pressure.\n")
	revised := []byte("# Helios-9 Compressor Manual\nFrom: Nordstrom Engineering\nUpdated operating and maintenance handbook for the Helios-9 rotary compressor.\n" +
		"Check oil level weekly, clean intake strainer monthly, replace thermal relief valve annually, and verify electrical grounding.\n")

	d1 := mustIngestDoc(t, st, "helios-handbook.txt", orig, nil)
	cand := mustIngestDoc(t, st, "workshop-compressor-guide.txt", revised, nil)
	if cand.ID == d1.ID || cand.VersionOf != d1.ID || !DocNeedsAttention(cand) || cand.VersionOfNext != 2 {
		t.Fatalf("expected possible new version of %s, got %+v", d1.ID, cand)
	}

	sep, err := st.ResolveVersionCandidate(ctx, cand.ID, VersionResolveKeepSeparate, nil)
	if err != nil || sep.VersionOf != "" || DocNeedsAttention(sep) {
		t.Fatalf("keep_separate failed: %+v err=%v", sep, err)
	}
	if err := st.Delete(sep.ID); err != nil {
		t.Fatal(err)
	}
	assertAttachAndLLMConfirmation(t, st, d1.ID, revised)
}

func assertAttachAndLLMConfirmation(t *testing.T, st *Store, parentID string, revised []byte) {
	t.Helper()
	ctx := context.Background()
	cand2 := mustIngestDoc(t, st, "workshop-compressor-guide.txt", revised, nil)
	attached, err := st.ResolveVersionCandidate(ctx, cand2.ID, VersionResolveAttach, nil)
	if err != nil || attached.ID != parentID || attached.VersionCount != 2 {
		t.Fatalf("attach resolution failed: %+v err=%v", attached, err)
	}
	if _, err := st.Get(cand2.ID); !errors.Is(err, ErrNotFound) {
		t.Fatalf("expected temporary candidate doc deleted after attach, err=%v", err)
	}

	det := &stubVersionDetector{resp: VersionCheckResponse{IsNewVersion: true, Confidence: 0.93, Reason: "LLM confirmed revision"}}
	st.VersionDetector = det
	revised3 := []byte("# Helios-9 Compressor Manual\nFrom: Nordstrom Engineering\nRevised operating and maintenance handbook for the Helios-9 rotary compressor.\n" +
		"Check oil level weekly, clean intake strainer monthly, calibrate pressure sensor biannually, and check coolant flow.\n")
	auto3 := mustIngestDoc(t, st, "compressor-service-notes.txt", revised3, nil)
	if det.hits == 0 || auto3.ID != parentID || auto3.VersionCount != 3 || auto3.AutoAttachedVersion != 3 {
		t.Fatalf("expected LLM-confirmed auto-attach v3, hits=%d doc=%+v", det.hits, auto3)
	}
}

func TestScopeLocalVersionIsolation(t *testing.T) {
	st := mustOpen(t)
	v1 := []byte("# Secret Acquisition Memo\nConfidential terms for Project Orion v1.\n")
	v2 := []byte("# Secret Acquisition Memo\nConfidential terms for Project Orion v2 revised.\n")

	localDoc := mustIngestDoc(t, st, "project-orion-v1.txt", v1, nil)
	if _, err := st.SetScope(localDoc.ID, ScopeLocal, "chatA"); err != nil {
		t.Fatal(err)
	}
	sharedUpload := mustIngestDoc(t, st, "project-orion-v2.txt", v2, nil)
	if sharedUpload.ID == localDoc.ID || sharedUpload.VersionOf != "" || sharedUpload.DuplicateOf != "" {
		t.Fatalf("scope=local document leaked into shared version detection: %+v", sharedUpload)
	}
	refreshedLocal, err := st.Get(localDoc.ID)
	if err != nil || refreshedLocal.VersionCount != 1 {
		t.Fatalf("scope=local document was unexpectedly mutated: %+v err=%v", refreshedLocal, err)
	}
	assertExplicitLocalVersionAndSplit(t, st, localDoc.ID, v2)
}

func assertExplicitLocalVersionAndSplit(t *testing.T, st *Store, localID string, v2 []byte) {
	t.Helper()
	ctx := context.Background()
	v2Local, err := st.AddFileVersion(ctx, localID, "project-orion-v2.txt", v2, "Private update", nil)
	if err != nil || v2Local.VersionCount != 2 || !v2Local.IsLocal() || v2Local.ScopeOwner != "chatA" {
		t.Fatalf("explicit version upload on local doc failed: %+v err=%v", v2Local, err)
	}
	split, err := st.SplitFileVersion(ctx, localID, 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !split.Document.IsLocal() || split.Document.ScopeOwner != "chatA" || !strings.HasPrefix(split.Parent.Scope, ScopeLocal) {
		t.Fatalf("split from local doc leaked scope: doc=%+v parent=%+v", split.Document, split.Parent)
	}
	if entries, err := os.ReadDir(filepath.Join(st.Root(), ".tona", "thumbs")); err == nil && len(entries) > 0 {
		t.Fatalf("local document left %d thumbs on disk", len(entries))
	}
}

func TestConcurrentAddFileVersionPreservesV1OriginalBytes(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	v1 := []byte("ORIGINAL-V1-BYTES-MUST-NEVER-BE-OVERWRITTEN\n")
	doc := mustIngestDoc(t, st, "contract.txt", v1, nil)

	const workers = 6
	var wg sync.WaitGroup
	errs := make(chan error, workers)
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			payload := []byte(fmt.Sprintf("CONCURRENT-UPDATE-%d\n", idx))
			_, err := st.AddFileVersion(ctx, doc.ID, "contract.txt", payload, fmt.Sprintf("upd %d", idx), nil)
			if err != nil {
				errs <- err
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent AddFileVersion failed: %v", err)
	}

	gotV1, _, err := st.FileVersionBytes(doc.ID, 1)
	if err != nil || !bytes.Equal(gotV1, v1) {
		t.Fatalf("v1 original bytes corrupted or missing after concurrent uploads: err=%v got=%q", err, gotV1)
	}
	vers, err := st.ListFileVersions(doc.ID)
	if err != nil || len(vers) != workers+1 {
		t.Fatalf("expected %d versions, got %d err=%v", workers+1, len(vers), err)
	}
}

type recordingSearchIndex struct {
	mu      sync.Mutex
	indexed []string
	removed []string
}

func (r *recordingSearchIndex) IndexDocument(docID, _, _ string, _ []string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.indexed = append(r.indexed, docID)
	return nil
}

func (r *recordingSearchIndex) RemoveDocument(docID string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.removed = append(r.removed, docID)
	return nil
}

type recordingDeadlineSink struct {
	mu     sync.Mutex
	synced []string
}

func (r *recordingDeadlineSink) SyncDocumentDeadline(docID, _, _ string, _ time.Time) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.synced = append(r.synced, docID)
	return nil
}

func TestSplitLocalFileVersionNeverTouchesSharedIndexOrDeadlines(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	v1 := []byte("Private Tax Notice v1\nFrom: Finanzamt\nDate: 2026-04-01\nDue by: 2026-05-01\n")
	v2 := []byte("Private Tax Notice v2\nFrom: Finanzamt\nDate: 2026-04-10\nDue by: 2026-05-15\n")

	doc := mustIngestDoc(t, st, "private-tax-v1.txt", v1, nil)
	if _, err := st.SetScope(doc.ID, ScopeLocal, "chat-secret"); err != nil {
		t.Fatal(err)
	}
	if _, err := st.AddFileVersion(ctx, doc.ID, "private-tax-v2.txt", v2, "v2", nil); err != nil {
		t.Fatal(err)
	}

	idx := &recordingSearchIndex{}
	sink := &recordingDeadlineSink{}
	st.Index = idx
	st.DeadlinesSink = sink

	split, err := st.SplitFileVersion(ctx, doc.ID, 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !split.Document.IsLocal() || split.Document.ScopeOwner != "chat-secret" {
		t.Fatalf("split standalone doc lost local scope: %+v", split.Document)
	}
	if len(idx.indexed) != 0 || len(idx.removed) != 0 {
		t.Fatalf("local split touched shared SearchIndex: indexed=%v removed=%v", idx.indexed, idx.removed)
	}
	if len(sink.synced) != 0 {
		t.Fatalf("local split touched shared DeadlineSink: synced=%v", sink.synced)
	}
}
