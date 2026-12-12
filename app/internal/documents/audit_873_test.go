// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package documents

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

type blockingParser struct {
	entered chan struct{}
	release chan struct{}
	once    sync.Once
}

func (p *blockingParser) Parse(_ context.Context, _ parseclient.Kind, _ []byte) (*parseclient.Result, error) {
	p.once.Do(func() { close(p.entered) })
	<-p.release
	return &parseclient.Result{
		Kind:      "pdf",
		PageCount: 1,
		Pages:     []parseclient.Page{{N: 1, Text: "Invoice\nFrom: ACME Corp\nDate: 2026-04-01\nAmount: 42.00 EUR\n"}},
	}, nil
}

type trackingSearchIndex struct {
	mu      sync.Mutex
	present map[string]bool
}

func newTrackingSearchIndex() *trackingSearchIndex {
	return &trackingSearchIndex{present: map[string]bool{}}
}

func (i *trackingSearchIndex) IndexDocument(docID, _, _ string, _ []string) error {
	i.mu.Lock()
	defer i.mu.Unlock()
	i.present[docID] = true
	return nil
}

func (i *trackingSearchIndex) RemoveDocument(docID string) error {
	i.mu.Lock()
	defer i.mu.Unlock()
	delete(i.present, docID)
	return nil
}

func (i *trackingSearchIndex) Has(docID string) bool {
	i.mu.Lock()
	defer i.mu.Unlock()
	return i.present[docID]
}

func TestSetScopeSerializedWithRetryNeverRevertsLocalOrReindexes(t *testing.T) {
	st := mustOpen(t)
	idx := newTrackingSearchIndex()
	st.Index = idx
	ctx := context.Background()

	pdfData := []byte("%PDF-1.4\n%retry-race-test\n")
	d := mustIngestDoc(t, st, "invoice.pdf", pdfData, &stubPDFTool{pages: 1})
	if !idx.Has(d.ID) {
		t.Fatalf("expected shared doc %s to be indexed initially", d.ID)
	}

	bp := &blockingParser{entered: make(chan struct{}), release: make(chan struct{})}
	retryDone := make(chan error, 1)
	go func() {
		_, err := st.Retry(ctx, d.ID, bp)
		retryDone <- err
	}()

	<-bp.entered
	scopeDone := make(chan error, 1)
	go func() {
		_, err := st.SetScope(d.ID, ScopeLocal, "chat-private")
		scopeDone <- err
	}()

	// Give SetScope time to contend on s.mu; with proper locking it must wait until Retry finishes.
	time.Sleep(40 * time.Millisecond)
	close(bp.release)

	if err := <-retryDone; err != nil {
		t.Fatalf("Retry: %v", err)
	}
	if err := <-scopeDone; err != nil {
		t.Fatalf("SetScope: %v", err)
	}

	got, err := st.Get(d.ID)
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if !got.IsLocal() || got.ScopeOwner != "chat-private" {
		t.Fatalf("expected local scope after concurrent Retry+SetScope, got scope=%q owner=%q", got.Scope, got.ScopeOwner)
	}
	if idx.Has(d.ID) {
		t.Fatalf("local document %s remained indexed in SearchIndex after SetScope", d.ID)
	}
}

func TestSetScopeRaceWithMutatorsPreservesLocalScope(t *testing.T) {
	st := mustOpen(t)
	idx := newTrackingSearchIndex()
	st.Index = idx
	ctx := context.Background()

	body := []byte("Invoice\nFrom: Nordstrom Supplies\nDate: 2026-04-10\nAmount: 100.00 EUR\n")
	d1 := mustIngestDoc(t, st, "nordstrom.txt", body, nil)
	d2 := mustIngestDoc(t, st, "nordstrom-copy.txt", body, nil)
	if d2.DuplicateOf != d1.ID {
		t.Fatalf("expected d2 duplicate of %s, got %q", d1.ID, d2.DuplicateOf)
	}

	var wg sync.WaitGroup
	wg.Add(5)
	go func() {
		defer wg.Done()
		for i := 0; i < 8; i++ {
			title := fmt.Sprintf("Edited %d", i)
			_, _ = st.UpdateFields(d1.ID, FieldPatch{Title: &title}, "user")
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 4; i++ {
			_, _ = st.File(d1.ID, "user")
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 4; i++ {
			_, _ = st.Retry(ctx, d1.ID, nil)
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 6; i++ {
			_, _, _ = st.UpdateLineItems(d1.ID, []LineItem{{LineNo: 1, Service: "Cloud", Amount: 100, Currency: "EUR", Page: 1}})
		}
	}()
	go func() {
		defer wg.Done()
		_, _ = st.ResolveDuplicate(d2.ID, ResolveKeepBoth)
	}()

	if _, err := st.SetScope(d1.ID, ScopeLocal, "chat-secret"); err != nil {
		t.Fatalf("SetScope(local): %v", err)
	}
	wg.Wait()

	got, err := st.Get(d1.ID)
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if !got.IsLocal() || got.ScopeOwner != "chat-secret" {
		t.Fatalf("scope reverted under concurrent mutators: scope=%q owner=%q", got.Scope, got.ScopeOwner)
	}
	if idx.Has(d1.ID) {
		t.Fatalf("local document %s was re-indexed by a concurrent mutator", d1.ID)
	}
}

func assertVersionRollbackClean(t *testing.T, st *Store, docID, origRel string, wantV1 []byte) {
	t.Helper()
	var archivedCount int
	if err := st.db.QueryRow(`SELECT COUNT(*) FROM document_file_versions WHERE document_id = ?`, docID).Scan(&archivedCount); err != nil {
		t.Fatalf("count document_file_versions: %v", err)
	}
	if archivedCount != 0 {
		t.Fatalf("expected 0 archived version rows after failed AddFileVersion, got %d", archivedCount)
	}
	archDir := filepath.Join(st.Root(), ".tona", "versions", docID)
	if entries, err := os.ReadDir(archDir); err == nil && len(entries) != 0 {
		t.Fatalf("expected 0 orphan archive files, got %d", len(entries))
	}
	activeDir := filepath.Join(st.Root(), filepath.Dir(filepath.FromSlash(origRel)))
	if dirEntries, err := os.ReadDir(activeDir); err != nil || len(dirEntries) != 1 {
		t.Fatalf("expected only original active file in %s after rollback, got %d (err=%v)", activeDir, len(dirEntries), err)
	}
	raw, got, err := st.FileBytes(docID)
	if err != nil || got.RelPath != origRel || got.VersionCount != 1 || !bytes.Equal(raw, wantV1) {
		t.Fatalf("original v1 damaged after rollback: rel=%q vc=%d err=%v", got.RelPath, got.VersionCount, err)
	}
}

func TestAddFileVersionFailedReplaceActiveFileLeavesNoStaleVersionRow(t *testing.T) {
	if runtime.GOOS == "windows" || os.Geteuid() == 0 {
		t.Skip("chmod read-only directory test requires non-root Unix")
	}
	st := mustOpen(t)
	ctx := context.Background()

	v1 := []byte("Version 1 bytes for Gamma Corp\n")
	v2 := []byte("Version 2 bytes for Gamma Corp\n")
	d := mustIngestDoc(t, st, "gamma.txt", v1, nil)
	folder := "Contracts"
	d, err := st.UpdateFields(d.ID, FieldPatch{Folder: &folder}, "user")
	if err != nil {
		t.Fatalf("UpdateFields: %v", err)
	}
	origRel := d.RelPath

	contractsDir := filepath.Join(st.Root(), filepath.Dir(filepath.FromSlash(origRel)))
	if err := os.Chmod(contractsDir, 0o500); err != nil {
		t.Fatalf("chmod read-only: %v", err)
	}
	t.Cleanup(func() { _ = os.Chmod(contractsDir, 0o700) })

	if _, err := st.AddFileVersion(ctx, d.ID, "gamma-v2.txt", v2, "v2", nil); err == nil {
		t.Fatal("expected AddFileVersion to fail when target directory is read-only")
	}
	assertVersionRollbackClean(t, st, d.ID, origRel, v1)

	if err := os.Chmod(contractsDir, 0o700); err != nil {
		t.Fatalf("restore dir mode: %v", err)
	}
	d2, err := st.AddFileVersion(ctx, d.ID, "gamma-v2.txt", v2, "v2", nil)
	if err != nil {
		t.Fatalf("subsequent AddFileVersion blocked after prior failure: %v", err)
	}
	if d2.VersionCount != 2 || d2.SHA256 != sha256Hex(v2) {
		t.Fatalf("unexpected v2 after recovery: %+v", d2)
	}
	assertVersionBytes(t, st, d.ID, 1, v1)
	assertVersionBytes(t, st, d.ID, 2, v2)
}

func TestRevertToPreviousVersionFailedSaveProcessedTxPreservesParent(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()

	v1 := []byte("Version 1 original text for Delta Corp\n")
	v2 := []byte("Version 2 amended text for Delta Corp\n")
	d := mustIngestDoc(t, st, "delta.txt", v1, nil)
	d, err := st.AddFileVersion(ctx, d.ID, "delta-v2.txt", v2, "v2", nil)
	if err != nil {
		t.Fatalf("AddFileVersion: %v", err)
	}
	origRel := d.RelPath
	fv1Before, err := st.loadArchivedVersion(d.ID, 1)
	if err != nil {
		t.Fatalf("loadArchivedVersion: %v", err)
	}

	triggerSQL := fmt.Sprintf(
		`CREATE TRIGGER fail_parent_revert BEFORE UPDATE ON documents
		 WHEN OLD.id = '%s'
		 BEGIN SELECT RAISE(ABORT, 'injected saveProcessedTx failure'); END`,
		d.ID,
	)
	if _, err := st.db.Exec(triggerSQL); err != nil {
		t.Fatalf("create trigger: %v", err)
	}

	if _, err := st.SplitFileVersion(ctx, d.ID, 2, nil); err == nil {
		t.Fatal("expected SplitFileVersion to fail on injected saveProcessedTx error")
	}
	if _, err := st.db.Exec(`DROP TRIGGER fail_parent_revert`); err != nil {
		t.Fatalf("drop trigger: %v", err)
	}

	assertParentVersionsIntact(t, st, d.ID, v1, v2)
	got, err := st.Get(d.ID)
	if err != nil || got.RelPath != origRel {
		t.Fatalf("parent rel_path changed after failed revert: got=%q want=%q err=%v", got.RelPath, origRel, err)
	}
	fv1After, err := st.loadArchivedVersion(d.ID, 1)
	if err != nil || fv1After.StoredRelPath != fv1Before.StoredRelPath {
		t.Fatalf("archived v1 row lost or altered: after=%+v before=%+v err=%v", fv1After, fv1Before, err)
	}
	activeDir := filepath.Join(st.Root(), filepath.Dir(filepath.FromSlash(origRel)))
	dirEntries, err := os.ReadDir(activeDir)
	if err != nil || len(dirEntries) != 1 {
		t.Fatalf("expected only original active file in %s after rollback, got %d entries (err=%v)", activeDir, len(dirEntries), err)
	}

	// Splitting succeeds cleanly once the DB error is cleared.
	res, err := st.SplitFileVersion(ctx, d.ID, 2, nil)
	if err != nil {
		t.Fatalf("SplitFileVersion after recovery: %v", err)
	}
	if res.Parent.VersionCount != 1 || res.Parent.SHA256 != sha256Hex(v1) {
		t.Fatalf("unexpected parent after recovery split: %+v", res.Parent)
	}
}

func TestAddFileVersionFailedSaveProcessedTxRollsBackFilesAndRow(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()

	v1 := []byte("Version 1 original text for Epsilon Corp\n")
	v2 := []byte("Version 2 amended text for Epsilon Corp\n")
	d := mustIngestDoc(t, st, "epsilon.txt", v1, nil)
	origRel := d.RelPath

	triggerSQL := fmt.Sprintf(
		`CREATE TRIGGER fail_add_ver BEFORE UPDATE ON documents
		 WHEN OLD.id = '%s'
		 BEGIN SELECT RAISE(ABORT, 'injected add version tx failure'); END`,
		d.ID,
	)
	if _, err := st.db.Exec(triggerSQL); err != nil {
		t.Fatalf("create trigger: %v", err)
	}

	if _, err := st.AddFileVersion(ctx, d.ID, "epsilon-v2.txt", v2, "v2", nil); err == nil {
		t.Fatal("expected AddFileVersion to fail on injected saveProcessedTx error")
	}
	if _, err := st.db.Exec(`DROP TRIGGER fail_add_ver`); err != nil {
		t.Fatalf("drop trigger: %v", err)
	}
	assertVersionRollbackClean(t, st, d.ID, origRel, v1)

	d2, err := st.AddFileVersion(ctx, d.ID, "epsilon-v2.txt", v2, "v2", nil)
	if err != nil {
		t.Fatalf("AddFileVersion after recovery failed: %v", err)
	}
	if d2.VersionCount != 2 || d2.SHA256 != sha256Hex(v2) {
		t.Fatalf("unexpected v2 after recovery: %+v", d2)
	}
}
