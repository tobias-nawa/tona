// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

type fakeParser struct {
	res *parseclient.Result
	err error
}

func (f *fakeParser) Parse(_ context.Context, _ parseclient.Kind, _ []byte) (*parseclient.Result, error) {
	return f.res, f.err
}

func mustOpen(t *testing.T) *Store {
	t.Helper()
	st, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	return st
}

func TestIngestProposesFieldsAndPages(t *testing.T) {
	st := mustOpen(t)
	orig := []byte("Electric Bill March 2025\nFrom: Stadtwerke\nDate: 2025-03-14\nTotal: 148.50 EUR\nDue by: 2025-03-31\n")
	doc, err := st.Ingest(context.Background(), "invoice-march.txt", orig, nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc.State != StateFiled || doc.DocType != "Invoice" || doc.Sender != "Stadtwerke" || doc.Folder != "Invoices/Stadtwerke" {
		t.Fatalf("unexpected doc: %+v", doc)
	}
	if doc.Amount != "148.50" || doc.Deadline != "2025-03-31" {
		t.Fatalf("unexpected amounts/deadline: %+v", doc)
	}
	if len(doc.Pages) != 1 || len(doc.Pages[0].Words) == 0 {
		t.Fatalf("expected page with word positions: %+v", doc.Pages)
	}
}

func TestFileAndUndoKeepOriginalBytesUntouched(t *testing.T) {
	st := mustOpen(t)
	if _, err := st.UpdateSettings(Settings{AutoFileWhenSure: false}); err != nil {
		t.Fatal(err)
	}
	orig := []byte("Electric Bill March 2025\nFrom: Stadtwerke\nDate: 2025-03-14\nTotal: 148.50 EUR\n")
	doc, err := st.Ingest(context.Background(), "invoice-march.txt", orig, nil)
	if err != nil {
		t.Fatal(err)
	}
	filed, err := st.File(doc.ID, "user")
	if err != nil {
		t.Fatal(err)
	}
	if filed.State != StateFiled || !strings.HasPrefix(filed.RelPath, "Invoices/Stadtwerke/") {
		t.Fatalf("unexpected filed doc: %+v", filed)
	}
	gotBytes, _, err := st.FileBytes(doc.ID)
	if err != nil || !bytes.Equal(gotBytes, orig) {
		t.Fatalf("original file bytes changed or unreadable: err=%v", err)
	}
	undone, err := st.Undo(doc.ID)
	if err != nil {
		t.Fatal(err)
	}
	if undone.State != StateNeedsYou || !strings.HasPrefix(undone.RelPath, "Inbox/") {
		t.Fatalf("undo did not restore state/path: %+v", undone)
	}
	vers, err := st.Versions(doc.ID)
	if err != nil || len(vers) < 3 {
		t.Fatalf("expected >= 3 versions, got %d (%v)", len(vers), err)
	}
}

func TestFailedDocumentAndRetry(t *testing.T) {
	st := mustOpen(t)
	pdfBytes := []byte("%PDF-1.4\n%fake\n")
	doc, err := st.Ingest(context.Background(), "tax-2025.pdf", pdfBytes, &fakeParser{err: errors.New("corrupt xref")})
	if err != nil {
		t.Fatal(err)
	}
	if doc.State != StateFailed || !strings.Contains(doc.ErrorReason, "corrupt xref") {
		t.Fatalf("expected failed state with reason, got %+v", doc)
	}
	good := &fakeParser{res: &parseclient.Result{
		Kind: "pdf",
		Pages: []parseclient.Page{{
			N: 1, Width: 595, Height: 842,
			Text: "Finanzamt Bescheid 2025\nFrom: Finanzamt\nDate: 2025-04-02\n",
			Words: []parseclient.Word{
				{Text: "Finanzamt", X: 72, Y: 72, W: 64, H: 12},
				{Text: "2025-04-02", X: 72, Y: 90, W: 70, H: 12},
			},
		}},
	}}
	retried, err := st.Retry(context.Background(), doc.ID, good)
	if err != nil {
		t.Fatal(err)
	}
	if retried.State != StateFiled || retried.DocType != "Tax" || retried.Folder != "Finance/Tax" || len(retried.Pages[0].Words) != 2 {
		t.Fatalf("unexpected retried doc: %+v", retried)
	}
}

func TestAutoFileWhenSureOnByDefaultAndToggleOff(t *testing.T) {
	st := mustOpen(t)
	cfg, err := st.Settings()
	if err != nil || !cfg.AutoFileWhenSure {
		t.Fatalf("auto_file_when_sure must be on by default: %+v, err=%v", cfg, err)
	}
	orig := []byte("Invoice 2025\nFrom: Acme GmbH\nDate: 2025-05-01\nTotal: 99.00 EUR\n")
	doc, err := st.Ingest(context.Background(), "acme.txt", orig, nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc.State != StateFiled || !strings.HasPrefix(doc.RelPath, "Invoices/Acme GmbH/") {
		t.Fatalf("expected auto-filed by default, got state=%q rel=%q uncertain=%v", doc.State, doc.RelPath, doc.Uncertain)
	}
	if _, err := st.UpdateSettings(Settings{AutoFileWhenSure: false}); err != nil {
		t.Fatal(err)
	}
	manualDoc, err := st.Ingest(context.Background(), "acme-2.txt", []byte("Invoice 2025\nFrom: Beta AG\nDate: 2025-06-01\nTotal: 42.00 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if manualDoc.State != StateNeedsYou || !strings.HasPrefix(manualDoc.RelPath, "Inbox/") {
		t.Fatalf("expected manual inbox when auto_file_when_sure is off, got state=%q rel=%q", manualDoc.State, manualDoc.RelPath)
	}
}

func TestListViewsCountsAndEdit(t *testing.T) {
	st := mustOpen(t)
	if _, err := st.UpdateSettings(Settings{AutoFileWhenSure: false}); err != nil {
		t.Fatal(err)
	}
	d1, err := st.Ingest(context.Background(), "bill.txt", []byte("Invoice\nFrom: PowerCo\nDate: 2025-03-01\nTotal: 50.00 EUR\nDue by: 2025-03-20\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	d2, err := st.Ingest(context.Background(), "tax.txt", []byte("Tax Assessment\nFrom: Finanzamt\nDate: 2025-02-10\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.File(d2.ID, "user"); err != nil {
		t.Fatal(err)
	}
	newTitle := "March Electricity"
	edited, err := st.UpdateFields(d1.ID, FieldPatch{Title: &newTitle, Tags: []string{"invoice", "home"}, HasTags: true}, "user")
	if err != nil || edited.Title != newTitle || len(edited.Tags) != 2 {
		t.Fatalf("edit failed: %+v err=%v", edited, err)
	}
	assertViews(t, st)
}

func assertViews(t *testing.T, st *Store) {
	t.Helper()
	now := time.Date(2025, 3, 10, 0, 0, 0, 0, time.UTC)
	inbox, counts, err := st.List(Filter{View: "inbox", Now: now})
	if err != nil {
		t.Fatal(err)
	}
	if len(inbox) != 1 || counts.Inbox != 1 || counts.All != 2 || counts.Deadlines != 1 {
		t.Fatalf("unexpected inbox/counts: len=%d counts=%+v", len(inbox), counts)
	}
	unpaid, _, err := st.List(Filter{View: "unpaid_month", Now: now})
	if err != nil || len(unpaid) != 1 {
		t.Fatalf("unpaid_month: len=%d err=%v", len(unpaid), err)
	}
	tax25, _, err := st.List(Filter{View: "tax_2025", Now: now})
	if err != nil || len(tax25) != 1 {
		t.Fatalf("tax_2025: len=%d err=%v", len(tax25), err)
	}
	if _, err := os.Stat(filepath.Join(st.Root(), ".tona", "documents.db")); err != nil {
		t.Fatalf(".tona/documents.db missing: %v", err)
	}
}

func TestDBPragmasIndexesAndTwoStepSimHash(t *testing.T) {
	st, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	var syncMode int
	if err := st.db.QueryRow(`PRAGMA synchronous`).Scan(&syncMode); err != nil || syncMode != 1 {
		t.Fatalf("PRAGMA synchronous = %d (err %v), want 1 (NORMAL)", syncMode, err)
	}
	for _, idx := range []string{"idx_documents_sha256", "idx_documents_updated", "idx_documents_state_type"} {
		var name string
		if err := st.db.QueryRow(`SELECT name FROM sqlite_master WHERE type = 'index' AND name = ?`, idx).Scan(&name); err != nil {
			t.Errorf("missing index %s: %v", idx, err)
		}
	}

	baseText := "Quarterly utility invoice from Stadtwerke Munich covering electricity meters and base fee for January."
	d1, err := st.Ingest(context.Background(), "orig.txt", []byte(baseText), nil)
	if err != nil {
		t.Fatal(err)
	}
	unrelated, err := st.Ingest(context.Background(), "unrelated.txt", []byte("Completely different gardening schedule with tomatoes basil compost watering instructions."), nil)
	if err != nil {
		t.Fatal(err)
	}
	// Corrupt unrelated pages_json: two-step lookup filters by SimHash first and never decodes distant rows.
	if _, err := st.db.Exec(`UPDATE documents SET pages_json = 'not-json' WHERE id = ?`, unrelated.ID); err != nil {
		t.Fatal(err)
	}
	nearText := "Quarterly utility invoice from Stadtwerke Munich covering electricity meters and base fee for February."
	d2, err := st.Ingest(context.Background(), "copy.txt", []byte(nearText), nil)
	if err != nil {
		t.Fatal(err)
	}
	if d2.DuplicateOf != d1.ID || d2.DuplicateKind != DuplicateNearText {
		t.Fatalf("expected near duplicate of %s, got %q (%q)", d1.ID, d2.DuplicateOf, d2.DuplicateKind)
	}
}

func TestOpenEnforcesOwnerOnlyDBPerms(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX permission bits not enforced on Windows")
	}
	root := t.TempDir()
	metaDir := filepath.Join(root, ".tona")
	if err := os.MkdirAll(metaDir, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.Chmod(metaDir, 0o755)
	dbPath := filepath.Join(metaDir, "documents.db")
	if err := os.WriteFile(dbPath, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	_ = os.Chmod(dbPath, 0o644)

	st, err := Open(root)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer st.Close()

	dirInfo, err := os.Stat(metaDir)
	if err != nil || dirInfo.Mode().Perm() != 0o700 {
		t.Fatalf(".tona perm want 0700, got %v err=%v", dirInfo, err)
	}
	dbInfo, err := os.Stat(dbPath)
	if err != nil || dbInfo.Mode().Perm() != 0o600 {
		t.Fatalf("documents.db perm want 0600, got %v err=%v", dbInfo, err)
	}
}

func TestStoreRejectsSymlinkEscapes(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("symlink creation requires elevated privileges on Windows")
	}
	outside := t.TempDir()
	secretPath := filepath.Join(outside, "secret.txt")
	if err := os.WriteFile(secretPath, []byte("OUTSIDE-SECRET"), 0o600); err != nil {
		t.Fatal(err)
	}

	// 1. Open rejects a symlinked root directory.
	linkRoot := filepath.Join(t.TempDir(), "link-root")
	if err := os.Symlink(outside, linkRoot); err != nil {
		t.Fatal(err)
	}
	if st, err := Open(linkRoot); err == nil {
		_ = st.Close()
		t.Fatal("expected Open to reject symlinked root directory")
	}

	// 2. Reading a document whose file was replaced by a symlink pointing outside root is rejected.
	st := mustOpen(t)
	doc, err := st.Ingest(context.Background(), "plain.txt", []byte("inside content"), nil)
	if err != nil {
		t.Fatal(err)
	}
	docFull := filepath.Join(st.Root(), filepath.FromSlash(doc.RelPath))
	if err := os.Remove(docFull); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(secretPath, docFull); err != nil {
		t.Fatal(err)
	}
	if _, _, err := st.FileBytes(doc.ID); err == nil {
		t.Fatal("expected FileBytes to reject symlink pointing outside root")
	}

	// 3. Creating or moving into a symlinked folder pointing outside root is rejected.
	escapedFolder := filepath.Join(st.Root(), "EscapeFolder")
	if err := os.Symlink(outside, escapedFolder); err != nil {
		t.Fatal(err)
	}
	if _, err := st.CreateFolder("EscapeFolder/Sub"); err == nil {
		t.Fatal("expected CreateFolder to reject symlinked parent folder")
	}
	doc2, err := st.Ingest(context.Background(), "note2.txt", []byte("do not leak outside"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.MoveDocument(doc2.ID, "EscapeFolder", "user"); err == nil {
		t.Fatal("expected MoveDocument to reject symlinked destination folder")
	}
	if entries, _ := os.ReadDir(outside); len(entries) != 1 {
		t.Fatalf("symlink escape wrote files outside root: %v", entries)
	}
}

func TestOpenRelativePath(t *testing.T) {
	t.Chdir(t.TempDir())
	st, err := Open("./rel-data/documents")
	if err != nil {
		t.Fatalf("Open relative path: %v", err)
	}
	defer st.Close()
	if _, _, err := st.List(Filter{}); err != nil {
		t.Fatalf("List on relative documents store: %v", err)
	}
}
