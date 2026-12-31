// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/backup"
)

func TestSanitizeFolderPathSecurityAndDepth(t *testing.T) {
	good := map[string]string{
		"Cloud/AWS":                         "Cloud/AWS",
		"  Infrastruktur/Cloud/AWS ":        "Infrastruktur/Cloud/AWS",
		"Handbuecher/Werkstatt":             "Handbuecher/Werkstatt",
		"A/B/C/D":                           "A/B/C/D",
		"Finanzen\\Steuer":                  "Finanzen/Steuer",
		"Caf\u00e9/R\u00e9sum\u00e9":        "Caf\u00e9/R\u00e9sum\u00e9",
		"R&D/Hardware_Specs":                "R&D/Hardware_Specs",
		"Rechnungen/Rechnungen":             "Rechnungen",
		"Work/rechnungen/Rechnungen/2026":   "Work/rechnungen/2026",
		"Rechnungen/rechnungen/RECHNUNGEN":  "Rechnungen",
		"Work/Rechnungen/Rechnungen/2026/Q": "Work/Rechnungen/2026/Q",
		"a/b/a":                             "a/b/a",
		"":                                  "",
	}
	for in, want := range good {
		got, err := SanitizeFolderPath(in)
		if err != nil || got != want {
			t.Errorf("SanitizeFolderPath(%q) = (%q, %v), want (%q, nil)", in, got, err, want)
		}
	}
	bad := []string{
		"../etc",
		"Cloud/../Secret",
		"/etc/passwd",
		"\\Windows\\System32",
		"C:/Users/Alice",
		".tona",
		".TONA/sub",
		"Cloud/.hidden",
		"Inbox",
		"INBOX/sub",
		"CON/sub",
		"Cloud/NUL",
		"A/B/C/D/E",
		"Cloud/\x00AWS",
		"Cloud/AWS\nEvil",
		"~/docs",
	}
	for _, in := range bad {
		if got, err := SanitizeFolderPath(in); err == nil {
			t.Errorf("SanitizeFolderPath(%q) unexpectedly accepted as %q", in, got)
		}
	}
}

func mustIngestMoved(t *testing.T, st *Store, name, body, folder string) Document {
	t.Helper()
	d, err := st.Ingest(context.Background(), name, []byte(body), nil)
	if err != nil {
		t.Fatal(err)
	}
	moved, err := st.MoveDocument(d.ID, folder, "user")
	if err != nil {
		t.Fatal(err)
	}
	return moved
}

func TestHierarchicalFoldersCRUDAndRecursiveCounts(t *testing.T) {
	st := mustOpen(t)
	if path, err := st.CreateFolder("Projects/Workshop"); err != nil || path != "Projects/Workshop" {
		t.Fatalf("CreateFolder failed: path=%q err=%v", path, err)
	}
	if _, err := os.Stat(filepath.Join(st.Root(), "Projects", "Workshop")); err != nil {
		t.Fatalf("expected physical folder on disk: %v", err)
	}
	mustIngestMoved(t, st, "aws-mar.txt", "Invoice\nFrom: AWS\nDate: 2026-03-31\nTotal: 148.20 EUR\n", "Cloud/AWS")
	mustIngestMoved(t, st, "azure-q1.txt", "Invoice\nFrom: Azure\nDate: 2026-03-28\nTotal: 89.50 EUR\n", "Cloud/Azure")

	list, counts, err := st.List(Filter{View: "folder", Folder: "Cloud"})
	if err != nil {
		t.Fatal(err)
	}
	if len(list) != 2 || counts.Folders["Cloud"] != 2 || counts.Folders["Cloud/AWS"] != 1 || counts.Folders["Projects/Workshop"] != 0 {
		t.Fatalf("unexpected folder list/counts: len=%d counts=%+v", len(list), counts.Folders)
	}
	if err := st.DeleteFolder("Cloud/AWS"); err == nil {
		t.Fatal("expected deleting non-empty folder to fail")
	}
	if err := st.DeleteFolder("Projects/Workshop"); err != nil {
		t.Fatalf("DeleteFolder empty failed: %v", err)
	}
	folders, err := st.Folders()
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(strings.Join(folders, ","), "Projects") {
		t.Fatalf("deleted folder still listed: %v", folders)
	}
}

func TestMoveDocumentLearnsFolderRuleAndUndoes(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()

	orig := []byte("Invoice April 2026\nFrom: Hetzner Online\nDate: 2026-04-02\nTotal: 38.90 EUR\n")
	d1, err := st.Ingest(ctx, "hetzner-apr.txt", orig, nil)
	if err != nil {
		t.Fatal(err)
	}
	origRel := d1.RelPath
	moved, err := st.MoveDocument(d1.ID, "Cloud/Hetzner", "user")
	if err != nil {
		t.Fatal(err)
	}
	if moved.Folder != "Cloud/Hetzner" || !strings.HasPrefix(moved.RelPath, "Cloud/Hetzner/") {
		t.Fatalf("MoveDocument did not relocate doc: %+v", moved)
	}
	gotBytes, _, err := st.FileBytes(d1.ID)
	if err != nil || !bytes.Equal(gotBytes, orig) {
		t.Fatalf("original file bytes altered after move: err=%v", err)
	}

	// Next upload from the same sender auto-sorts into Cloud/Hetzner via learned rule.
	d2, err := st.Ingest(ctx, "hetzner-may.txt", []byte("Invoice May 2026\nFrom: Hetzner Online\nDate: 2026-05-02\nTotal: 41.20 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if d2.Folder != "Cloud/Hetzner" || d2.State != StateFiled {
		t.Fatalf("learned folder rule did not apply: folder=%q state=%q", d2.Folder, d2.State)
	}

	// Undo restores d1's previous folder and file path on disk.
	undone, err := st.Undo(d1.ID)
	if err != nil {
		t.Fatal(err)
	}
	if undone.Folder != d1.Folder || undone.RelPath != origRel {
		t.Fatalf("Undo did not restore folder/path: got (%q, %q), want (%q, %q)", undone.Folder, undone.RelPath, d1.Folder, origRel)
	}
}

func TestManualAutoFilesAndSummaryAndScopeLeakGuard(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()

	// Seed one shared folder and one local-only private folder.
	shared, err := st.Ingest(ctx, "aws.txt", []byte("Invoice\nFrom: AWS\nDate: 2026-03-31\nTotal: 100.00 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.MoveDocument(shared.ID, "Cloud/AWS", "user"); err != nil {
		t.Fatal(err)
	}
	priv, err := st.Ingest(ctx, "secret.txt", []byte("Confidential medical diagnosis and doctor notes for 2026."), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.SetScope(priv.ID, ScopeLocal, "chat-secret"); err != nil {
		t.Fatal(err)
	}
	if _, err := st.MoveDocument(priv.ID, "Private/MedicalSecret", "user"); err != nil {
		t.Fatal(err)
	}
	if _, err := st.UpdateSettings(Settings{AutoFileWhenSure: true, FilingPreferences: "Put manuals under Manuals/<Area>."}); err != nil {
		t.Fatal(err)
	}

	fe := &fakeExtractor{resp: ExtractResponse{
		DocType: "Manual",
		Title:   "Helios-9 Compressor Manual",
		Folder:  "Manuals/Workshop",
		Summary: "Operating manual for Helios-9 compressor. Ambient range -10 C to +45 C; replace air filter every 500 hours.",
		Fields:  map[string]string{},
	}}
	st.Extractor = fe

	manual, err := st.Ingest(ctx, "helios-9-manual.txt", []byte("# Helios-9 Manual\nWorkshop use. Ambient range -10 C to +45 C.\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if manual.State != StateFiled || manual.Folder != "Manuals/Workshop" || manual.Summary == "" {
		t.Fatalf("manual without sender should auto-file with summary: %+v", manual)
	}
	joinedFolders := strings.Join(fe.got.KnownFolders, ",")
	if !strings.Contains(joinedFolders, "Cloud/AWS") {
		t.Fatalf("expected shared folder in KnownFolders, got %v", fe.got.KnownFolders)
	}
	if strings.Contains(joinedFolders, "MedicalSecret") {
		t.Fatalf("scope=local folder leaked into KnownFolders: %v", fe.got.KnownFolders)
	}
	if fe.got.FilingPreferences != "Put manuals under Manuals/<Area>." {
		t.Fatalf("expected filing preferences in ExtractRequest, got %q", fe.got.FilingPreferences)
	}
}

type fakeReorganizer struct {
	got  ReorgRequest
	resp ReorgProposal
	err  error
}

func (f *fakeReorganizer) Propose(_ context.Context, req ReorgRequest) (ReorgProposal, error) {
	f.got = req
	if f.err != nil {
		return ReorgProposal{}, f.err
	}
	return f.resp, nil
}

func TestReorganizeProposeApplyUndoAndScopeIsolation(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()

	aws := mustIngestMoved(t, st, "aws.txt", "Invoice\nFrom: AWS\nDate: 2026-03-31\nTotal: 148.20 EUR\n", "Cloud/AWS")
	mustIngestMoved(t, st, "tax.txt", "Tax Notice 2025\nFrom: Finanzamt\nDate: 2026-03-20\n", "Finance/Tax")
	priv := mustIngestMoved(t, st, "priv.txt", "Private HR salary slip 2026\nFrom: HR\nDate: 2026-03-01\n", "Private/Salary")
	_, _ = st.SetScope(priv.ID, ScopeLocal, "chat-hr")

	prop, err := st.ProposeReorganize(ctx, "", nil)
	if err != nil {
		t.Fatal(err)
	}
	assertReorgProposalClean(t, prop, aws.ID)
	assertReorgRejectsUnsafe(t, st, priv.ID, aws.ID)
	assertReorgApplyAndUndo(t, st, prop, aws)
	assertReorganizerSkipsLocal(t, st, prop, priv.ID)
}

func assertReorgProposalClean(t *testing.T, prop ReorgProposal, awsID string) {
	t.Helper()
	if len(prop.Moves) != 1 || prop.Moves[0].DocID != awsID || prop.Moves[0].To != "Finance/Cloud/AWS" {
		t.Fatalf("unexpected fallback proposal moves: %+v", prop)
	}
	for _, tf := range prop.ProposedTree {
		if strings.Contains(tf.Path, "Salary") {
			t.Fatalf("scope=local folder leaked into ProposedTree: %+v", prop.ProposedTree)
		}
	}
}

func assertReorgRejectsUnsafe(t *testing.T, st *Store, privID, awsID string) {
	t.Helper()
	if _, err := st.ApplyReorganize([]ReorgMove{{DocID: privID, To: "Public/Leaked"}}, ""); err == nil {
		t.Fatal("expected ApplyReorganize to reject scope=local document")
	}
	if _, err := st.ApplyReorganize([]ReorgMove{{DocID: awsID, To: "../Escape"}}, ""); err == nil {
		t.Fatal("expected ApplyReorganize to reject traversal path")
	}
}

func assertReorgApplyAndUndo(t *testing.T, st *Store, prop ReorgProposal, aws Document) {
	t.Helper()
	applied, err := st.ApplyReorganize(prop.Moves, prop.Preferences)
	if err != nil || applied.BatchID == "" || applied.MovedCount != 1 {
		t.Fatalf("unexpected apply result: %+v err=%v", applied, err)
	}
	awsAfter, _ := st.Get(aws.ID)
	if awsAfter.Folder != "Finance/Cloud/AWS" || !strings.HasPrefix(awsAfter.RelPath, "Finance/Cloud/AWS/") {
		t.Fatalf("AWS doc not moved on apply: %+v", awsAfter)
	}
	if stAfter, _ := st.Settings(); stAfter.FilingPreferences == "" {
		t.Fatal("expected preferences persisted on apply")
	}
	undone, err := st.UndoReorganize(applied.BatchID)
	if err != nil || undone.MovedCount != 1 {
		t.Fatalf("unexpected undo result: %+v err=%v", undone, err)
	}
	awsRestored, _ := st.Get(aws.ID)
	if awsRestored.Folder != "Cloud/AWS" || awsRestored.RelPath != aws.RelPath {
		t.Fatalf("AWS doc not restored after batch undo: got (%q, %q)", awsRestored.Folder, awsRestored.RelPath)
	}
	if _, err := st.UndoReorganize(applied.BatchID); err == nil {
		t.Fatal("expected double undo of same batch to fail")
	}
}

func assertReorganizerSkipsLocal(t *testing.T, st *Store, prop ReorgProposal, privID string) {
	t.Helper()
	fr := &fakeReorganizer{resp: prop}
	st.Reorganizer = fr
	if _, err := st.ProposeReorganize(context.Background(), "Keep flat", []string{"First pass"}); err != nil {
		t.Fatal(err)
	}
	for _, d := range fr.got.Documents {
		if d.ID == privID {
			t.Fatalf("scope=local doc leaked to Reorganizer: %+v", fr.got.Documents)
		}
	}
	if len(fr.got.Documents) != 2 {
		t.Fatalf("expected 2 shared docs in ReorgRequest, got %d", len(fr.got.Documents))
	}
}

func TestDeleteFolderEscapesLikeWildcards(t *testing.T) {
	st := mustOpen(t)
	if _, err := st.CreateFolder("Tax_2025/Sub"); err != nil {
		t.Fatal(err)
	}
	if _, err := st.CreateFolder("Tax-2025/Q1"); err != nil {
		t.Fatal(err)
	}

	// Deleting empty Tax_2025 removes its own empty child Tax_2025/Sub but preserves sibling Tax-2025/Q1.
	if err := st.DeleteFolder("Tax_2025"); err != nil {
		t.Fatalf("DeleteFolder(Tax_2025) failed: %v", err)
	}
	folders, err := st.Folders()
	if err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(folders, ",")
	if strings.Contains(joined, "Tax_2025") {
		t.Fatalf("Tax_2025 or its empty child remained after delete: %v", folders)
	}
	if !strings.Contains(joined, "Tax-2025/Q1") {
		t.Fatalf("sibling Tax-2025/Q1 was deleted by unescaped LIKE wildcard: %v", folders)
	}

	// Deleting empty Tax_2025 succeeds even when sibling Tax-2025/Q1 holds a document.
	if _, err := st.CreateFolder("Tax_2025"); err != nil {
		t.Fatal(err)
	}
	mustIngestMoved(t, st, "sib.txt", "Invoice\nFrom: Sib\nDate: 2025-01-10\n", "Tax-2025/Q1")
	if err := st.DeleteFolder("Tax_2025"); err != nil {
		t.Fatalf("DeleteFolder(Tax_2025) blocked by document in Tax-2025/Q1: %v", err)
	}

	// Non-empty Tax_2025 (document in child Tax_2025/Q1) still fails with "folder is not empty".
	mustIngestMoved(t, st, "own.txt", "Invoice\nFrom: Own\nDate: 2025-02-10\n", "Tax_2025/Q1")
	if err := st.DeleteFolder("Tax_2025"); err == nil || !strings.Contains(err.Error(), "folder is not empty") {
		t.Fatalf("DeleteFolder(non-empty Tax_2025) err = %v; want folder is not empty", err)
	}
}

func TestSanitizeFolderSegmentReservedExtensionsAndTruncationEdges(t *testing.T) {
	rejected := []string{
		"CON.txt",
		"NUL.1",
		"lpt1.pdf",
		"CON .txt",
		"Cloud/CON.txt",
		"Cloud/NUL.1",
		"Cloud/lpt1.pdf",
		"inbox" + strings.Repeat(".", 44) + "a",
	}
	for _, in := range rejected {
		if got, err := SanitizeFolderPath(in); err == nil {
			t.Errorf("SanitizeFolderPath(%q) = %q, nil; want error", in, got)
		}
	}

	wantTrimmed := strings.Repeat("a", 47)
	for _, in := range []string{
		strings.Repeat("a", 47) + ".b",
		strings.Repeat("a", 47) + " b",
	} {
		got, err := SanitizeFolderPath(in)
		if err != nil {
			t.Fatalf("SanitizeFolderPath(%q) unexpected error: %v", in, err)
		}
		if got != wantTrimmed {
			t.Fatalf("SanitizeFolderPath(%q) = %q; want %q", in, got, wantTrimmed)
		}
		if strings.HasSuffix(got, ".") || strings.HasSuffix(got, " ") {
			t.Fatalf("SanitizeFolderPath(%q) left trailing dot/space: %q", in, got)
		}
	}

	// End-to-end check: truncated folder segment produces a backup-valid archive path.
	dataDir := t.TempDir()
	st, err := Open(filepath.Join(dataDir, "documents"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	mustIngestMoved(t, st, "edge.txt", "Invoice\nFrom: Edge\nDate: 2026-03-01\n", strings.Repeat("a", 47)+".b")
	archivePath := filepath.Join(t.TempDir(), "snap.zip")
	if _, err := backup.Create(backup.CreateOptions{DataDir: dataDir, OutPath: archivePath}); err != nil {
		t.Fatalf("backup.Create failed: %v", err)
	}
	if _, err := backup.Verify(archivePath, ""); err != nil {
		t.Fatalf("backup.Verify failed on truncated folder path: %v", err)
	}
}

func TestListFolderUnpaidMonthWithZeroNow(t *testing.T) {
	for attempt := range 2 {
		st := mustOpen(t)
		if _, err := st.UpdateSettings(Settings{AutoFileWhenSure: false}); err != nil {
			t.Fatal(err)
		}
		ym := time.Now().UTC().Format("2006-01")
		body := "Invoice\nFrom: PowerCo\nDate: " + ym + "-05\nTotal: 75.00 EUR\nDue by: " + ym + "-20\n"
		inv, err := st.Ingest(context.Background(), "power-bill.txt", []byte(body), nil)
		if err != nil {
			t.Fatal(err)
		}
		if inv.State == StateFiled || !folderMatches(inv.Folder, "Invoices") {
			t.Fatalf("expected unpaid invoice under Invoices folder, got state=%q folder=%q", inv.State, inv.Folder)
		}
		if _, err := st.Ingest(context.Background(), "old-bill.txt", []byte("Invoice\nFrom: PowerCo\nDate: 2020-01-05\nTotal: 15.00 EUR\n"), nil); err != nil {
			t.Fatal(err)
		}

		got, _, err := st.List(Filter{Folder: "Invoices", View: "unpaid_month"})
		if err != nil {
			t.Fatal(err)
		}
		if time.Now().UTC().Format("2006-01") != ym && attempt == 0 {
			continue
		}
		if len(got) != 1 || got[0].ID != inv.ID {
			t.Fatalf("List(Folder=Invoices, View=unpaid_month) = %d docs (%+v), want [%s]", len(got), got, inv.ID)
		}
		return
	}
}
