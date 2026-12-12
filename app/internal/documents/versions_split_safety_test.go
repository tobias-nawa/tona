// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package documents

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"testing"
)

func assertParentVersionsIntact(t *testing.T, st *Store, docID string, v1, v2 []byte) {
	t.Helper()
	got, err := st.Get(docID)
	if err != nil || got.VersionCount != 2 {
		t.Fatalf("parent state corrupted: count=%d err=%v", got.VersionCount, err)
	}
	gotV1, _, err := st.FileVersionBytes(docID, 1)
	if err != nil || !bytes.Equal(gotV1, v1) {
		t.Fatalf("v1 corrupted after failed split: err=%v", err)
	}
	gotV2, _, err := st.FileVersionBytes(docID, 2)
	if err != nil || !bytes.Equal(gotV2, v2) {
		t.Fatalf("v2 corrupted after failed split: err=%v", err)
	}
}

func TestSplitFileVersionPreservesParentWhenIngestFails(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()

	v1 := []byte("Version 1 original contract text for Alpha Corp\n")
	v2 := []byte("Version 2 amended contract text for Alpha Corp\n")

	d := mustIngestDoc(t, st, "contract.txt", v1, nil)
	folder := "Contracts"
	d, err := st.UpdateFields(d.ID, FieldPatch{Folder: &folder}, "user")
	if err != nil {
		t.Fatalf("UpdateFields: %v", err)
	}
	d, err = st.AddFileVersion(ctx, d.ID, "contract-v2.txt", v2, "v2 update", nil)
	if err != nil {
		t.Fatalf("AddFileVersion: %v", err)
	}

	// Replace empty Inbox with a regular file so ingestStandaloneLocked fails cleanly on all OSes.
	inboxPath := filepath.Join(st.Root(), "Inbox")
	_ = os.RemoveAll(inboxPath)
	if err := os.WriteFile(inboxPath, []byte("blocker"), 0o600); err != nil {
		t.Fatalf("create Inbox blocker: %v", err)
	}

	for _, verNum := range []int{2, 1} {
		if _, err := st.SplitFileVersion(ctx, d.ID, verNum, nil); err == nil {
			t.Fatalf("SplitFileVersion(v%d) unexpectedly succeeded despite blocked Inbox", verNum)
		}
		assertParentVersionsIntact(t, st, d.ID, v1, v2)
	}

	if err := os.Remove(inboxPath); err != nil {
		t.Fatalf("remove Inbox blocker: %v", err)
	}
	res, err := st.SplitFileVersion(ctx, d.ID, 2, nil)
	if err != nil {
		t.Fatalf("SplitFileVersion after unblocking: %v", err)
	}
	if res.Document.DuplicateOf != "" {
		t.Fatalf("split standalone doc falsely flagged as duplicate of %q", res.Document.DuplicateOf)
	}
	if res.Parent.VersionCount != 1 || res.Parent.SHA256 != sha256Hex(v1) {
		t.Fatalf("unexpected parent after split: %+v", res.Parent)
	}
}

func TestSplitFileVersionRollsBackStandaloneOnParentError(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()

	v1 := []byte("Version 1 archive bytes for Beta Corp\n")
	v2 := []byte("Version 2 active bytes for Beta Corp\n")
	d := mustIngestDoc(t, st, "beta.txt", v1, nil)
	d, err := st.AddFileVersion(ctx, d.ID, "beta-v2.txt", v2, "v2", nil)
	if err != nil {
		t.Fatalf("AddFileVersion: %v", err)
	}

	// Delete archived v1 file so ingestStandaloneLocked succeeds for v2, then revertToPreviousVersion fails.
	fv1, err := st.loadArchivedVersion(d.ID, 1)
	if err != nil {
		t.Fatalf("loadArchivedVersion: %v", err)
	}
	if err := st.removeRel(fv1.StoredRelPath); err != nil {
		t.Fatalf("removeRel archived v1: %v", err)
	}

	if _, err := st.SplitFileVersion(ctx, d.ID, 2, nil); err == nil {
		t.Fatal("expected SplitFileVersion to fail when archived v1 is missing")
	}
	all, _, err := st.List(Filter{View: "all"})
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if len(all) != 1 || all[0].ID != d.ID {
		t.Fatalf("expected rollback to delete orphan standalone doc; got %d docs", len(all))
	}
}
