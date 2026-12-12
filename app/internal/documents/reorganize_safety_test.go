// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package documents

import (
	"bytes"
	"fmt"
	"sync"
	"testing"
	"unicode/utf8"
)

func TestApplyReorganizeMidBatchSaveDocFailureRollsBackAllFiles(t *testing.T) {
	st := mustOpen(t)

	b1 := []byte("Document one body for Alpha Vendor\n")
	b2 := []byte("Document two body for Beta Vendor\n")
	d1 := mustIngestDoc(t, st, "alpha.txt", b1, nil)
	d2 := mustIngestDoc(t, st, "beta.txt", b2, nil)

	startFolder := "Origin"
	d1, err := st.UpdateFields(d1.ID, FieldPatch{Folder: &startFolder}, "user")
	if err != nil {
		t.Fatalf("move d1: %v", err)
	}
	d2, err = st.UpdateFields(d2.ID, FieldPatch{Folder: &startFolder}, "user")
	if err != nil {
		t.Fatalf("move d2: %v", err)
	}

	// Inject a DB failure during saveDoc of the second document after relocateToFolder moved its file on disk.
	triggerSQL := fmt.Sprintf(
		`CREATE TRIGGER fail_second_reorg BEFORE UPDATE ON documents
		 WHEN NEW.id = '%s' AND NEW.folder = 'TargetB'
		 BEGIN SELECT RAISE(ABORT, 'injected saveDoc failure'); END`,
		d2.ID,
	)
	if _, err := st.db.Exec(triggerSQL); err != nil {
		t.Fatalf("create trigger: %v", err)
	}

	_, err = st.ApplyReorganize([]ReorgMove{
		{DocID: d1.ID, To: "TargetB"},
		{DocID: d2.ID, To: "TargetB"},
	}, "group by target")
	if err == nil {
		t.Fatal("expected ApplyReorganize to fail on injected saveDoc error")
	}
	if _, err := st.db.Exec(`DROP TRIGGER fail_second_reorg`); err != nil {
		t.Fatalf("drop trigger: %v", err)
	}

	for _, tc := range []struct {
		id      string
		wantRel string
		wantB   []byte
	}{
		{d1.ID, d1.RelPath, b1},
		{d2.ID, d2.RelPath, b2},
	} {
		got, err := st.Get(tc.id)
		if err != nil {
			t.Fatalf("Get(%s): %v", tc.id, err)
		}
		if got.Folder != startFolder {
			t.Fatalf("doc %s folder = %q, want %q", tc.id, got.Folder, startFolder)
		}
		if got.RelPath != tc.wantRel {
			t.Fatalf("doc %s RelPath = %q, want %q", tc.id, got.RelPath, tc.wantRel)
		}
		raw, _, err := st.FileBytes(tc.id)
		if err != nil || !bytes.Equal(raw, tc.wantB) {
			t.Fatalf("doc %s file missing or corrupted after rollback: err=%v", tc.id, err)
		}
	}
}

func TestApplyAndUndoReorganizeConcurrentRaceSafety(t *testing.T) {
	st := mustOpen(t)

	b1 := []byte("Concurrent doc 1 bytes\n")
	b2 := []byte("Concurrent doc 2 bytes\n")
	d1 := mustIngestDoc(t, st, "c1.txt", b1, nil)
	d2 := mustIngestDoc(t, st, "c2.txt", b2, nil)

	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			target := fmt.Sprintf("Group%d", idx%2)
			res, err := st.ApplyReorganize([]ReorgMove{
				{DocID: d1.ID, To: target},
				{DocID: d2.ID, To: target},
			}, "pref")
			if err == nil && res.BatchID != "" && idx%2 == 1 {
				_, _ = st.UndoReorganize(res.BatchID)
			}
		}(i)
	}
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			title := fmt.Sprintf("Title %d", idx)
			_, _ = st.UpdateFields(d1.ID, FieldPatch{Title: &title}, "user")
			_, _ = st.Get(d2.ID)
		}(i)
	}
	wg.Wait()

	for _, tc := range []struct {
		id   string
		want []byte
	}{{d1.ID, b1}, {d2.ID, b2}} {
		raw, _, err := st.FileBytes(tc.id)
		if err != nil || !bytes.Equal(raw, tc.want) {
			t.Fatalf("doc %s lost file after concurrent reorganize/undo: err=%v", tc.id, err)
		}
	}
}

func TestMoveMatchingUnderPrefixUnicodeCaseLength(t *testing.T) {
	cases := []struct {
		name   string
		folder string
		target string
		want   string
	}{
		{name: "expand_2b_to_3b", folder: "Ⱥ", target: "Archive/Ⱥ", want: "Archive/Ⱥ"},
		{name: "shrink_turkish_i", folder: "İstanbul/2025", target: "Archive/İstanbul", want: "Archive/İstanbul/2025"},
		{name: "shrink_single_turkish_i", folder: "İ/2025", target: "Archive/İ", want: "Archive/İ/2025"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			docs := []ReorgDocInfo{{ID: "d1", Folder: tc.folder, DocType: "invoice"}}
			assign := map[string]string{"d1": tc.folder}
			moved := moveMatchingUnderPrefix(docs, assign, tc.target, "move under "+tc.target)
			if moved != 1 {
				t.Fatalf("moved = %d, want 1", moved)
			}
			got := assign["d1"]
			if !utf8.ValidString(got) {
				t.Fatalf("invalid utf-8 folder %q", got)
			}
			if got != tc.want {
				t.Fatalf("assign[d1] = %q, want %q", got, tc.want)
			}
		})
	}
}
