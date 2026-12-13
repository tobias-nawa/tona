// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package knowledge

import (
	"context"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func TestSourceUsedInDeletedFrontmatterLocalNoteNeverResurrects(t *testing.T) {
	ws := newTestWorkspace(t)
	ctx := context.Background()

	mustCreateNote(t, ws.notes, "", "CobaltSecretPlan",
		"---\nscope: local\n---\n\n# CobaltSecretPlan\n\nConfidential roadmap.\n")
	src, err := ws.sources.Add("shared-budget.md", sources.Uploaded, "Uploaded",
		strings.NewReader("# Shared Budget\n\nCompany: OpenCorp GmbH\n"))
	if err != nil {
		t.Fatal(err)
	}
	// Simulate legacy UsedIn metadata written before local-note RecordUse filtering.
	if err := ws.sources.RecordUse(src.ID, sources.Use{
		Kind:  "note",
		Ref:   "CobaltSecretPlan",
		Title: "CobaltSecretPlan",
	}); err != nil {
		t.Fatal(err)
	}

	if _, err := ws.syncer.Sync(ctx); err != nil {
		t.Fatal(err)
	}
	assertNoLeak(t, ws, []string{"CobaltSecretPlan"})

	// Deleting the frontmatter-local note removes its .md file; its legacy UsedIn entry must never resurrect.
	if _, err := ws.notes.Delete("CobaltSecretPlan", true); err != nil {
		t.Fatal(err)
	}
	if err := ws.syncer.PurgeNote("CobaltSecretPlan"); err != nil {
		t.Fatal(err)
	}
	if _, err := ws.syncer.Sync(ctx); err != nil {
		t.Fatal(err)
	}
	assertNoLeak(t, ws, []string{"CobaltSecretPlan"})

	if _, err := ws.syncer.Rebuild(ctx); err != nil {
		t.Fatal(err)
	}
	assertNoLeak(t, ws, []string{"CobaltSecretPlan"})

	if hits, err := ws.store.QueryContext("OpenCorp", "", 5); err != nil || len(hits) == 0 {
		t.Fatalf("expected shared OpenCorp to remain after rebuild, got %+v err=%v", hits, err)
	}
}

func TestSourceUsedInSharedNotePurgedWhenLocalOrDeleted(t *testing.T) {
	ws := newTestWorkspace(t)
	ctx := context.Background()

	mustCreateNote(t, ws.notes, "", "QuartzBoardBrief", "# QuartzBoardBrief\n\nBoard notes.\n")
	mustCreateNote(t, ws.notes, "", "AmberEphemeralMemo", "# AmberEphemeralMemo\n\nTemporary memo.\n")

	src, err := ws.sources.Add("summary.md", sources.Uploaded, "Uploaded",
		strings.NewReader("# Summary\n\nCompany: OpenCorp GmbH\n"))
	if err != nil {
		t.Fatal(err)
	}
	if err := ws.sources.RecordUse(src.ID, sources.Use{Kind: "note", Ref: "QuartzBoardBrief", Title: "QuartzBoardBrief"}); err != nil {
		t.Fatal(err)
	}
	if err := ws.sources.RecordUse(src.ID, sources.Use{Kind: "note", Ref: "AmberEphemeralMemo", Title: "AmberEphemeralMemo"}); err != nil {
		t.Fatal(err)
	}

	if _, err := ws.syncer.Sync(ctx); err != nil {
		t.Fatal(err)
	}
	if hits, err := ws.store.QueryContext("QuartzBoardBrief", "", 5); err != nil || len(hits) == 0 {
		t.Fatalf("expected shared QuartzBoardBrief indexed, got %+v err=%v", hits, err)
	}
	if hits, err := ws.store.QueryContext("AmberEphemeralMemo", "", 5); err != nil || len(hits) == 0 {
		t.Fatalf("expected shared AmberEphemeralMemo indexed, got %+v err=%v", hits, err)
	}

	// Mark one note local and delete the other; incremental Sync and Rebuild must both exclude them.
	if _, err := ws.notes.SetScope("QuartzBoardBrief", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if err := ws.syncer.PurgeNote("QuartzBoardBrief"); err != nil {
		t.Fatal(err)
	}
	if _, err := ws.notes.Delete("AmberEphemeralMemo", true); err != nil {
		t.Fatal(err)
	}
	if err := ws.syncer.PurgeNote("AmberEphemeralMemo"); err != nil {
		t.Fatal(err)
	}

	if _, err := ws.syncer.Sync(ctx); err != nil {
		t.Fatal(err)
	}
	assertNoLeak(t, ws, []string{"QuartzBoardBrief", "AmberEphemeralMemo"})

	if _, err := ws.syncer.Rebuild(ctx); err != nil {
		t.Fatal(err)
	}
	assertNoLeak(t, ws, []string{"QuartzBoardBrief", "AmberEphemeralMemo"})
}
