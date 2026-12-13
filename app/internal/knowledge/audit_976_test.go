// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package knowledge

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func TestReferencedNoteLocalPurgesEntitiesEdgesAndPreservesPins(t *testing.T) {
	ws := newTestWorkspace(t)
	ctx := context.Background()

	mustCreateNote(t, ws.notes, "", "ProjectHub",
		"# ProjectHub\n\nCompany: OpenCorp GmbH\nSee [Private](SecretSpec.md) and [[SecretSpec]].\n")
	mustCreateNote(t, ws.notes, "", "SecretSpec",
		"# SecretSpec\n\nCompany: PhantomVault GmbH\n")

	if _, err := ws.syncer.Sync(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err := ws.store.EntityByID("ent:secretspec"); err != nil {
		t.Fatalf("expected SecretSpec entity before scope change: %v", err)
	}
	if pinned, err := ws.store.TogglePin("ent:opencorp-gmbh"); err != nil || !pinned.Pinned {
		t.Fatalf("pin OpenCorp GmbH: %+v err=%v", pinned, err)
	}

	if _, err := ws.notes.SetScope("SecretSpec", "local"); err != nil {
		t.Fatal(err)
	}
	if err := ws.syncer.PurgeNote("SecretSpec"); err != nil {
		t.Fatal(err)
	}
	if _, err := ws.syncer.Sync(ctx); err != nil {
		t.Fatal(err)
	}

	assertNoLeak(t, ws, []string{"SecretSpec", "PhantomVault"})
	assertHubCleanedAndPinPreserved(t, ws)

	st, err := ws.syncer.Sync(ctx)
	if err != nil || st.Indexed != 0 || st.Purged != 0 {
		t.Fatalf("expected steady-state no-op sync, got %+v err=%v", st, err)
	}
}

func assertHubCleanedAndPinPreserved(t *testing.T, ws *testWorkspace) {
	t.Helper()
	hub, err := ws.store.EntityByID("ent:projecthub")
	if err != nil {
		t.Fatalf("expected ProjectHub to remain: %v", err)
	}
	for _, conn := range hub.Connections {
		if strings.Contains(strings.ToLower(conn.Name), "secretspec") {
			t.Fatalf("stale edge to local note remained: %+v", conn)
		}
	}
	openCorp, err := ws.store.EntityByID("ent:opencorp-gmbh")
	if err != nil || !openCorp.Entity.Pinned {
		t.Fatalf("expected OpenCorp pin preserved after scope reindex, got %+v err=%v", openCorp.Entity, err)
	}
}

func TestReferencedDocumentAndSourceLocalPurgedOnSync(t *testing.T) {
	ws := newTestWorkspace(t)
	ctx := context.Background()

	doc, err := ws.docs.Ingest(ctx, "aurora-contract.txt", []byte("Contract from AuroraSecret AG\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	src, err := ws.sources.Add("velvet-notes.md", sources.Uploaded, "Uploaded", strings.NewReader("# VelvetSecret\n"))
	if err != nil {
		t.Fatal(err)
	}
	c, err := ws.chats.Create("Shared review")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ws.chats.Append(c.ID, chats.Message{
		Role:      "assistant",
		Content:   "Discussed **OpenCorp GmbH** milestones.",
		Citations: []chats.Citation{{Kind: "document", ID: doc.ID, Title: "AuroraContractTitle"}},
		Time:      time.Now().UTC(),
	}); err != nil {
		t.Fatal(err)
	}
	mustCreateNote(t, ws.notes, "", "SummaryNote", "# SummaryNote\n\nSee [[velvet-notes.md]].\n")

	if _, err := ws.syncer.Sync(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err := ws.docs.SetScope(doc.ID, "local", c.ID); err != nil {
		t.Fatal(err)
	}
	if err := ws.syncer.PurgeDocument(doc.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := ws.sources.SetScope(src.ID, "local", c.ID); err != nil {
		t.Fatal(err)
	}
	if err := ws.syncer.PurgeSourceItem(src.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := ws.syncer.Sync(ctx); err != nil {
		t.Fatal(err)
	}

	assertNoLeak(t, ws, []string{"AuroraSecret", "aurora-contract", "VelvetSecret", "velvet-notes"})
}

func TestSourceUsedInLocalChatTitleAbsentAfterSyncAndRebuild(t *testing.T) {
	ws := newTestWorkspace(t)
	ctx := context.Background()

	c, err := ws.chats.Create("")
	if err != nil {
		t.Fatal(err)
	}
	c, err = ws.chats.Append(c.ID,
		chats.Message{Role: "user", Content: "Confidential PhoenixSecret-42 roadmap", Time: time.Now().UTC()},
		chats.Message{Role: "user", Content: "Shared update about **OpenCorp GmbH**.", Time: time.Now().UTC()},
	)
	if err != nil {
		t.Fatal(err)
	}
	src, err := ws.sources.Add("quarterly-plan.md", sources.Uploaded, "Uploaded",
		strings.NewReader("# Quarterly Plan\n\nCompany: OpenCorp GmbH\n"))
	if err != nil {
		t.Fatal(err)
	}
	if err := ws.sources.RecordUse(src.ID, sources.Use{Kind: "chat", Ref: c.ID, Title: c.Title}); err != nil {
		t.Fatal(err)
	}

	if _, err := ws.syncer.Sync(ctx); err != nil {
		t.Fatal(err)
	}
	if hits, err := ws.store.QueryContext("PhoenixSecret", "", 5); err != nil || len(hits) == 0 {
		t.Fatalf("expected PhoenixSecret indexed before scope change, got %+v err=%v", hits, err)
	}

	if _, err := ws.chats.SetMessageScope(c.ID, 0, chats.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if err := ws.syncer.SyncChat(c.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := ws.syncer.Sync(ctx); err != nil {
		t.Fatal(err)
	}
	assertNoLeak(t, ws, []string{"PhoenixSecret"})

	if _, err := ws.syncer.Rebuild(ctx); err != nil {
		t.Fatal(err)
	}
	assertNoLeak(t, ws, []string{"PhoenixSecret"})

	if hits, err := ws.store.QueryContext("OpenCorp", "", 5); err != nil || len(hits) == 0 {
		t.Fatalf("expected shared OpenCorp to remain after rebuild, got %+v err=%v", hits, err)
	}
}

func TestSourceUsedInDeletedChatTitleAbsentAfterSyncAndRebuild(t *testing.T) {
	ws := newTestWorkspace(t)
	ctx := context.Background()

	c, err := ws.chats.Create("Ephemeral OrionSecret-88 briefing")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ws.chats.Append(c.ID, chats.Message{
		Role: "user", Content: "Review **OpenCorp GmbH** numbers.", Time: time.Now().UTC(),
	}); err != nil {
		t.Fatal(err)
	}
	src, err := ws.sources.Add("briefing.md", sources.Uploaded, "Uploaded",
		strings.NewReader("# Briefing\n\nCompany: OpenCorp GmbH\n"))
	if err != nil {
		t.Fatal(err)
	}
	if err := ws.sources.RecordUse(src.ID, sources.Use{Kind: "chat", Ref: c.ID, Title: c.Title}); err != nil {
		t.Fatal(err)
	}

	if _, err := ws.syncer.Sync(ctx); err != nil {
		t.Fatal(err)
	}
	if err := ws.chats.Delete(c.ID); err != nil {
		t.Fatal(err)
	}
	if err := ws.syncer.PurgeChat(c.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := ws.syncer.Sync(ctx); err != nil {
		t.Fatal(err)
	}
	assertNoLeak(t, ws, []string{"OrionSecret"})

	if _, err := ws.syncer.Rebuild(ctx); err != nil {
		t.Fatal(err)
	}
	assertNoLeak(t, ws, []string{"OrionSecret"})
}
