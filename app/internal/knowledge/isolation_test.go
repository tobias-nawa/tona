// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package knowledge

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func seedLocalItems(t *testing.T, ws *testWorkspace) {
	t.Helper()
	ctx := context.Background()
	mustCreateNote(t, ws.notes, "", "PrivateVault", "# PrivateVault\n\nCompany: CobaltSecret GmbH\n")
	if _, err := ws.notes.SetScope("PrivateVault", "local"); err != nil {
		t.Fatal(err)
	}
	mustCreateNote(t, ws.notes, "PrivateVault", "NestedChild", "# NestedChild\n\nContact: Frau ObsidianSecret\n")
	mustCreateNote(t, ws.notes, "", "FrontLocal", "---\nscope: local\n---\n# FrontLocal\n\nSystem: QuartzSecret-9\n")
	mustCreateNote(t, ws.notes, "FrontLocal", "DeepNote", "# DeepNote\n\nDecision: EmeraldSecret Policy\n")
	mustCreateNote(t, ws.notes, "", "PublicOverview", "# PublicOverview\n\nCompany: OpenCorp GmbH\nSee [Private](PrivateVault.md) and [[FrontLocal]].\n")

	doc, err := ws.docs.Ingest(ctx, "secret-payroll.txt", []byte("Payroll from SapphireSecret AG\nAmount: 9999 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ws.docs.SetScope(doc.ID, "local", "chat-1"); err != nil {
		t.Fatal(err)
	}
	seedLocalChatAndSource(t, ws)
}

func seedLocalChatAndSource(t *testing.T, ws *testWorkspace) {
	t.Helper()
	c, err := ws.chats.Create("")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ws.chats.Append(c.ID,
		chats.Message{Role: "user", Content: "Confidential TopazSecret-7 credentials", Time: time.Now().UTC()},
		chats.Message{Role: "user", Content: "Shared update about **OpenCorp GmbH**.", Time: time.Now().UTC()},
	); err != nil {
		t.Fatal(err)
	}
	if _, err := ws.chats.SetMessageScope(c.ID, 0, "local"); err != nil {
		t.Fatal(err)
	}
	src, err := ws.sources.Add("ambersecret-plan.md", sources.Uploaded, "Uploaded", strings.NewReader("# AmberSecret\n\nCompany: AmberSecret SE\n"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ws.sources.SetScope(src.ID, "local", "chat-1"); err != nil {
		t.Fatal(err)
	}
}

func TestScopeLocalNeverIndexesNotesDescendantsDocsChatsOrSources(t *testing.T) {
	ws := newTestWorkspace(t)
	seedLocalItems(t, ws)
	if _, err := ws.syncer.Sync(context.Background()); err != nil {
		t.Fatal(err)
	}
	secrets := []string{
		"CobaltSecret", "ObsidianSecret", "QuartzSecret", "EmeraldSecret",
		"SapphireSecret", "TopazSecret", "AmberSecret", "PrivateVault", "FrontLocal", "NestedChild", "DeepNote",
	}
	assertNoLeak(t, ws, secrets)

	g, err := ws.store.Graph("", "")
	if err != nil {
		t.Fatal(err)
	}
	foundOpen := false
	for _, e := range g.Entities {
		if strings.Contains(e.Name, "OpenCorp") {
			foundOpen = true
		}
	}
	if !foundOpen {
		t.Fatalf("expected shared OpenCorp entity to be indexed, got %+v", g.Entities)
	}
}

func seedSharedForPurge(t *testing.T, ws *testWorkspace) (docID, srcID, chatID string) {
	t.Helper()
	mustCreateNote(t, ws.notes, "", "ClientA", "# ClientA\n\nCompany: RubyVendor GmbH\n")
	mustCreateNote(t, ws.notes, "ClientA", "Specs", "# Specs\n\nSystem: RubyCore-4\n")
	doc, err := ws.docs.Ingest(context.Background(), "garnet-invoice.txt", []byte("Invoice from GarnetEnergy AG\nTotal: 500 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	src, err := ws.sources.Add("pearl-brief.md", sources.Uploaded, "Uploaded", strings.NewReader("# PearlBrief\n\nCompany: PearlWorks LLC\n"))
	if err != nil {
		t.Fatal(err)
	}
	c, err := ws.chats.Create("OpalProject discussion")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ws.chats.Append(c.ID, chats.Message{Role: "user", Content: "Decision: Ship **OpalEngine-2** today.", Time: time.Now().UTC()}); err != nil {
		t.Fatal(err)
	}
	return doc.ID, src.ID, c.ID
}

func flipAllToLocalAndPurge(t *testing.T, ws *testWorkspace, docID, srcID, chatID string) {
	t.Helper()
	if _, err := ws.notes.SetScope("ClientA", "local"); err != nil {
		t.Fatal(err)
	}
	if err := ws.syncer.PurgeNote("ClientA"); err != nil {
		t.Fatal(err)
	}
	if _, err := ws.docs.SetScope(docID, "local", "chat-9"); err != nil {
		t.Fatal(err)
	}
	if err := ws.syncer.PurgeDocument(docID); err != nil {
		t.Fatal(err)
	}
	if _, err := ws.sources.SetScope(srcID, "local", "chat-9"); err != nil {
		t.Fatal(err)
	}
	if err := ws.syncer.PurgeSourceItem(srcID); err != nil {
		t.Fatal(err)
	}
	if _, err := ws.chats.SetMessageScope(chatID, 0, "local"); err != nil {
		t.Fatal(err)
	}
	if err := ws.syncer.SyncChat(chatID); err != nil {
		t.Fatal(err)
	}
}

func TestTransitionToLocalOrDeletePurgesImmediatelyAndScrubsOrphans(t *testing.T) {
	ws := newTestWorkspace(t)
	docID, srcID, chatID := seedSharedForPurge(t, ws)
	if _, err := ws.syncer.Sync(context.Background()); err != nil {
		t.Fatal(err)
	}
	for _, term := range []string{"RubyVendor", "RubyCore-4", "GarnetEnergy", "PearlWorks", "OpalEngine-2"} {
		if hits, err := ws.store.QueryContext(term, "", 5); err != nil || len(hits) == 0 {
			t.Fatalf("expected %q to be indexed before scope change, got hits=%+v err=%v", term, hits, err)
		}
	}
	flipAllToLocalAndPurge(t, ws, docID, srcID, chatID)
	assertNoLeak(t, ws, []string{"RubyVendor", "RubyCore-4", "GarnetEnergy", "PearlWorks", "OpalEngine-2", "ClientA", "Specs"})

	g, err := ws.store.Graph("", "")
	if err != nil || len(g.Entities) != 0 || len(g.Edges) != 0 {
		t.Fatalf("expected all orphan entities and edges purged, got %+v err=%v", g, err)
	}
}

func assertNoLeak(t *testing.T, ws *testWorkspace, forbidden []string) {
	t.Helper()
	exp, err := ws.store.Export()
	if err != nil {
		t.Fatal(err)
	}
	rawDB, err := os.ReadFile(ws.dbPath)
	if err != nil {
		t.Fatal(err)
	}
	lowDB := strings.ToLower(string(rawDB))
	for _, secret := range forbidden {
		assertSecretAbsent(t, ws, exp, lowDB, secret)
	}
}

func assertSecretAbsent(t *testing.T, ws *testWorkspace, exp ExportPayload, lowDB, secret string) {
	t.Helper()
	low := strings.ToLower(secret)
	for _, e := range exp.Entities {
		if strings.Contains(strings.ToLower(e.Name+" "+e.Summary), low) {
			t.Fatalf("secret %q leaked into entity %+v", secret, e)
		}
	}
	for _, s := range exp.Sources {
		if strings.Contains(strings.ToLower(s.SourceID+" "+s.SourceLabel+" "+s.Excerpt), low) {
			t.Fatalf("secret %q leaked into source %+v", secret, s)
		}
	}
	if hits, err := ws.store.QueryContext(secret, "", 5); err != nil || len(hits) > 0 {
		t.Fatalf("secret %q leaked into QueryContext: %+v err=%v", secret, hits, err)
	}
	if strings.Contains(lowDB, low) {
		t.Fatalf("secret %q remained in raw knowledge.db bytes on disk", secret)
	}
}
