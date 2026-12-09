// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package knowledge

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

type testWorkspace struct {
	dir     string
	dbPath  string
	notes   *notes.Store
	docs    *documents.Store
	chats   *chats.Store
	sources *sources.Store
	store   *Store
	syncer  *Syncer
}

func newTestWorkspace(t *testing.T) *testWorkspace {
	t.Helper()
	dir := t.TempDir()
	n, err := notes.Open(filepath.Join(dir, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = n.Close() })
	d, err := documents.Open(filepath.Join(dir, "documents"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = d.Close() })
	c, err := chats.Open(filepath.Join(dir, "chats"))
	if err != nil {
		t.Fatal(err)
	}
	src, err := sources.Open(filepath.Join(dir, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	dbPath := filepath.Join(dir, ".tona", "knowledge.db")
	ks, err := Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ks.Close() })
	return &testWorkspace{
		dir: dir, dbPath: dbPath, notes: n, docs: d, chats: c, sources: src,
		store: ks, syncer: NewSyncer(ks, n, d, c, src),
	}
}

func mustCreateNote(t *testing.T, st *notes.Store, parent, name, body string) {
	t.Helper()
	if _, err := st.Create(parent, name, body); err != nil {
		t.Fatalf("create note %s/%s: %v", parent, name, err)
	}
}

func seedFullWorkspace(t *testing.T, ws *testWorkspace) {
	t.Helper()
	ctx := context.Background()
	mustCreateNote(t, ws.notes, "", "Customers", "# Customers\n\nActive customer directory.\n")
	mustCreateNote(t, ws.notes, "Customers", "Sonnenberg Metallbau",
		"# Sonnenberg Metallbau\n\nContact: Frau Huber\nSystem: Helios-9\nDecision: Keep PDFs local\n\nSee [Maintenance](../Maintenance.md) and [[Helios-9]].\n")
	mustCreateNote(t, ws.notes, "", "Maintenance", "# Maintenance\n\nSemi-annual service for Helios-9.\n")
	if _, err := ws.docs.Ingest(ctx, "sonnenberg-invoice.txt", []byte(
		"Invoice from Sonnenberg Metallbau\nDate: 2026-03-14\nTotal: 2450.00 EUR\nContact: Frau Huber\n",
	), nil); err != nil {
		t.Fatal(err)
	}
	chat, err := ws.chats.Create("Helios-9 telemetry review")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ws.chats.Append(chat.ID, chats.Message{
		Role:    "user",
		Content: "Check Helios-9 telemetry port and **Sonnenberg Metallbau** service schedule.",
		Time:    time.Now().UTC(),
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := ws.sources.Add("customer-memo.wav", sources.Uploaded, "Uploaded", strings.NewReader("RIFF....WAVE")); err != nil {
		t.Fatal(err)
	}
}

func TestSyncExtractsAcrossAllWorkspaceSourcesAndPersists(t *testing.T) {
	ws := newTestWorkspace(t)
	ctx := context.Background()
	seedFullWorkspace(t, ws)

	st1, err := ws.syncer.Sync(ctx)
	if err != nil || st1.Indexed < 4 {
		t.Fatalf("expected >=4 indexed items, got %+v err=%v", st1, err)
	}
	st2, err := ws.syncer.Sync(ctx)
	if err != nil || st2.Indexed != 0 || st2.Purged != 0 {
		t.Fatalf("expected incremental no-op sync, got %+v err=%v", st2, err)
	}
	g, err := ws.store.Graph("", "")
	if err != nil || len(g.Entities) < 4 || len(g.Edges) < 2 {
		t.Fatalf("expected rich graph, got %+v err=%v", g, err)
	}
	if _, err := os.Stat(ws.dbPath); err != nil {
		t.Fatalf("knowledge.db missing at %s: %v", ws.dbPath, err)
	}
	verifySonnenbergDetailAndPin(t, ws)
}

func verifySonnenbergDetailAndPin(t *testing.T, ws *testWorkspace) {
	t.Helper()
	detail, err := ws.store.EntityByID("ent:sonnenberg-metallbau")
	if err != nil {
		t.Fatalf("lookup sonnenberg: %v", err)
	}
	if detail.Entity.Kind != KindOrg || len(detail.Sources) < 2 || len(detail.Connections) == 0 {
		t.Fatalf("unexpected sonnenberg detail: %+v", detail)
	}
	pinned, err := ws.store.TogglePin(detail.Entity.ID)
	if err != nil || !pinned.Pinned {
		t.Fatalf("toggle pin failed: %+v err=%v", pinned, err)
	}
	if _, err := ws.syncer.Rebuild(context.Background()); err != nil {
		t.Fatal(err)
	}
	afterRebuild, err := ws.store.EntityByID(detail.Entity.ID)
	if err != nil || !afterRebuild.Entity.Pinned {
		t.Fatalf("expected pin to survive rebuild: %+v err=%v", afterRebuild.Entity, err)
	}
}

func TestResetExportAndQueryContext(t *testing.T) {
	ws := newTestWorkspace(t)
	ctx := context.Background()
	mustCreateNote(t, ws.notes, "", "Atlas Pipeline",
		"# Atlas Pipeline\n\nDecision: Run nightly indexing\nCompany: Nordwerk GmbH\n\nProcesses local invoices on workstation GPU.\n")
	if _, err := ws.syncer.Sync(ctx); err != nil {
		t.Fatal(err)
	}
	verifyQueryAndAsk(t, ws)
	verifyExportAndReset(t, ws)
}

func verifyQueryAndAsk(t *testing.T, ws *testWorkspace) {
	t.Helper()
	ctx := context.Background()
	if hits, err := ws.store.QueryContext("Nordwerk nightly", "", 5); err != nil || len(hits) == 0 {
		t.Fatalf("expected grounded hits, got %+v err=%v", hits, err)
	}
	if blk, err := ws.syncer.QueryContextBlock(ctx, "Nordwerk", 3); err != nil || !strings.Contains(blk, "Nordwerk") {
		t.Fatalf("expected context block with Nordwerk, got %q err=%v", blk, err)
	}
	ans, err := ws.store.Ask(ctx, nil, "What was decided about Atlas Pipeline?", "ent:atlas-pipeline")
	if err != nil || ans.Mode != "grounded" || !strings.Contains(ans.Answer, "Atlas Pipeline") || len(ans.Sources) == 0 {
		t.Fatalf("unexpected grounded ask response: %+v err=%v", ans, err)
	}
	ansEng, err := ws.store.Ask(ctx, fakeCompleter{reply: "Atlas Pipeline runs nightly indexing [Atlas Pipeline]."}, "What does Atlas Pipeline do?", "")
	if err != nil || ansEng.Mode != "engine" || !strings.Contains(ansEng.Answer, "nightly indexing") {
		t.Fatalf("unexpected engine ask response: %+v err=%v", ansEng, err)
	}
}

func verifyExportAndReset(t *testing.T, ws *testWorkspace) {
	t.Helper()
	ctx := context.Background()
	if exp, err := ws.store.Export(); err != nil || len(exp.Entities) == 0 || len(exp.Sources) == 0 {
		t.Fatalf("unexpected export: %+v err=%v", exp, err)
	}
	if _, err := ws.syncer.Reset(ctx, false); err != nil {
		t.Fatal(err)
	}
	if g, err := ws.store.Graph("", ""); err != nil || len(g.Entities) != 0 || len(g.Edges) != 0 {
		t.Fatalf("expected empty graph after reset, got %+v err=%v", g, err)
	}
	if _, err := ws.syncer.Reset(ctx, true); err != nil {
		t.Fatal(err)
	}
	if g, err := ws.store.Graph("", ""); err != nil || len(g.Entities) == 0 {
		t.Fatalf("expected rebuilt graph after reset(rebuild=true), got %+v err=%v", g, err)
	}
}

type fakeCompleter struct{ reply string }

func (f fakeCompleter) Complete(_ context.Context, _ []engine.Message) (string, error) {
	return f.reply, nil
}
