// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package documents

import (
	"context"
	"database/sql"
	"path/filepath"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

type blockingPDFRenderer struct {
	started chan struct{}
	exited  chan struct{}
}

func (b *blockingPDFRenderer) Parse(_ context.Context, kind parseclient.Kind, _ []byte) (*parseclient.Result, error) {
	return &parseclient.Result{
		Kind:      string(kind),
		PageCount: 1,
		Pages:     []parseclient.Page{{N: 1, Text: "Sample PDF page"}},
	}, nil
}

func (b *blockingPDFRenderer) RenderPDFPage(ctx context.Context, _ []byte, _ int, _ int) (*parseclient.RenderedPage, error) {
	close(b.started)
	defer close(b.exited)
	<-ctx.Done()
	return nil, ctx.Err()
}

func TestPDFRenderPoolDrainsOnStoreClose(t *testing.T) {
	st, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	rend := &blockingPDFRenderer{started: make(chan struct{}), exited: make(chan struct{})}
	doc, err := st.Ingest(context.Background(), "sample.pdf", []byte("%PDF-1.4\n%%EOF\n"), rend)
	if err != nil {
		t.Fatal(err)
	}

	reqCtx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		_, rErr := st.RenderPDFPage(reqCtx, doc.ID, 1, PreviewMaxDim, rend)
		done <- rErr
	}()

	select {
	case <-rend.started:
	case <-time.After(3 * time.Second):
		t.Fatal("render goroutine did not start")
	}

	// Cancel caller context first so background goroutine stays alive until Store.Close drains it.
	cancel()
	if err := <-done; err == nil {
		t.Fatal("expected canceled error from caller ctx")
	}

	// Store.Close must cancel closeCtx and wait until the background render exits cleanly.
	if err := st.Close(); err != nil {
		t.Fatalf("Store.Close: %v", err)
	}
	select {
	case <-rend.exited:
	default:
		t.Fatal("Store.Close returned before background PDF render goroutine drained")
	}
}

func mustIngestWithDeadline(t *testing.T, st *Store, name, body, deadline string) Document {
	t.Helper()
	d, err := st.Ingest(context.Background(), name, []byte(body), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.UpdateFields(d.ID, FieldPatch{Deadline: &deadline}, "user"); err != nil {
		t.Fatal(err)
	}
	return d
}

func assertV2SideTableAndIndexes(t *testing.T, st *Store, docID string) string {
	t.Helper()
	var mainPages, sidePages string
	if err := st.db.QueryRow(`SELECT pages_json FROM documents WHERE id = ?`, docID).Scan(&mainPages); err != nil {
		t.Fatal(err)
	}
	if mainPages != "[]" {
		t.Fatalf("documents.pages_json = %q, want '[]' (payload must live in document_pages)", mainPages)
	}
	if err := st.db.QueryRow(`SELECT pages_json FROM document_pages WHERE doc_id = ?`, docID).Scan(&sidePages); err != nil || sidePages == "[]" {
		t.Fatalf("document_pages.pages_json = %q (err=%v)", sidePages, err)
	}
	for _, idx := range []string{"idx_documents_deadline", "idx_documents_near_dup", "idx_documents_owned_local"} {
		var name string
		if err := st.db.QueryRow(`SELECT name FROM sqlite_master WHERE type = 'index' AND name = ?`, idx).Scan(&name); err != nil {
			t.Errorf("missing index %s: %v", idx, err)
		}
	}
	return sidePages
}

func TestSchemaV2SideTableMigrationIndexesAndDirectDeadlinesSQL(t *testing.T) {
	root := t.TempDir()
	st, err := Open(root)
	if err != nil {
		t.Fatal(err)
	}
	d1 := mustIngestWithDeadline(t, st, "bill.txt", "Invoice due by 2026-12-20 total 100 EUR", "2026-12-20")
	dLocal := mustIngestWithDeadline(t, st, "private.txt", "Private due by 2026-12-15", "2026-12-15")
	if _, err := st.SetScope(dLocal.ID, ScopeLocal, "chat-1"); err != nil {
		t.Fatal(err)
	}

	sidePages := assertV2SideTableAndIndexes(t, st, d1.ID)

	items, err := st.Deadlines(time.Date(2026, 12, 10, 0, 0, 0, 0, time.UTC))
	if err != nil || len(items) != 1 || items[0].DocID != d1.ID || items[0].Date != "2026-12-20" {
		t.Fatalf("Deadlines = (%+v, %v); want only %s", items, err, d1.ID)
	}
	_ = st.Close()

	// Simulate v1->v2 upgrade from an older database with inline pages_json.
	dbPath := filepath.Join(root, ".tona", "documents.db")
	raw, err := sql.Open("sqlite", buildSQLiteDSN(dbPath))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := raw.Exec(`UPDATE documents SET pages_json = ? WHERE id = ?; DROP TABLE document_pages; PRAGMA user_version = 1;`, sidePages, d1.ID); err != nil {
		t.Fatal(err)
	}
	_ = raw.Close()

	reopened, err := Open(root)
	if err != nil {
		t.Fatalf("reopen v1->v2 migration: %v", err)
	}
	defer reopened.Close()
	got, err := reopened.Get(d1.ID)
	if err != nil || len(got.Pages) == 0 {
		t.Fatalf("migrated Get(%s) = (%+v, %v); want migrated pages", d1.ID, got, err)
	}
}
