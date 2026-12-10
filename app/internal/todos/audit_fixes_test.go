// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package todos

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

func openAuditTodoStores(t *testing.T) (*Store, *notes.Store, *documents.Store) {
	t.Helper()
	dir := t.TempDir()
	st, err := Open(filepath.Join(dir, "todos.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	ns, err := notes.Open(filepath.Join(dir, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ns.Close() })
	ds, err := documents.Open(filepath.Join(dir, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ds.Close() })
	st.SetSources(ns, ds)
	return st, ns, ds
}

func TestDirectGetAndToggleAcrossTodoSources(t *testing.T) {
	st, ns, _ := openAuditTodoStores(t)

	manual, err := st.Create(CreateInput{Title: "Buy milk"})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := st.Get(manual.ID); err != nil || got.Title != "Buy milk" {
		t.Fatalf("Get manual = %+v err=%v", got, err)
	}
	if toggled, err := st.Toggle(manual.ID); err != nil || !toggled.Done {
		t.Fatalf("Toggle manual = %+v err=%v", toggled, err)
	}

	if _, err := ns.Create("", "tasks", "- [ ] Call tax office\n"); err != nil {
		t.Fatal(err)
	}
	listResp, err := st.List("all", "")
	if err != nil {
		t.Fatal(err)
	}
	var noteID string
	for _, td := range listResp.Todos {
		if td.SourceKind == SourceNote {
			noteID = td.ID
		}
	}
	if noteID == "" {
		t.Fatal("expected note todo in list")
	}
	if toggledN, err := st.Toggle(noteID); err != nil || !toggledN.Done {
		t.Fatalf("Toggle note todo = %+v err=%v", toggledN, err)
	}
}

func TestDirectGetDocumentTodo(t *testing.T) {
	st, _, ds := openAuditTodoStores(t)
	doc, err := ds.Ingest(context.Background(), "bill.txt", []byte("Invoice due by 2027-02-01 Total: 50.00 EUR"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if gotD, err := st.Get("doc:" + doc.ID); err != nil || gotD.SourceRef != doc.ID {
		t.Fatalf("Get doc todo = %+v err=%v", gotD, err)
	}
}

func TestReconcileEntitySetEmitsTombstones(t *testing.T) {
	st, _, _ := openAuditTodoStores(t)
	if _, err := st.ReconcileEntitySet("document", map[string]string{"d1": "fp1", "d2": "fp2"}); err != nil {
		t.Fatal(err)
	}
	cur, err := st.SyncCursor()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.ReconcileEntitySet("document", map[string]string{"d1": "fp1"}); err != nil {
		t.Fatal(err)
	}
	liveRevs, deletedIDs, err := st.EntitiesSince("document", cur)
	if err != nil {
		t.Fatal(err)
	}
	if len(liveRevs) != 0 || len(deletedIDs) != 1 || deletedIDs[0] != "d2" {
		t.Fatalf("EntitiesSince = live=%v deleted=%v; want deleted=[d2]", liveRevs, deletedIDs)
	}
}
