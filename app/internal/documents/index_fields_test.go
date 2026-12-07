// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"bytes"
	"context"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

func TestUnifiedSearchIndexAndImmediatePurgeOnDelete(t *testing.T) {
	dir := t.TempDir()
	st, err := Open(filepath.Join(dir, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	ixPath := filepath.Join(dir, "index.db")
	ix, err := index.Open(ixPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ix.Close() })
	st.Index = ix

	token := "glasbruchdeckung9941"
	p1 := parseclient.Page{N: 1, Text: "Allianz Hausratversicherung\nFrom: Allianz\nDate: 2025-01-10\n"}
	p2 := parseclient.Page{N: 2, Text: "Besondere Bedingungen: Die " + token + " gilt bis 5000 EUR.\n"}
	doc, err := st.Ingest(context.Background(), "policy.pdf", []byte("%PDF-1.4\n"), &fakeParser{
		res: &parseclient.Result{Kind: "pdf", Pages: []parseclient.Page{p1, p2}},
	})
	if err != nil {
		t.Fatal(err)
	}

	hits, err := ix.Search(token, index.Options{Limit: 5})
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 1 || hits[0].Kind != index.KindDocument || hits[0].Src != doc.ID || hits[0].Page != 2 || hits[0].Loc != "Page 2" {
		t.Fatalf("unexpected document search hit: %+v", hits)
	}

	if err := st.Delete(doc.ID); err != nil {
		t.Fatal(err)
	}
	hitsAfter, err := ix.Search(token, index.Options{Limit: 5})
	if err != nil || len(hitsAfter) != 0 {
		t.Fatalf("expected 0 hits after delete, got %+v err=%v", hitsAfter, err)
	}
	rawDB, err := os.ReadFile(ixPath)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(rawDB, []byte(token)) {
		t.Fatalf("deleted document text %q still present in index.db after immediate purge", token)
	}
}

func TestSQLFieldQueriesAndAggregations(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()

	for _, tc := range [][2]string{
		{"jan.txt", "Invoice\nFrom: Stadtwerke\nDate: 2025-01-15\nTotal: 112,40 EUR\nDue by: 2025-01-31\n"},
		{"feb.txt", "Invoice\nFrom: Stadtwerke\nDate: 2025-02-15\nTotal: 128,60 EUR\nDue by: 2025-02-28\n"},
		{"other.txt", "Invoice\nFrom: Telekom\nDate: 2025-02-20\nTotal: 49,95 EUR\n"},
	} {
		if _, err := st.Ingest(ctx, tc[0], []byte(tc[1]), nil); err != nil {
			t.Fatal(err)
		}
	}
	q := FieldQuery{
		DocType: "Invoice", Sender: "Stadtwerke", FieldKey: "amount",
		DateFrom: "2025-01-01", DateTo: "2025-12-31", GroundedOnly: true,
	}
	rows, err := st.QueryFields(q)
	if err != nil || len(rows) != 2 {
		t.Fatalf("expected 2 grounded Stadtwerke amount rows, got %d (%v)", len(rows), err)
	}
	agg, err := st.AggregateField(q)
	if err != nil {
		t.Fatal(err)
	}
	if agg.Count != 2 || math.Abs(agg.Sum-241.00) > 1e-6 || agg.Currency != "EUR" {
		t.Fatalf("unexpected exact SQL aggregate: %+v", agg)
	}
	if math.Abs(agg.Min-112.40) > 1e-6 || math.Abs(agg.Max-128.60) > 1e-6 {
		t.Fatalf("unexpected min/max aggregate: %+v", agg)
	}
}

func TestLineItemsAndCascadeDelete(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	d1, err := st.Ingest(ctx, "jan.txt", []byte("Invoice\nFrom: CloudCo\nDate: 2025-01-15\nTotal: 112,40 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	d2, err := st.Ingest(ctx, "feb.txt", []byte("Invoice\nFrom: CloudCo\nDate: 2025-02-15\nTotal: 128,60 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	qty := 720.0
	err = st.SaveLineItems(d1.ID, []LineItem{
		{Service: "EC2", Region: "eu-central-1", CostType: "Compute", Quantity: &qty, Unit: "Hrs", Amount: 84.20, Currency: "EUR", Page: 1},
		{Service: "S3", Region: "eu-central-1", CostType: "Storage", Amount: 28.20, Currency: "EUR", Page: 2},
	})
	if err != nil {
		t.Fatal(err)
	}
	items, err := st.LineItems(d1.ID)
	if err != nil || len(items) != 2 || items[0].Service != "EC2" {
		t.Fatalf("unexpected line items: %+v err=%v", items, err)
	}
	if err := st.Delete(d1.ID); err != nil {
		t.Fatal(err)
	}
	if remFields, _ := st.Fields(d1.ID); len(remFields) != 0 {
		t.Fatalf("expected cascade delete on document_fields, got %d", len(remFields))
	}
	if remLines, _ := st.LineItems(d1.ID); len(remLines) != 0 {
		t.Fatalf("expected cascade delete on document_line_items, got %d", len(remLines))
	}
	if remOther, _ := st.Fields(d2.ID); len(remOther) == 0 {
		t.Fatal("deleting d1 should not affect d2 fields")
	}
}

func TestPriorFilingSuggestsTypeForKnownSender(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	first, err := st.Ingest(ctx, "bill.txt", []byte("Invoice\nFrom: Stadtwerke Nord\nDate: 2025-01-10\nTotal: 80.00 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.File(first.ID, "user"); err != nil {
		t.Fatal(err)
	}
	if got := st.SuggestDocTypeForSender("Stadtwerke Nord"); got != "Invoice" {
		t.Fatalf("expected Invoice suggestion, got %q", got)
	}
	// A minimal notice from the same sender with no "invoice" keywords picks up the prior type.
	second, err := st.Ingest(ctx, "notice.txt", []byte("Mitteilung\nFrom: Stadtwerke Nord\nDate: 2025-02-10\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if second.DocType != "Invoice" {
		t.Fatalf("expected prior filing suggestion Invoice, got %q", second.DocType)
	}
}
