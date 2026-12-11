// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"testing"
)

func seedLikeEscapeStore(t *testing.T) (*Store, string, string) {
	t.Helper()
	st, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })

	docA, err := st.Ingest(context.Background(), "pct.txt", []byte("Total: 100.00 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	senderA := "100% Energy GmbH"
	tagsA := []string{"tax_2025"}
	if _, err := st.UpdateFields(docA.ID, FieldPatch{Sender: &senderA, Tags: tagsA, HasTags: true}, "user"); err != nil {
		t.Fatal(err)
	}
	valA := 100.0
	if err := st.saveFields(docA.ID, "invoice", senderA, []FieldValue{
		{Key: "amount", Kind: "amount", Value: "100.00 EUR", ValueNum: &valA, Currency: "EUR", Grounded: true},
	}); err != nil {
		t.Fatal(err)
	}
	if err := st.SaveLineItems(docA.ID, []LineItem{
		{LineNo: 1, Service: "100%_compute", Region: "eu_west", CostType: "tax_2025", Amount: 50, Currency: "EUR"},
	}); err != nil {
		t.Fatal(err)
	}

	docB, err := st.Ingest(context.Background(), "num.txt", []byte("Total: 250.00 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	senderB := "1000 Energy GmbH"
	tagsB := []string{"tax-2025"}
	if _, err := st.UpdateFields(docB.ID, FieldPatch{Sender: &senderB, Tags: tagsB, HasTags: true}, "user"); err != nil {
		t.Fatal(err)
	}
	valB := 250.0
	if err := st.saveFields(docB.ID, "invoice", senderB, []FieldValue{
		{Key: "amount", Kind: "amount", Value: "250.00 EUR", ValueNum: &valB, Currency: "EUR", Grounded: true},
	}); err != nil {
		t.Fatal(err)
	}
	if err := st.SaveLineItems(docB.ID, []LineItem{
		{LineNo: 1, Service: "1000-compute", Region: "eu-west", CostType: "tax-2025", Amount: 75, Currency: "EUR"},
	}); err != nil {
		t.Fatal(err)
	}
	return st, docA.ID, docB.ID
}

func TestFieldAndQueryLikeWildcardsEscaped(t *testing.T) {
	st, docA, _ := seedLikeEscapeStore(t)

	rows, err := st.QueryFields(FieldQuery{Sender: "100%"})
	if err != nil {
		t.Fatalf("QueryFields(100%%): %v", err)
	}
	if len(rows) != 1 || rows[0].DocID != docA {
		t.Fatalf("QueryFields(100%%) = %+v, want only doc %s", rows, docA)
	}

	agg, err := st.AggregateField(FieldQuery{Sender: "100%", FieldKey: "amount"})
	if err != nil {
		t.Fatalf("AggregateField(100%%): %v", err)
	}
	if agg.Count != 1 || agg.Sum != 100.0 {
		t.Fatalf("AggregateField(100%%) = %+v, want count=1 sum=100", agg)
	}

	plans := []struct {
		name string
		plan QueryPlan
	}{
		{"doc sender 100%", QueryPlan{Mode: "list", Table: "documents", Filters: QueryFilter{Sender: "100%"}}},
		{"doc tag tax_2025", QueryPlan{Mode: "list", Table: "documents", Filters: QueryFilter{Tag: "tax_2025"}}},
		{"line item service 100%_", QueryPlan{Mode: "list", Table: "line_items", Filters: QueryFilter{Service: "100%_"}}},
		{"line item region eu_west", QueryPlan{Mode: "list", Table: "line_items", Filters: QueryFilter{Region: "eu_west"}}},
		{"line item cost_type tax_2025", QueryPlan{Mode: "list", Table: "line_items", Filters: QueryFilter{CostType: "tax_2025"}}},
	}
	for _, tc := range plans {
		res, err := st.ExecuteQueryPlan(tc.plan, nil)
		if err != nil {
			t.Fatalf("%s: ExecuteQueryPlan: %v", tc.name, err)
		}
		if len(res.Rows) != 1 || res.Rows[0].DocID != docA {
			t.Errorf("%s: got %d rows (%+v), want only doc %s", tc.name, len(res.Rows), res.Rows, docA)
		}
	}
}
