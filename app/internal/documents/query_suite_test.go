// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"fmt"
	"math"
	"path/filepath"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

type testIdxSearch struct{ ix *index.Index }

func (t testIdxSearch) SearchDocuments(query string, limit int) ([]TextHit, error) {
	hits, err := t.ix.Search(query, index.Options{Kinds: []string{index.KindDocument}, Limit: limit})
	if err != nil {
		return nil, err
	}
	out := make([]TextHit, len(hits))
	for i, h := range hits {
		out[i] = TextHit{DocID: h.Src, Title: h.Title, Page: h.Page, Snippet: h.Snippet}
	}
	return out, nil
}

type qaCase struct {
	name      string
	plan      QueryPlan
	wantSum   float64
	wantCount int
	wantCur   string
	wantGrps  int
	checkSum  bool
	checkMin  float64
	checkMax  float64
	hasMinMax bool
}

// TestFiftyExactDocumentQuestions verifies 50 exact SQL and search questions over a sample household + cloud archive (#281).
func TestFiftyExactDocumentQuestions(t *testing.T) {
	st, ix := seedFiftyQuestionArchive(t)
	searcher := testIdxSearch{ix}
	cases := buildFiftyQACases()
	if len(cases) != 50 {
		t.Fatalf("expected exactly 50 QA cases, got %d", len(cases))
	}
	for i, tc := range cases {
		res, err := st.ExecuteQueryPlan(tc.plan, searcher)
		if err != nil {
			t.Fatalf("Q%02d (%s): ExecuteQueryPlan failed: %v", i+1, tc.name, err)
		}
		assertQACase(t, i+1, tc, res)
	}
}

func assertQACase(t *testing.T, num int, tc qaCase, res QueryResult) {
	t.Helper()
	if tc.plan.Mode == "search" {
		if len(res.Citations) < tc.wantCount {
			t.Errorf("Q%02d (%s): got %d search citations, want >= %d", num, tc.name, len(res.Citations), tc.wantCount)
		}
		return
	}
	if tc.wantGrps > 0 && len(res.Groups) != tc.wantGrps {
		t.Errorf("Q%02d (%s): got %d groups, want %d (%+v)", num, tc.name, len(res.Groups), tc.wantGrps, res.Groups)
		return
	}
	if len(res.Groups) == 0 {
		if tc.wantCount != 0 {
			t.Errorf("Q%02d (%s): empty groups, want count %d", num, tc.name, tc.wantCount)
		}
		return
	}
	if tc.wantGrps == 1 {
		assertGroupMetrics(t, num, tc, res.Groups[0])
	}
	if len(res.Citations) == 0 && tc.wantCount > 0 {
		t.Errorf("Q%02d (%s): missing clickable citations", num, tc.name)
	}
}

func assertGroupMetrics(t *testing.T, num int, tc qaCase, g QueryGroup) {
	t.Helper()
	if tc.wantCount > 0 && g.Count != tc.wantCount {
		t.Errorf("Q%02d (%s): count=%d, want %d", num, tc.name, g.Count, tc.wantCount)
	}
	if tc.checkSum && math.Abs(g.Sum-tc.wantSum) > 1e-6 {
		t.Errorf("Q%02d (%s): sum=%.2f, want %.2f", num, tc.name, g.Sum, tc.wantSum)
	}
	if tc.wantCur != "" && g.Currency != tc.wantCur {
		t.Errorf("Q%02d (%s): currency=%q, want %q", num, tc.name, g.Currency, tc.wantCur)
	}
	if tc.hasMinMax && (math.Abs(g.Min-tc.checkMin) > 1e-6 || math.Abs(g.Max-tc.checkMax) > 1e-6) {
		t.Errorf("Q%02d (%s): min/max=(%.2f, %.2f), want (%.2f, %.2f)", num, tc.name, g.Min, g.Max, tc.checkMin, tc.checkMax)
	}
}

func seedFiftyQuestionArchive(t *testing.T) (*Store, *index.Index) {
	t.Helper()
	dir := t.TempDir()
	st, err := Open(filepath.Join(dir, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	ix, err := index.Open(filepath.Join(dir, "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ix.Close() })
	st.Index = ix

	seedElectricityAndContracts(t, st)
	seedCloudAndPolicies(t, st)
	return st, ix
}

func seedElectricityAndContracts(t *testing.T, st *Store) {
	t.Helper()
	ctx := context.Background()
	// 12 monthly electricity bills for 2025: 100.00, 110.00, ..., 210.00 EUR -> sum = 1860.00 EUR.
	for m := 1; m <= 12; m++ {
		amt := float64(90 + m*10)
		txt := fmt.Sprintf("Electricity Invoice 2025-%02d\nFrom: Stadtwerke\nDate: 2025-%02d-15\nTotal: %.2f EUR\n", m, m, amt)
		doc, err := st.Ingest(ctx, fmt.Sprintf("elec-%02d.txt", m), []byte(txt), nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := st.UpdateFields(doc.ID, FieldPatch{Tags: []string{"invoice", "electricity"}, HasTags: true}, "user"); err != nil {
			t.Fatal(err)
		}
	}
	// 2 EUR subscriptions (15.00 + 25.00 = 40.00 EUR) + 1 USD subscription (20.00 USD) to test currency isolation.
	subs := []struct {
		name, sender, amt, cur string
	}{
		{"fiber.txt", "Telekom Fiber", "25.00", "EUR"},
		{"gym.txt", "City Gym", "15.00", "EUR"},
		{"cloud-sub.txt", "DevTools Inc", "20.00", "USD"},
	}
	for _, s := range subs {
		txt := fmt.Sprintf("Contract Subscription\nFrom: %s\nDate: 2025-01-01\nTotal: %s %s\n", s.sender, s.amt, s.cur)
		if _, err := st.Ingest(ctx, s.name, []byte(txt), nil); err != nil {
			t.Fatal(err)
		}
	}
	// 2 tax assessments (500.00 + 300.00 = 800.00 EUR).
	for i, amt := range []string{"500.00", "300.00"} {
		txt := fmt.Sprintf("Tax Assessment 202%d\nFrom: Finanzamt\nDate: 202%d-05-01\nTotal: %s EUR\n", 4+i, 4+i, amt)
		if _, err := st.Ingest(ctx, fmt.Sprintf("tax-%d.txt", i), []byte(txt), nil); err != nil {
			t.Fatal(err)
		}
	}
}

func seedCloudAndPolicies(t *testing.T, st *Store) {
	t.Helper()
	ctx := context.Background()
	// 4 monthly cloud bills (Q1 + April 2025) in USD: EC2=100+m*10 (eu-central-1), S3=20+m*5 (us-east-1), RDS=50 (eu-central-1).
	for m := 1; m <= 4; m++ {
		ec2 := float64(100 + m*10)
		s3 := float64(20 + m*5)
		rds := 50.0
		csv := fmt.Sprintf(
			"bill/BillingPeriodStartDate,lineItem/ProductCode,product/region,lineItem/LineItemType,lineItem/UnblendedCost,lineItem/CurrencyCode\n"+
				"2025-%02d-01,EC2,eu-central-1,Compute,%.2f,USD\n"+
				"2025-%02d-01,S3,us-east-1,Storage,%.2f,USD\n"+
				"2025-%02d-01,RDS,eu-central-1,Database,%.2f,USD\n",
			m, ec2, m, s3, m, rds,
		)
		if _, err := st.Ingest(ctx, fmt.Sprintf("aws-2025-%02d.csv", m), []byte(csv), nil); err != nil {
			t.Fatal(err)
		}
	}
	// 2 policy/letter docs with specific searchable clauses on page 2.
	for _, p := range [][2]string{
		{"insurance.pdf", "Glass breakage coverage up to 5000 EUR applies to all windows."},
		{"lease.pdf", "Solar panel balcony installation requires written landlord consent."},
	} {
		_, err := st.Ingest(ctx, p[0], []byte("%PDF-1.4\n"), &fakeParser{
			res: &parseclient.Result{
				Kind: "pdf",
				Pages: []parseclient.Page{
					{N: 1, Text: "Policy Header\nFrom: Allianz\nDate: 2025-01-05\n"},
					{N: 2, Text: p[1]},
				},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
	}
}

func buildFiftyQACases() []qaCase {
	c := []qaCase{
		// 1-10: Electricity bills (EUR): Jan..Dec = 100..210, sum 1860, Q1=330, Q2=420, Q3=510, Q4=600.
		{name: "elec_2025_sum", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Tag: "electricity", DateFrom: "2025-01-01", DateTo: "2025-12-31"}}, wantGrps: 1, wantCount: 12, wantSum: 1860, wantCur: "EUR", checkSum: true},
		{name: "elec_q1_sum", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Tag: "electricity", DateFrom: "2025-01-01", DateTo: "2025-03-31"}}, wantGrps: 1, wantCount: 3, wantSum: 330, checkSum: true},
		{name: "elec_q2_sum", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Tag: "electricity", DateFrom: "2025-04-01", DateTo: "2025-06-30"}}, wantGrps: 1, wantCount: 3, wantSum: 420, checkSum: true},
		{name: "elec_q3_sum", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Tag: "electricity", DateFrom: "2025-07-01", DateTo: "2025-09-30"}}, wantGrps: 1, wantCount: 3, wantSum: 510, checkSum: true},
		{name: "elec_q4_sum", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Tag: "electricity", DateFrom: "2025-10-01", DateTo: "2025-12-31"}}, wantGrps: 1, wantCount: 3, wantSum: 600, checkSum: true},
		{name: "elec_h1_sum", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Tag: "electricity", DateFrom: "2025-01-01", DateTo: "2025-06-30"}}, wantGrps: 1, wantCount: 6, wantSum: 750, checkSum: true},
		{name: "elec_h2_sum", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Tag: "electricity", DateFrom: "2025-07-01", DateTo: "2025-12-31"}}, wantGrps: 1, wantCount: 6, wantSum: 1110, checkSum: true},
		{name: "elec_min_max", plan: QueryPlan{Table: "fields", Metric: "max", Filters: QueryFilter{Tag: "electricity"}}, wantGrps: 1, wantCount: 12, hasMinMax: true, checkMin: 100, checkMax: 210},
		{name: "elec_by_month", plan: QueryPlan{Table: "fields", Metric: "sum", GroupBy: "month", Filters: QueryFilter{Tag: "electricity"}}, wantGrps: 12},
		{name: "elec_by_sender", plan: QueryPlan{Table: "fields", Metric: "sum", GroupBy: "sender", Filters: QueryFilter{Sender: "Stadtwerke"}}, wantGrps: 1, wantCount: 12, wantSum: 1860, checkSum: true},
		// 11-22: Monthly single-month electricity checks (Jan..Dec).
		{name: "elec_jan", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Sender: "Stadtwerke", DateFrom: "2025-01-01", DateTo: "2025-01-31"}}, wantGrps: 1, wantCount: 1, wantSum: 100, checkSum: true},
		{name: "elec_feb", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Sender: "Stadtwerke", DateFrom: "2025-02-01", DateTo: "2025-02-28"}}, wantGrps: 1, wantCount: 1, wantSum: 110, checkSum: true},
		{name: "elec_mar", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Sender: "Stadtwerke", DateFrom: "2025-03-01", DateTo: "2025-03-31"}}, wantGrps: 1, wantCount: 1, wantSum: 120, checkSum: true},
		{name: "elec_apr", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Sender: "Stadtwerke", DateFrom: "2025-04-01", DateTo: "2025-04-30"}}, wantGrps: 1, wantCount: 1, wantSum: 130, checkSum: true},
		{name: "elec_may", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Sender: "Stadtwerke", DateFrom: "2025-05-01", DateTo: "2025-05-31"}}, wantGrps: 1, wantCount: 1, wantSum: 140, checkSum: true},
		{name: "elec_jun", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Sender: "Stadtwerke", DateFrom: "2025-06-01", DateTo: "2025-06-30"}}, wantGrps: 1, wantCount: 1, wantSum: 150, checkSum: true},
		{name: "elec_jul", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Sender: "Stadtwerke", DateFrom: "2025-07-01", DateTo: "2025-07-31"}}, wantGrps: 1, wantCount: 1, wantSum: 160, checkSum: true},
		{name: "elec_aug", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Sender: "Stadtwerke", DateFrom: "2025-08-01", DateTo: "2025-08-31"}}, wantGrps: 1, wantCount: 1, wantSum: 170, checkSum: true},
		{name: "elec_sep", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Sender: "Stadtwerke", DateFrom: "2025-09-01", DateTo: "2025-09-30"}}, wantGrps: 1, wantCount: 1, wantSum: 180, checkSum: true},
		{name: "elec_oct", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Sender: "Stadtwerke", DateFrom: "2025-10-01", DateTo: "2025-10-31"}}, wantGrps: 1, wantCount: 1, wantSum: 190, checkSum: true},
		{name: "elec_nov", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Sender: "Stadtwerke", DateFrom: "2025-11-01", DateTo: "2025-11-30"}}, wantGrps: 1, wantCount: 1, wantSum: 200, checkSum: true},
		{name: "elec_dec", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{Sender: "Stadtwerke", DateFrom: "2025-12-01", DateTo: "2025-12-31"}}, wantGrps: 1, wantCount: 1, wantSum: 210, checkSum: true},
		// 23-30: Contracts/subscriptions (EUR + USD separated!) & Tax notices.
		{name: "subs_currency_split", plan: QueryPlan{Table: "fields", Field: "monthly_amount", Metric: "sum", Filters: QueryFilter{DocType: "Contract"}}, wantGrps: 2},
		{name: "sub_fiber", plan: QueryPlan{Table: "fields", Field: "monthly_amount", Metric: "sum", Filters: QueryFilter{DocType: "Contract", Sender: "Telekom"}}, wantGrps: 1, wantCount: 1, wantSum: 25, wantCur: "EUR", checkSum: true},
		{name: "sub_gym", plan: QueryPlan{Table: "fields", Field: "monthly_amount", Metric: "sum", Filters: QueryFilter{DocType: "Contract", Sender: "City Gym"}}, wantGrps: 1, wantCount: 1, wantSum: 15, wantCur: "EUR", checkSum: true},
		{name: "sub_devtools", plan: QueryPlan{Table: "fields", Field: "monthly_amount", Metric: "sum", Filters: QueryFilter{DocType: "Contract", Sender: "DevTools"}}, wantGrps: 1, wantCount: 1, wantSum: 20, wantCur: "USD", checkSum: true},
		{name: "subs_by_sender", plan: QueryPlan{Table: "fields", Field: "monthly_amount", Metric: "sum", GroupBy: "sender", Filters: QueryFilter{DocType: "Contract"}}, wantGrps: 3},
		{name: "tax_all_sum", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{DocType: "Tax"}}, wantGrps: 1, wantCount: 2, wantSum: 800, wantCur: "EUR", checkSum: true},
		{name: "tax_2024", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{DocType: "Tax", DateFrom: "2024-01-01", DateTo: "2024-12-31"}}, wantGrps: 1, wantCount: 1, wantSum: 500, checkSum: true},
		{name: "tax_2025", plan: QueryPlan{Table: "fields", Metric: "sum", Filters: QueryFilter{DocType: "Tax", DateFrom: "2025-01-01", DateTo: "2025-12-31"}}, wantGrps: 1, wantCount: 1, wantSum: 300, checkSum: true},
		// 31-44: Cloud line items (EC2: 110+120+130+140=500, S3: 25+30+35+40=130, RDS: 50*4=200; total=830 USD).
		{name: "cloud_total", plan: QueryPlan{Table: "line_items", Metric: "sum"}, wantGrps: 1, wantCount: 12, wantSum: 830, wantCur: "USD", checkSum: true},
		{name: "cloud_ec2_total", plan: QueryPlan{Table: "line_items", Metric: "sum", Filters: QueryFilter{Service: "EC2"}}, wantGrps: 1, wantCount: 4, wantSum: 500, wantCur: "USD", checkSum: true},
		{name: "cloud_s3_total", plan: QueryPlan{Table: "line_items", Metric: "sum", Filters: QueryFilter{Service: "S3"}}, wantGrps: 1, wantCount: 4, wantSum: 130, wantCur: "USD", checkSum: true},
		{name: "cloud_rds_total", plan: QueryPlan{Table: "line_items", Metric: "sum", Filters: QueryFilter{Service: "RDS"}}, wantGrps: 1, wantCount: 4, wantSum: 200, wantCur: "USD", checkSum: true},
		{name: "cloud_eu_central", plan: QueryPlan{Table: "line_items", Metric: "sum", Filters: QueryFilter{Region: "eu-central-1"}}, wantGrps: 1, wantCount: 8, wantSum: 700, checkSum: true},
		{name: "cloud_us_east", plan: QueryPlan{Table: "line_items", Metric: "sum", Filters: QueryFilter{Region: "us-east-1"}}, wantGrps: 1, wantCount: 4, wantSum: 130, checkSum: true},
		{name: "cloud_compute", plan: QueryPlan{Table: "line_items", Metric: "sum", Filters: QueryFilter{CostType: "Compute"}}, wantGrps: 1, wantCount: 4, wantSum: 500, checkSum: true},
		{name: "cloud_storage", plan: QueryPlan{Table: "line_items", Metric: "sum", Filters: QueryFilter{CostType: "Storage"}}, wantGrps: 1, wantCount: 4, wantSum: 130, checkSum: true},
		{name: "cloud_database", plan: QueryPlan{Table: "line_items", Metric: "sum", Filters: QueryFilter{CostType: "Database"}}, wantGrps: 1, wantCount: 4, wantSum: 200, checkSum: true},
		{name: "cloud_by_service", plan: QueryPlan{Table: "line_items", Metric: "sum", GroupBy: "service"}, wantGrps: 3},
		{name: "cloud_by_region", plan: QueryPlan{Table: "line_items", Metric: "sum", GroupBy: "region"}, wantGrps: 2},
		{name: "cloud_by_month", plan: QueryPlan{Table: "line_items", Metric: "sum", GroupBy: "month"}, wantGrps: 4},
		{name: "cloud_ec2_q1", plan: QueryPlan{Table: "line_items", Metric: "sum", Filters: QueryFilter{Service: "EC2", DateFrom: "2025-01-01", DateTo: "2025-03-31"}}, wantGrps: 1, wantCount: 3, wantSum: 360, checkSum: true},
		{name: "cloud_ec2_min_max", plan: QueryPlan{Table: "line_items", Metric: "min", Filters: QueryFilter{Service: "EC2"}}, wantGrps: 1, wantCount: 4, hasMinMax: true, checkMin: 110, checkMax: 140},
		// 45-50: Document listings, counts, and FTS5 text citation lookups.
		{name: "docs_count_tax", plan: QueryPlan{Table: "documents", Metric: "count", Filters: QueryFilter{DocType: "Tax"}}, wantGrps: 1, wantCount: 2},
		{name: "docs_count_contracts", plan: QueryPlan{Table: "documents", Metric: "count", GroupBy: "sender", Filters: QueryFilter{DocType: "Contract"}}, wantGrps: 3},
		{name: "docs_by_year", plan: QueryPlan{Table: "documents", Metric: "count", GroupBy: "year", Filters: QueryFilter{DocType: "Tax"}}, wantGrps: 2},
		{name: "docs_list_aws", plan: QueryPlan{Mode: "list", Table: "documents", Metric: "list", Filters: QueryFilter{Sender: "AWS"}}, wantGrps: 1, wantCount: 4, wantSum: 830, checkSum: true},
		{name: "search_glass_breakage", plan: QueryPlan{Mode: "search", Table: "documents", Filters: QueryFilter{Text: "glass breakage"}}, wantCount: 1},
		{name: "search_solar_balcony", plan: QueryPlan{Mode: "search", Table: "documents", Filters: QueryFilter{Text: "solar panel balcony"}}, wantCount: 1},
	}
	return c
}
