// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

func TestParseDateGermanAndEnglish(t *testing.T) {
	cases := map[string]string{
		"2025-03-14":         "2025-03-14",
		"14.03.2025":         "2025-03-14",
		"1.4.25":             "2025-04-01",
		"14. M\u00e4rz 2025": "2025-03-14",
		"14. Maerz 2025":     "2025-03-14",
		"14. M\u00e4r. 2025": "2025-03-14",
		"3. Oktober 2025":    "2025-10-03",
		"24. Dez. 2025":      "2025-12-24",
		"March 14, 2025":     "2025-03-14",
		"14 March 2025":      "2025-03-14",
		"14 Mar 2025":        "2025-03-14",
	}
	for in, want := range cases {
		got, ok := ParseDate(in)
		if !ok || got != want {
			t.Errorf("ParseDate(%q) = (%q, %v), want (%q, true)", in, got, ok, want)
		}
	}
	for _, bad := range []string{"", "2025-02-30", "32.01.2025", "next week", "14. Foo 2025"} {
		if got, ok := ParseDate(bad); ok {
			t.Errorf("ParseDate(%q) accepted as %q", bad, got)
		}
	}
}

func TestParseAmountGermanAndEnglish(t *testing.T) {
	cases := []struct {
		in    string
		canon string
		num   float64
	}{
		{"148,50", "148.50", 148.50},
		{"148.50", "148.50", 148.50},
		{"1.234,56", "1234.56", 1234.56},
		{"1,234.56", "1234.56", 1234.56},
		{"1 234,56 EUR", "1234.56", 1234.56},
		{"€148,50", "148.50", 148.50},
		{"$1,234.56", "1234.56", 1234.56},
		{"148,-", "148.00", 148.00},
		{"1.200,--", "1200.00", 1200.00},
		{"-42,10 EUR", "-42.10", -42.10},
	}
	for _, tc := range cases {
		canon, num, ok := ParseAmount(tc.in)
		if !ok || canon != tc.canon || math.Abs(num-tc.num) > 1e-6 {
			t.Errorf("ParseAmount(%q) = (%q, %v, %v), want (%q, %v, true)", tc.in, canon, num, ok, tc.canon, tc.num)
		}
	}
	for _, bad := range []string{"", "EUR", "twelve", "148,50x"} {
		if _, _, ok := ParseAmount(bad); ok {
			t.Errorf("ParseAmount(%q) unexpectedly succeeded", bad)
		}
	}
}

func TestGroundFieldsWithPageAndWordSpan(t *testing.T) {
	p1 := parseclient.PagesFromPlainText(
		"Stadtwerke M\u00fcnchen GmbH\nRechnungsnummer: RE-2025-441\nKundennummer: KD-9981\nDatum: 14. M\u00e4rz 2025\nGesamtbetrag: 1.234,56 €\n",
	)[0]
	p2 := parseclient.PagesFromPlainText("Bitte \u00fcberweisen Sie den Betrag zahlbar bis 31.03.2025 auf unser Konto.\n")[0]
	p2.N = 2
	pages := []parseclient.Page{p1, p2}

	raw := map[string]string{
		"sender":          "Stadtwerke M\u00fcnchen GmbH",
		"date":            "2025-03-14",
		"amount":          "1234.56",
		"currency":        "EUR",
		"invoice_number":  "RE-2025-441",
		"due_date":        "2025-03-31",
		"customer_number": "KD-9981",
	}
	fields, uncert := GroundFields("Invoice", DefaultSchemas(), raw, pages, "model")
	if len(uncert) != 0 {
		t.Fatalf("expected zero uncertain fields, got %v", uncert)
	}
	byKey := map[string]FieldValue{}
	for _, f := range fields {
		byKey[f.Key] = f
		if !f.Grounded || f.NeedsReview || f.WordSpan == nil || f.WordSpan.End <= f.WordSpan.Start {
			t.Errorf("field %s not grounded cleanly: %+v", f.Key, f)
		}
	}
	if byKey["date"].Page != 1 || byKey["date"].DateISO != "2025-03-14" {
		t.Errorf("date provenance wrong: %+v", byKey["date"])
	}
	if byKey["due_date"].Page != 2 || byKey["due_date"].DateISO != "2025-03-31" {
		t.Errorf("due_date should ground on page 2: %+v", byKey["due_date"])
	}
	if byKey["amount"].ValueNum == nil || math.Abs(*byKey["amount"].ValueNum-1234.56) > 1e-6 {
		t.Errorf("amount value_num wrong: %+v", byKey["amount"])
	}
}

func TestGroundTaxEnumAndContract(t *testing.T) {
	taxPages := parseclient.PagesFromPlainText(
		"Finanzamt Berlin\nEinkommensteuerbescheid 2024\nErstattung: 612,40 EUR\nEinspruchsfrist: 15.05.2025\n",
	)
	rawTax := map[string]string{
		"office":             "Finanzamt Berlin",
		"tax_year":           "2024",
		"refund_or_payment":  "refund",
		"amount":             "612.40",
		"currency":           "EUR",
		"objection_deadline": "2025-05-15",
	}
	fields, uncert := GroundFields("Tax", DefaultSchemas(), rawTax, taxPages, "model")
	if len(uncert) != 0 || len(fields) != 6 {
		t.Fatalf("tax grounding failed: fields=%+v uncert=%v", fields, uncert)
	}
	for _, f := range fields {
		if !f.Grounded || f.Page != 1 {
			t.Errorf("tax field %s not grounded on page 1: %+v", f.Key, f)
		}
	}
}

type fakeExtractor struct {
	resp ExtractResponse
	err  error
	got  ExtractRequest
}

func (f *fakeExtractor) Extract(_ context.Context, req ExtractRequest) (ExtractResponse, error) {
	f.got = req
	return f.resp, f.err
}

func TestUngroundedFieldsFlaggedAndNeverAutoFiled(t *testing.T) {
	st := mustOpen(t)
	if _, err := st.UpdateSettings(Settings{AutoFileWhenSure: true}); err != nil {
		t.Fatal(err)
	}
	st.Extractor = &fakeExtractor{resp: ExtractResponse{
		DocType: "Invoice",
		Title:   "March Invoice",
		Fields: map[string]string{
			"sender":         "Stadtwerke",
			"date":           "2025-03-14",
			"amount":         "999.99", // hallucinated, page says 148,50
			"currency":       "EUR",
			"invoice_number": "FAKE-999", // hallucinated, not on page
		},
	}}
	orig := []byte("Rechnung\nStadtwerke\nDatum: 14.03.2025\nGesamtbetrag: 148,50 EUR\n")
	doc, err := st.Ingest(context.Background(), "invoice.txt", orig, nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc.State != StateNeedsYou {
		t.Fatalf("ungrounded document must never auto-file, got state=%q", doc.State)
	}
	byKey := map[string]FieldValue{}
	for _, f := range doc.Fields {
		byKey[f.Key] = f
	}
	if !byKey["sender"].Grounded || !byKey["date"].Grounded {
		t.Fatalf("real fields should be grounded: %+v", byKey)
	}
	if byKey["amount"].Grounded || !byKey["amount"].NeedsReview {
		t.Fatalf("hallucinated amount must be flagged ungrounded/needs_review: %+v", byKey["amount"])
	}
	if byKey["invoice_number"].Grounded || !byKey["invoice_number"].NeedsReview {
		t.Fatalf("hallucinated invoice_number must be flagged ungrounded/needs_review: %+v", byKey["invoice_number"])
	}
	uncert := strings.Join(doc.Uncertain, ",")
	if !strings.Contains(uncert, "amount") || !strings.Contains(uncert, "invoice_number") {
		t.Fatalf("expected amount and invoice_number in uncertain, got %v", doc.Uncertain)
	}
}

func TestModelExtractorStructuredRequestAndFallback(t *testing.T) {
	var sentBody string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		sentBody = string(b)
		w.Header().Set("Content-Type", "application/json")
		reply := "```json\n{\"doc_type\":\"Invoice\",\"title\":\"Power Bill\",\"tags\":[\"invoice\"],\"fields\":{\"sender\":\"Stadtwerke\",\"date\":\"2025-03-14\",\"amount\":\"148.50\",\"currency\":\"EUR\",\"invoice_number\":\"RE-42\",\"due_date\":\"2025-03-31\",\"customer_number\":null}}\n```"
		resp, _ := json.Marshal(map[string]any{
			"choices": []map[string]any{{"message": map[string]any{"role": "assistant", "content": reply}}},
		})
		_, _ = w.Write(resp)
	}))
	defer srv.Close()

	cli, err := engine.New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	st := mustOpen(t)
	st.Extractor = &ModelExtractor{Client: cli}
	orig := []byte("Rechnung RE-42\nStadtwerke\n14. M\u00e4rz 2025\nSumme: 148,50 EUR\nZahlbar bis 31.03.2025\n")
	doc, err := st.Ingest(context.Background(), "power.txt", orig, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(sentBody, `"response_format":{"type":"json_schema"`) {
		t.Fatalf("expected response_format json_schema in engine request: %s", sentBody)
	}
	if doc.DocType != "Invoice" || doc.Sender != "Stadtwerke" || doc.Amount != "148.50" || len(doc.Uncertain) != 0 {
		t.Fatalf("unexpected extracted doc: %+v", doc)
	}

	// Verify graceful fallback to heuristics when extractor fails (e.g. engine stopped).
	st.Extractor = &fakeExtractor{err: errors.New("engine offline")}
	doc2, err := st.Ingest(context.Background(), "fallback.txt", []byte("Invoice\nFrom: Acme\nDate: 2025-04-01\nTotal: 55.00 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc2.State != StateNeedsYou || doc2.Sender != "Acme" || doc2.Amount != "55.00" {
		t.Fatalf("heuristic fallback failed: %+v", doc2)
	}
}

func TestUserEditableSchemasPersistence(t *testing.T) {
	st := mustOpen(t)
	defs, err := st.Schemas()
	if err != nil || len(defs) != 5 {
		t.Fatalf("expected 5 default schemas, got %d (%v)", len(defs), err)
	}
	custom := append(defs, TypeSchema{
		DocType: "Insurance",
		Fields: []FieldSpec{
			{Key: "insurer", Label: "Insurer", Kind: KindText, Required: true},
			{Key: "policy_number", Label: "Policy number", Kind: KindText},
			{Key: "annual_amount", Label: "Annual amount", Kind: KindAmount},
		},
	})
	saved, err := st.UpdateSchemas(custom)
	if err != nil || len(saved) != 6 {
		t.Fatalf("UpdateSchemas failed: len=%d err=%v", len(saved), err)
	}
	reloaded, err := st.Schemas()
	if err != nil || len(reloaded) != 6 || SchemaFor(reloaded, "insurance").DocType != "Insurance" {
		t.Fatalf("reloaded schemas wrong: %+v err=%v", reloaded, err)
	}
	if _, err := st.UpdateSchemas([]TypeSchema{{DocType: "Bad", Fields: []FieldSpec{{Key: "Bad Key", Kind: KindText}}}}); err == nil {
		t.Fatal("expected invalid field key to be rejected")
	}
}
