// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"image"
	"image/color"
	"image/gif"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/index"
)

type stubExtractor struct {
	resp ExtractResponse
}

func (s *stubExtractor) Extract(_ context.Context, _ ExtractRequest) (ExtractResponse, error) {
	return s.resp, nil
}

func TestStructuredJSONMigrationAndPersistence(t *testing.T) {
	root := t.TempDir()
	// Seed an older documents.db missing the structured_json column
	dbPath := filepath.Join(root, ".tona", "documents.db")
	st, err := Open(root)
	if err != nil {
		t.Fatal(err)
	}
	_ = st.Close()

	rawDB, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := rawDB.Exec(`ALTER TABLE documents DROP COLUMN structured_json; PRAGMA user_version = 0;`); err != nil {
		t.Fatal(err)
	}
	_ = rawDB.Close()

	// Re-open must idempotently migrate structured_json back in
	reopened, err := Open(root)
	if err != nil {
		t.Fatalf("migration on reopen failed: %v", err)
	}
	defer reopened.Close()

	doc, err := reopened.Ingest(context.Background(), "cfg.json", []byte(`{"tariff_name":"GreenFlex","meter_number":"M-99812"}`), nil)
	if err != nil {
		t.Fatal(err)
	}
	got, err := reopened.Get(doc.ID)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(got.StructuredJSON), `"meter_number":"M-99812"`) {
		t.Fatalf("expected persisted structured_json, got %q", string(got.StructuredJSON))
	}
}

func TestModelExtractorStructuredJSONAndFTSSearch(t *testing.T) {
	st := mustOpen(t)
	ix, err := index.Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer ix.Close()
	st.Index = ix

	parsed, err := parseExtractJSON(`{
		"doc_type": "Invoice",
		"title": "Power Bill March 2026",
		"tags": ["utility"],
		"fields": {"sender": "Nordic Power", "date": "2026-03-14", "amount": "148.50", "currency": "EUR"},
		"structured": {
			"billing_period": "2026-03",
			"meter_readings": {"meter_number": "MTR-77410", "kwh": 312},
			"vat_breakdown": [{"rate": "19%", "tax_amount": "23.71"}]
		}
	}`)
	if err != nil {
		t.Fatal(err)
	}
	st.Extractor = &stubExtractor{resp: parsed}

	raw := []byte("Power Bill March 2026\nFrom: Nordic Power\nDate: 2026-03-14\nTotal: 148.50 EUR\n")
	doc, err := st.Ingest(context.Background(), "power-march.txt", raw, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(doc.StructuredJSON), "MTR-77410") || !strings.Contains(string(doc.StructuredJSON), "vat_breakdown") {
		t.Fatalf("expected flexible structured_json stored: %q", string(doc.StructuredJSON))
	}

	// Verify SQLite FTS5 search matches nested structured_json fields not present in raw page text
	hits, err := ix.Search("MTR-77410", index.Options{Kinds: []string{index.KindDocument}, Limit: 5})
	if err != nil || len(hits) != 1 || hits[0].Src != doc.ID {
		t.Fatalf("FTS search did not find nested structured_json token: err=%v hits=%+v", err, hits)
	}

	// Verify AI context formatter and ExecuteQueryPlan include structured_json
	ctxText := FormatDocumentContext(doc)
	if !strings.Contains(ctxText, "Structured details:") || !strings.Contains(ctxText, "MTR-77410") {
		t.Fatalf("FormatDocumentContext missing structured details:\n%s", ctxText)
	}
	qRes, err := st.ExecuteQueryPlan(QueryPlan{Mode: "list", Table: "documents", Filters: QueryFilter{DocType: "Invoice"}}, nil)
	if err != nil || len(qRes.Rows) != 1 || !strings.Contains(string(qRes.Rows[0].StructuredJSON), "MTR-77410") {
		t.Fatalf("ExecuteQueryPlan row missing structured_json: err=%v rows=%+v", err, qRes.Rows)
	}
}

func TestDeterministicStructuredJSONForXRechnungAndEML(t *testing.T) {
	st := mustOpen(t)

	cii := `<?xml version="1.0"?><rsm:CrossIndustryInvoice xmlns:rsm="urn:un:unece:uncefact:data:standard:CrossIndustryInvoice:100" xmlns:ram="urn:un:unece:uncefact:data:standard:ReusableAggregateBusinessInformationEntity:100" xmlns:udt="urn:un:unece:uncefact:data:standard:UnqualifiedDataType:100"><rsm:ExchangedDocument><ram:ID>XR-88</ram:ID><ram:IssueDateTime><udt:DateTimeString format="102">20260402</udt:DateTimeString></ram:IssueDateTime></rsm:ExchangedDocument><rsm:SupplyChainTradeTransaction><ram:ApplicableHeaderTradeAgreement><ram:SellerTradeParty><ram:Name>Grid AG</ram:Name></ram:SellerTradeParty><ram:BuyerTradeParty><ram:Name>Demo Co</ram:Name></ram:BuyerTradeParty></ram:ApplicableHeaderTradeAgreement><ram:ApplicableHeaderTradeSettlement><ram:InvoiceCurrencyCode>EUR</ram:InvoiceCurrencyCode><ram:ApplicableTradeTax><ram:CalculatedAmount>19.00</ram:CalculatedAmount><ram:BasisAmount>100.00</ram:BasisAmount><ram:RateApplicablePercent>19</ram:RateApplicablePercent></ram:ApplicableTradeTax><ram:SpecifiedTradeSettlementHeaderMonetarySummation><ram:TaxBasisTotalAmount>100.00</ram:TaxBasisTotalAmount><ram:TaxTotalAmount>19.00</ram:TaxTotalAmount><ram:DuePayableAmount>119.00</ram:DuePayableAmount></ram:SpecifiedTradeSettlementHeaderMonetarySummation></ram:ApplicableHeaderTradeSettlement></rsm:SupplyChainTradeTransaction></rsm:CrossIndustryInvoice>`
	xmlDoc, err := st.Ingest(context.Background(), "xr.xml", []byte(cii), nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(xmlDoc.StructuredJSON), `"vat_breakdown"`) || !strings.Contains(string(xmlDoc.StructuredJSON), `"buyer":"Demo Co"`) {
		t.Fatalf("expected XRechnung VAT breakdown & buyer in structured_json: %q", string(xmlDoc.StructuredJSON))
	}

	emlDoc, err := st.Ingest(context.Background(), "note.eml", []byte("From: Alice <a@example.com>\r\nTo: Bob <b@example.com>\r\nSubject: Q2 Plan\r\nDate: Wed, 01 Apr 2026 10:00:00 +0000\r\n\r\nSee details."), nil)
	if err != nil || !strings.Contains(string(emlDoc.StructuredJSON), `"format":"eml"`) {
		t.Fatalf("expected EML structured_json: err=%v sj=%q", err, string(emlDoc.StructuredJSON))
	}
}

func TestDeterministicStructuredJSONForTabularAndGIF(t *testing.T) {
	st := mustOpen(t)

	csvDoc, err := st.Ingest(context.Background(), "cloud.csv", []byte("Service,Region,Amount,Currency\nCompute,eu-central,45.00,EUR\n"), nil)
	if err != nil || !strings.Contains(string(csvDoc.StructuredJSON), `"line_item_count":1`) {
		t.Fatalf("expected tabular structured_json: err=%v sj=%q", err, string(csvDoc.StructuredJSON))
	}

	pal := color.Palette{color.RGBA{255, 255, 255, 255}, color.RGBA{0, 0, 0, 255}}
	anim := &gif.GIF{Config: image.Config{Width: 8, Height: 8, ColorModel: pal}}
	for i := 0; i < 6; i++ {
		anim.Image = append(anim.Image, image.NewPaletted(image.Rect(0, 0, 8, 8), pal))
		anim.Delay = append(anim.Delay, 20)
	}
	var gbuf bytes.Buffer
	if err := gif.EncodeAll(&gbuf, anim); err != nil {
		t.Fatal(err)
	}
	gifDoc, err := st.Ingest(context.Background(), "clip.gif", gbuf.Bytes(), nil)
	if err != nil || !strings.Contains(string(gifDoc.StructuredJSON), `"frame_count":6`) || !strings.Contains(string(gifDoc.StructuredJSON), `"sampled_frames":4`) {
		t.Fatalf("expected animated GIF structured_json: err=%v sj=%q", err, string(gifDoc.StructuredJSON))
	}
}

func TestNormalizeStructuredJSONCapAndValidation(t *testing.T) {
	if got := NormalizeStructuredJSON(json.RawMessage(`[]`)); got != nil {
		t.Fatalf("non-object JSON must be rejected: %q", string(got))
	}
	if got := NormalizeStructuredJSON(json.RawMessage(`{}`)); got != nil {
		t.Fatalf("empty object must normalize to nil: %q", string(got))
	}
	big := map[string]any{
		"a_small": "keep-me",
		"z_huge":  strings.Repeat("x", MaxStructuredJSONBytes+4096),
	}
	raw, _ := json.Marshal(big)
	norm := NormalizeStructuredJSON(raw)
	if len(norm) == 0 || len(norm) > MaxStructuredJSONBytes || !strings.Contains(string(norm), "keep-me") {
		t.Fatalf("expected bounded valid JSON preserving small keys, got len=%d: %q", len(norm), string(norm))
	}
}
