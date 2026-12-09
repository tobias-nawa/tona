// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

type captureDeadlineSink struct {
	details string
	title   string
}

func (c *captureDeadlineSink) SyncDocumentDeadline(_, title, details string, _ time.Time) error {
	c.title = title
	c.details = details
	return nil
}

func TestParseAmountEuropeanUSPlainAndCurrencyFormats(t *testing.T) {
	cases := []struct {
		in    string
		canon string
		num   float64
	}{
		{"2.450,00", "2450.00", 2450.00},
		{"2.450,00 EUR", "2450.00", 2450.00},
		{"EUR 2.450,00", "2450.00", 2450.00},
		{"1.234.567,89", "1234567.89", 1234567.89},
		{"1.234.567,89 €", "1234567.89", 1234567.89},
		{"2.450", "2450.00", 2450.00},
		{"2.450 EUR", "2450.00", 2450.00},
		{"1.234.567", "1234567.00", 1234567.00},
		{"1,250.50", "1250.50", 1250.50},
		{"$1,250.50", "1250.50", 1250.50},
		{"1,234,567.89 USD", "1234567.89", 1234567.89},
		{"148.50", "148.50", 148.50},
		{"148,50", "148.50", 148.50},
		{"640", "640.00", 640.00},
		{"640 EUR", "640.00", 640.00},
		{"2.450,-", "2450.00", 2450.00},
		{"0.450", "0.45", 0.45},
	}
	for _, tc := range cases {
		canon, num, ok := ParseAmount(tc.in)
		if !ok || canon != tc.canon || math.Abs(num-tc.num) > 1e-6 {
			t.Errorf("ParseAmount(%q) = (%q, %v, %v), want (%q, %v, true)", tc.in, canon, num, ok, tc.canon, tc.num)
		}
	}
	for _, bad := range []string{"14.03.2025", "1.2,3,4", "1,23.45", "1.23,45", "12.", ".50"} {
		if canon, num, ok := ParseAmount(bad); ok {
			t.Errorf("ParseAmount(%q) unexpectedly succeeded: (%q, %v)", bad, canon, num)
		}
	}
}

func TestProposeAndIngestGermanThousandsAmountAndDeadline(t *testing.T) {
	cases := []struct {
		name    string
		text    string
		wantAmt string
		wantCur string
	}{
		{
			name:    "german total with thousands dot after subtotal",
			text:    "Rechnung\nZwischensumme: 2.058,82 EUR\nMwSt 19%: 391,18 EUR\nGESAMTBETRAG: 2.450,00 EUR\nZahlbar bis: 30.05.2026\n",
			wantAmt: "2450.00",
			wantCur: "EUR",
		},
		{
			name:    "million european format",
			text:    "Rechnung\nEndbetrag: 1.234.567,89 €\n",
			wantAmt: "1234567.89",
			wantCur: "EUR",
		},
		{
			name:    "german thousands without decimals",
			text:    "Rechnung\nGesamtbetrag: 2.450 EUR\n",
			wantAmt: "2450.00",
			wantCur: "EUR",
		},
		{
			name:    "us comma thousands with dollar prefix",
			text:    "Invoice\nTotal: $1,250.50\nDue by: 2026-06-15\n",
			wantAmt: "1250.50",
			wantCur: "USD",
		},
		{
			name:    "plain integer with currency",
			text:    "Invoice\nAmount: 640 EUR\n",
			wantAmt: "640.00",
			wantCur: "EUR",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			prop := proposeFields("invoice.pdf", parseclient.PagesFromPlainText(tc.text))
			if prop.amount != tc.wantAmt || prop.currency != tc.wantCur {
				t.Fatalf("proposeFields amount = (%q, %q), want (%q, %q)", prop.amount, prop.currency, tc.wantAmt, tc.wantCur)
			}
		})
	}

	// End-to-end ingest verifies German 2.450,00 EUR grounds cleanly and propagates to deadline reminders.
	st := mustOpen(t)
	sink := &captureDeadlineSink{}
	st.DeadlinesSink = sink
	invoice := "Rechnung Nr. RE-2026-100\nAbsender: Musterbau GmbH\nDatum: 15.05.2026\nGESAMTBETRAG: 2.450,00 EUR\nZahlbar bis: 30.05.2026\n"
	doc, err := st.Ingest(context.Background(), "rechnung.txt", []byte(invoice), nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc.Amount != "2450.00" || doc.Currency != "EUR" {
		t.Fatalf("ingested amount = (%q, %q), want (2450.00, EUR)", doc.Amount, doc.Currency)
	}
	if !strings.Contains(sink.title, "2450.00 EUR") {
		t.Fatalf("deadline reminder title missing normalized amount: %q", sink.title)
	}
}

func TestParseExtractJSONNormalizesGermanAndUSAmounts(t *testing.T) {
	raw := `{"doc_type":"Invoice","title":"Musterbau Rechnung","fields":{"amount":"2.450,00 EUR","monthly_amount":"1,250.50 USD","currency":"EUR"}}`
	resp, err := parseExtractJSON(raw)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Fields["amount"] != "2450.00" {
		t.Fatalf("amount = %q, want 2450.00", resp.Fields["amount"])
	}
	if resp.Fields["monthly_amount"] != "1250.50" {
		t.Fatalf("monthly_amount = %q, want 1250.50", resp.Fields["monthly_amount"])
	}
}
