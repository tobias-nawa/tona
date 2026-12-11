// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"testing"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

func TestCleanExtractedValue(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"**Acme Robotics GmbH**", "Acme Robotics GmbH"},
		{"__Acme Robotics GmbH__", "Acme Robotics GmbH"},
		{"*Acme Robotics GmbH*", "Acme Robotics GmbH"},
		{"_Acme Robotics GmbH_", "Acme Robotics GmbH"},
		{"***Acme Robotics GmbH***", "Acme Robotics GmbH"},
		{"**EUR**", "EUR"},
		{"**2026-12-20**", "2026-12-20"},
		{"`INV-42`", "INV-42"},
		{"**`INV-42`**", "INV-42"},
		{"From **Acme** GmbH", "From Acme GmbH"},
		{"*A* *B*", "A B"},
		{"AT&T", "AT&T"},
		{"A*B", "A*B"},
		{"A*B*C", "A*B*C"},
		{"2 * 3 * 4", "2 * 3 * 4"},
		{"****1234****", "****1234****"},
		{"x**2 + y**2", "x**2 + y**2"},
		{"Card ****5678**** ending", "Card ****5678**** ending"},
		{"foo_bar", "foo_bar"},
		{"foo_bar_baz", "foo_bar_baz"},
		{"R&D (EU)", "R&D (EU)"},
		{"", ""},
	}
	for _, tc := range cases {
		if got := cleanExtractedValue(tc.in); got != tc.want {
			t.Errorf("cleanExtractedValue(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestParseExtractJSONStripsMarkdownMarkers(t *testing.T) {
	raw := `{
		"doc_type": "**Invoice**",
		"title": "**Acme Robotics Invoice**",
		"summary": "Monthly **service** invoice for ` + "`INV-42`" + `.",
		"tags": ["**robotics**", "` + "`q4`" + `"],
		"fields": {
			"sender": "**Acme Robotics GmbH**",
			"date": "**2026-12-01**",
			"due_date": "**2026-12-20**",
			"amount": "**1.234,56**",
			"currency": "**EUR**",
			"invoice_number": "` + "`INV-42`" + `",
			"subject": "From **Acme** GmbH (foo_bar / A*B)"
		}
	}`
	resp, err := parseExtractJSON(raw)
	if err != nil {
		t.Fatalf("parseExtractJSON: %v", err)
	}
	if resp.DocType != "Invoice" {
		t.Errorf("DocType = %q, want Invoice", resp.DocType)
	}
	if resp.Title != "Acme Robotics Invoice" {
		t.Errorf("Title = %q, want Acme Robotics Invoice", resp.Title)
	}
	wantFields := map[string]string{
		"sender":         "Acme Robotics GmbH",
		"date":           "2026-12-01",
		"due_date":       "2026-12-20",
		"amount":         "1234.56",
		"currency":       "EUR",
		"invoice_number": "INV-42",
		"subject":        "From Acme GmbH (foo_bar / A*B)",
	}
	for k, want := range wantFields {
		if got := resp.Fields[k]; got != want {
			t.Errorf("Fields[%q] = %q, want %q", k, got, want)
		}
	}
	if resp.Summary != "Monthly service invoice for INV-42." {
		t.Errorf("Summary = %q", resp.Summary)
	}
}

func TestProposeAndGroundMarkdownWrappedPageText(t *testing.T) {
	text := "# **Invoice INV-42**\n" +
		"From: **Acme Robotics GmbH**\n" +
		"Invoice No.: `INV-42`\n" +
		"Date: **2026-12-01**\n" +
		"Due date: **2026-12-20**\n" +
		"Total: **149.50** **EUR**\n"
	pages := parseclient.PagesFromPlainText(text)
	prop := proposeFields("invoice.md", pages)
	if prop.title != "Invoice INV-42" {
		t.Errorf("prop.title = %q, want Invoice INV-42", prop.title)
	}
	if prop.sender != "Acme Robotics GmbH" {
		t.Errorf("prop.sender = %q, want Acme Robotics GmbH", prop.sender)
	}
	if prop.amount != "149.50" || prop.currency != "EUR" {
		t.Errorf("prop amount/currency = (%q, %q), want (149.50, EUR)", prop.amount, prop.currency)
	}
	if prop.deadline != "2026-12-20" {
		t.Errorf("prop.deadline = %q, want 2026-12-20", prop.deadline)
	}

	raw := heuristicRawFields(prop, text)
	if raw["invoice_number"] != "INV-42" {
		t.Errorf("heuristic invoice_number = %q, want INV-42", raw["invoice_number"])
	}

	// Ground both clean and Markdown-wrapped extracted values against Markdown-formatted page text.
	rawModel := map[string]string{
		"sender":         "**Acme Robotics GmbH**",
		"date":           "**2026-12-01**",
		"due_date":       "**2026-12-20**",
		"amount":         "**149.50**",
		"currency":       "**EUR**",
		"invoice_number": "`INV-42`",
	}
	fields, uncert := GroundFields("Invoice", DefaultSchemas(), rawModel, pages, "model")
	if len(uncert) != 0 {
		t.Errorf("expected all fields grounded, uncertain = %v", uncert)
	}
	byKey := map[string]FieldValue{}
	for _, fv := range fields {
		byKey[fv.Key] = fv
	}
	for _, key := range []string{"sender", "date", "due_date", "amount", "currency", "invoice_number"} {
		fv, ok := byKey[key]
		if !ok {
			t.Fatalf("missing grounded field %q", key)
		}
		if !fv.Grounded {
			t.Errorf("field %q (%q) not grounded", key, fv.Value)
		}
	}
	if byKey["sender"].Value != "Acme Robotics GmbH" || byKey["currency"].Value != "EUR" || byKey["invoice_number"].Value != "INV-42" {
		t.Errorf("cleaned values mismatch: sender=%q currency=%q inv=%q",
			byKey["sender"].Value, byKey["currency"].Value, byKey["invoice_number"].Value)
	}
}
