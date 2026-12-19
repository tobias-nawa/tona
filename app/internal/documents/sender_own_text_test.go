// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"testing"
)

// The prompt lists previously filed senders; a model that copies one into a
// document that never names it must not leave it on the card (#1442).
func TestSenderNotInOwnTextIsDropped(t *testing.T) {
	st := mustOpen(t)
	st.Extractor = &fakeExtractor{resp: ExtractResponse{
		DocType: "Invoice", Title: "Parts",
		Fields: map[string]string{"sender": "Harbor Tools GmbH", "date": "2025-03-14"},
	}}
	if _, err := st.Ingest(context.Background(), "inv.txt", []byte("Rechnung\nHarbor   Tools GmbH\nDatum: 14.03.2025\n"), nil); err != nil {
		t.Fatal(err)
	}
	st.Extractor = &fakeExtractor{resp: ExtractResponse{
		DocType: "Other", Title: "Meeting notes",
		Fields: map[string]string{"sender": "Harbor Tools GmbH"},
	}}
	doc, err := st.Ingest(context.Background(), "a.txt", []byte("Meeting notes\nWe talked about the garden.\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc.Sender != "" {
		t.Fatalf("sender %q is not named in the document's own text", doc.Sender)
	}
	for _, f := range doc.Fields {
		if f.Key == "sender" && f.Value != "" {
			t.Fatalf("field sender kept %q", f.Value)
		}
	}
	// A sender that the text names (other case, extra whitespace) stays.
	st.Extractor = &fakeExtractor{resp: ExtractResponse{DocType: "Invoice", Title: "More", Fields: map[string]string{"sender": "Harbor Tools GmbH"}}}
	doc, err = st.Ingest(context.Background(), "inv2.txt", []byte("Rechnung\nHARBOR TOOLS\n gmbh\nTotal 5,00 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc.Sender != "Harbor Tools GmbH" {
		t.Fatalf("own sender dropped: %q", doc.Sender)
	}
	// The filed spelling of a sender the text names without its legal form stays; a text that shares only one word
	// of it does not name it.
	doc, err = st.Ingest(context.Background(), "inv3.txt", []byte("Harbor Tools, Hafenweg 3\nTotal 7,00 EUR\n"), nil)
	if err != nil || doc.Sender != "Harbor Tools GmbH" {
		t.Fatalf("filed spelling dropped: %q %v", doc.Sender, err)
	}
	doc, err = st.Ingest(context.Background(), "tools.txt", []byte("A list of garden tools.\n"), nil)
	if err != nil || doc.Sender != "" {
		t.Fatalf("one shared word kept %q %v", doc.Sender, err)
	}
}
