// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"strings"
	"testing"
)

const utilityBill = "Rechnung\nStadtwerke Nord\nStromrechnung Februar\nTotal 61,20 EUR\n"

// A model that fills an empty folder tree with a name from nowhere ("Cloud/Hetzner" for an electricity bill, #1455)
// must not decide the folder; the type and sender do.
func TestFolderNotInTextOrTreeIsNotTrusted(t *testing.T) {
	st := mustOpen(t)
	st.Extractor = &fakeExtractor{resp: ExtractResponse{
		DocType: "Invoice", Title: "Electricity", Folder: "Cloud/Hetzner",
		Fields: map[string]string{"sender": "Stadtwerke Nord"},
	}}
	doc, err := st.Ingest(context.Background(), "bill.txt", []byte(utilityBill), nil)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(doc.Folder, "Hetzner") || strings.Contains(doc.Folder, "Cloud") {
		t.Fatalf("invented folder kept: %q", doc.Folder)
	}
	if doc.Folder != "Invoices/Stadtwerke Nord" {
		t.Fatalf("folder %q, want the one derived from type and sender", doc.Folder)
	}
}

// A folder the text names or the tree already has stays.
func TestFolderGroundedStays(t *testing.T) {
	st := mustOpen(t)
	st.Extractor = &fakeExtractor{resp: ExtractResponse{
		DocType: "Invoice", Title: "Electricity", Folder: "Energy/Stadtwerke Nord",
		Fields: map[string]string{"sender": "Stadtwerke Nord"},
	}}
	if _, err := st.Ingest(context.Background(), "a.txt", []byte("Energy supply\n"+utilityBill), nil); err != nil {
		t.Fatal(err)
	}
	st.Extractor = &fakeExtractor{resp: ExtractResponse{
		DocType: "Invoice", Title: "Gas", Folder: "Energy/Stadtwerke Nord",
		Fields: map[string]string{"sender": "Other Co"},
	}}
	doc, err := st.Ingest(context.Background(), "b.txt", []byte("Gas invoice\nTotal 5,00 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc.Folder != "Energy/Stadtwerke Nord" {
		t.Fatalf("folder of the existing tree dropped: %q", doc.Folder)
	}
}
