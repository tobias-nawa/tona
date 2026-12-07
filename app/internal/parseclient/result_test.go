// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package parseclient

import (
	"math"
	"testing"
)

func TestValidateWordBoxes(t *testing.T) {
	ok := &Result{
		Kind: "pdf",
		Pages: []Page{{
			N: 1, Text: "Invoice 42.50 EUR", Width: 595, Height: 842,
			Words: []Word{
				{Text: "Invoice", X: 72, Y: 72, W: 48, H: 12},
				{Text: "42.50", X: 126, Y: 72, W: 36, H: 12},
				{Text: "EUR", X: 168, Y: 72, W: 24, H: 12},
			},
		}},
	}
	if err := ok.validate(PDF); err != nil {
		t.Fatalf("valid word boxes rejected: %v", err)
	}

	badNeg := &Result{
		Kind:  "pdf",
		Pages: []Page{{N: 1, Text: "x", Words: []Word{{Text: "x", X: 0, Y: 0, W: -1, H: 10}}}},
	}
	if err := badNeg.validate(PDF); err == nil {
		t.Fatal("negative width should be rejected")
	}

	badNaN := &Result{
		Kind:  "pdf",
		Pages: []Page{{N: 1, Text: "x", Words: []Word{{Text: "x", X: math.NaN(), Y: 0, W: 10, H: 10}}}},
	}
	if err := badNaN.validate(PDF); err == nil {
		t.Fatal("NaN coordinate should be rejected")
	}
}

func TestPagesFromPlainText(t *testing.T) {
	pages := PagesFromPlainText("Invoice 2025-03-14\nTotal: 199.00 EUR\fPage 2 notes")
	if len(pages) != 2 {
		t.Fatalf("got %d pages, want 2", len(pages))
	}
	if pages[0].N != 1 || pages[1].N != 2 {
		t.Fatalf("bad page numbering: %+v", pages)
	}
	if len(pages[0].Words) != 5 {
		t.Fatalf("got %d words on page 1, want 5", len(pages[0].Words))
	}
	if pages[0].Words[2].Text != "Total:" || pages[0].Words[2].Y <= pages[0].Words[0].Y {
		t.Fatalf("expected second line word below first line: %+v", pages[0].Words)
	}
}
