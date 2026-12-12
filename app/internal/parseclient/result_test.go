// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package parseclient

import (
	"encoding/base64"
	"encoding/json"
	"math"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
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

func TestDecodeScannedPageImageValidation(t *testing.T) {
	valid, err := json.Marshal(Result{
		Kind: "pdf",
		Pages: []Page{{
			N:           1,
			Text:        "",
			Width:       595,
			Height:      842,
			NeedsOCR:    true,
			ImageMime:   "image/png",
			ImageBase64: base64.StdEncoding.EncodeToString([]byte("png-bytes")),
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	res, err := decode(PDF, valid)
	if err != nil {
		t.Fatalf("valid scanned page rejected: %v", err)
	}
	if !res.Pages[0].NeedsOCR || res.Pages[0].ImageMime != "image/png" {
		t.Fatalf("unexpected decoded page: %+v", res.Pages[0])
	}

	badMime, _ := json.Marshal(Result{
		Kind: "pdf",
		Pages: []Page{{
			N:           1,
			NeedsOCR:    true,
			ImageMime:   "image/svg+xml",
			ImageBase64: "abcd",
		}},
	})
	if _, err := decode(PDF, badMime); err == nil {
		t.Fatal("expected unsupported image_mime to be rejected")
	}

	oversized, _ := json.Marshal(Result{
		Kind: "pdf",
		Pages: []Page{{
			N:           1,
			NeedsOCR:    true,
			ImageMime:   "image/png",
			ImageBase64: strings.Repeat("A", maxPageImageB64+1),
		}},
	})
	if _, err := decode(PDF, oversized); err == nil {
		t.Fatal("expected oversized page image to be rejected")
	}
}

func TestMarkdownQuadraticTableExpansionBounded(t *testing.T) {
	wideRow := make([]string, 20_000)
	for i := range wideRow {
		wideRow[i] = "€"
	}
	rows := make([][]string, 20_001)
	rows[0] = wideRow
	for i := 1; i < len(rows); i++ {
		rows[i] = []string{"x"}
	}
	res := &Result{
		Kind:   string(XLSX),
		Sheets: []Sheet{{Name: "Wide", Rows: rows}},
	}
	if err := res.validate(XLSX); err != nil {
		t.Fatalf("expected wide sheet result to pass validate, got %v", err)
	}
	start := time.Now()
	md := res.Markdown()
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("Markdown took too long: %v", elapsed)
	}
	if len(md) == 0 || len(md) > maxMarkdownBytes {
		t.Fatalf("Markdown len = %d; want in (0, %d]", len(md), maxMarkdownBytes)
	}
	if !utf8.ValidString(md) {
		t.Fatal("Markdown output is not valid UTF-8")
	}
}

func TestWriteTableCappedUTF8AndSeparator(t *testing.T) {
	var sb strings.Builder
	writeCappedString(&sb, "a€b", 3)
	if got := sb.String(); got != "a" || !utf8.ValidString(got) {
		t.Fatalf("writeCappedString cut mid-rune: %q", got)
	}

	var sep strings.Builder
	if writeTableSeparator(&sep, 1_000_000, 15) {
		t.Fatal("expected oversized separator to report truncation")
	}
	if sep.Len() > 15 || !utf8.ValidString(sep.String()) {
		t.Fatalf("separator exceeded cap: len=%d val=%q", sep.Len(), sep.String())
	}
}
