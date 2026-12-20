// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// A 28 MB plain-text file of one line pinned a core for ten seconds in the field heuristics (regular expressions over
// all of the text). It must now ingest in a few seconds and keep its full text.
func TestIngestOfOneHugeLineIsFast(t *testing.T) {
	s, err := Open(filepath.Join(t.TempDir(), "docs"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	data := []byte("Invoice\n" + strings.Repeat("lorem ipsum dolor sit amet ", 1_100_000)[:28_000_000])
	start := time.Now()
	doc, err := s.Ingest(context.Background(), "big.txt", data, nil)
	took := time.Since(start)
	if err != nil {
		t.Fatal(err)
	}
	if took > raceSlowdown*5*time.Second {
		t.Fatalf("ingest of a 28 MB single line took %v", took)
	}
	if doc.ID == "" {
		t.Fatal("no document stored")
	}
}

func TestHeuristicWindowKeepsBothEndsAndWholeRunes(t *testing.T) {
	if got := heuristicWindow("short"); got != "short" {
		t.Fatalf("small text changed: %q", got)
	}
	big := "HEAD " + strings.Repeat("é", 3*heuristicWindowBytes) + " TOTAL 12.50 EUR"
	got := heuristicWindow(big)
	if !strings.HasPrefix(got, "HEAD ") || !strings.HasSuffix(got, "TOTAL 12.50 EUR") {
		t.Fatal("head or tail missing")
	}
	if len(got) > 2*heuristicWindowBytes+8 {
		t.Fatalf("window is %d bytes", len(got))
	}
	for _, r := range got {
		if r == '�' {
			t.Fatal("cut inside a rune")
		}
	}
}

func TestDocumentReportsTheSearchLimit(t *testing.T) {
	s, err := Open(filepath.Join(t.TempDir(), "docs"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	ctx := context.Background()
	small, err := s.Ingest(ctx, "small.txt", []byte("Invoice\nTotal 12.50 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := s.Get(small.ID); got.SearchLimitBytes != 0 {
		t.Fatalf("a small file is flagged: %d", got.SearchLimitBytes)
	}
	text := strings.Repeat("lorem ipsum dolor sit amet ", 400_000) // 10.8 MB, one line
	big, err := s.Ingest(ctx, "big.txt", []byte(text), nil)
	if err != nil {
		t.Fatal(err)
	}
	got, err := s.Get(big.ID)
	if err != nil {
		t.Fatal(err)
	}
	if got.SearchLimitBytes <= 0 || got.SearchLimitBytes >= len(text) {
		t.Fatalf("SearchLimitBytes = %d for %d bytes of text", got.SearchLimitBytes, len(text))
	}
}
