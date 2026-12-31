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

// ingestOneLine returns how long it takes to ingest a plain-text file of one line of n bytes.
func ingestOneLine(t *testing.T, n int) time.Duration {
	t.Helper()
	s, err := Open(filepath.Join(t.TempDir(), "docs"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	data := []byte("Invoice\n" + strings.Repeat("lorem ipsum dolor sit amet ", n/27+1)[:n])
	start := time.Now()
	doc, err := s.Ingest(context.Background(), "big.txt", data, nil)
	took := time.Since(start)
	if err != nil {
		t.Fatal(err)
	}
	if doc.ID == "" {
		t.Fatal("no document stored")
	}
	return took
}

// bestOf is the fastest of several runs: load on the machine only makes a run slower, never faster.
func bestOf(t *testing.T, runs, n int) time.Duration {
	best := ingestOneLine(t, n)
	for i := 1; i < runs; i++ {
		best = min(best, ingestOneLine(t, n))
	}
	return best
}

// A 28 MB plain-text file of one line pinned a core for ten seconds in the field heuristics (regular expressions over
// all of the text). The heuristics read a window of 64 KB from each end, so their work stays flat and the time grows
// only with the cost of storing the text. The check is the ratio of 28 MB to 250 KB in the same process: a wall-clock
// limit cannot tell a slow algorithm from a busy machine, a ratio can. The text is 112 times larger. Windowed work
// measured 4 on a quiet machine (storing the text is linear), regular expressions over all of it 30, quadratic work far
// more. The limit 12 sits between.
func TestIngestOfOneHugeLineIsFast(t *testing.T) {
	small := bestOf(t, 3, 250_000)
	large := bestOf(t, 3, 28_000_000)
	if ratio := float64(large) / float64(small); ratio > 12 {
		t.Fatalf("ingest of 28 MB took %v, 250 KB took %v: ratio %.1f, the work no longer stays within the window", large, small, ratio)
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
