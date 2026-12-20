// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package index

import (
	"path/filepath"
	"strings"
	"testing"
)

func fuzzyIndex(t *testing.T, docs map[string]string) *Index {
	t.Helper()
	ix, err := Open(filepath.Join(t.TempDir(), "i.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ix.Close() })
	for src, text := range docs {
		if err := ix.replace(Doc{Kind: KindNote, Src: src, Ver: "1", Title: src, Chunks: NoteChunks(text)}, false); err != nil {
			t.Fatal(err)
		}
	}
	return ix
}

func TestOneLetterTypoStillFindsThePage(t *testing.T) {
	ix := fuzzyIndex(t, map[string]string{
		"Kitchen": "The kitchen renovation needs a new counter and a larger window.",
		"Garden":  "Plant the tomatoes in May and water the beans every morning.",
	})
	for _, q := range []string{"kithcen", "kitchne", "kitchin", "kitcen", "kittchen", "tomatos"} {
		hits, err := ix.Search(q, Options{})
		if err != nil || len(hits) == 0 {
			t.Fatalf("%q: no hit (%v)", q, err)
		}
		want := "Kitchen"
		if strings.HasPrefix(q, "tomato") {
			want = "Garden"
		}
		if hits[0].Src != want {
			t.Fatalf("%q: first hit %q, want %q", q, hits[0].Src, want)
		}
	}
}

func TestShortWordsAreNotCorrected(t *testing.T) {
	ix := fuzzyIndex(t, map[string]string{"A": "the band played all night", "B": "the bank is closed"})
	hits, err := ix.Search("bamk", Options{})
	if err != nil || len(hits) != 0 {
		t.Fatalf("a four letter typo matched %v (%v)", srcs(hits), err)
	}
}

func TestTwoEditsAreNotCorrected(t *testing.T) {
	ix := fuzzyIndex(t, map[string]string{"Kitchen": "The kitchen renovation."})
	if hits, _ := ix.Search("kitxhxn", Options{}); len(hits) != 0 {
		t.Fatalf("two edits matched %v", srcs(hits))
	}
}

// An exact query returns what it returned before: a word the index knows is never corrected.
func TestExactMatchesRankBeforeCorrectedOnes(t *testing.T) {
	ix := fuzzyIndex(t, map[string]string{
		"Exact": "A short note about the hammer and its handle.",
		"Typo":  "A note about the hamner, which is a typing slip, and a hamner is no tool.",
	})
	hits, err := ix.Search("hammer", Options{})
	if err != nil || len(hits) == 0 || hits[0].Src != "Exact" {
		t.Fatalf("exact query: %v %v", srcs(hits), err)
	}
	for _, h := range hits {
		if h.Src == "Typo" {
			t.Fatalf("a known word was corrected: %v", srcs(hits))
		}
	}
	// "hamner" is in the index, so it is known and finds its own page first; the page with "hammer" follows.
	hits, err = ix.Search("hamner", Options{})
	if err != nil || len(hits) == 0 || hits[0].Src != "Typo" {
		t.Fatalf("hamner: %v %v", srcs(hits), err)
	}
}

func TestCorrectedWordCountsAsMatchOfTheQuery(t *testing.T) {
	ix := fuzzyIndex(t, map[string]string{
		"Both":     "The kitchen plan and the budget for it.",
		"OnlyPlan": "The plan for the garden.",
	})
	hits, err := ix.Search("kithcen plan", Options{})
	if err != nil || len(hits) < 2 || hits[0].Src != "Both" {
		t.Fatalf("got %v (%v)", srcs(hits), err)
	}
}

func TestWithinOneEdit(t *testing.T) {
	cases := []struct {
		a, b string
		want bool
	}{
		{"kitchen", "kitchen", true}, {"kitchen", "kithcen", true}, {"kitchen", "kitchn", true},
		{"kitchen", "kitchens", true}, {"kitchen", "kitchan", true}, {"kitchen", "kitxhxn", false},
		{"kitchen", "kitch", false},
	}
	for _, c := range cases {
		if got := withinOneEdit(c.a, c.b); got != c.want {
			t.Errorf("withinOneEdit(%q, %q) = %v, want %v", c.a, c.b, got, c.want)
		}
	}
}

func TestGermanSpellingsFindTheirWords(t *testing.T) {
	ix := fuzzyIndex(t, map[string]string{
		"Strasse": "Die Stra\u00dfe vor dem Haus ist gesperrt.",
		"Mueller": "Herr M\u00fcller zahlt die Rechnung am Montag.",
		"Other":   "Nothing about either one.",
	})
	cases := []struct{ q, want string }{
		{"Strasse", "Strasse"}, {"Stra\u00dfe", "Strasse"}, {"Mueller", "Mueller"}, {"Muller", "Mueller"}, {"M\u00fcller", "Mueller"},
		{"Muelller", "Mueller"},
	}
	for _, c := range cases {
		hits, err := ix.Search(c.q, Options{})
		if err != nil || len(hits) == 0 || hits[0].Src != c.want {
			t.Errorf("%q: %v (%v), want %q first", c.q, srcs(hits), err, c.want)
		}
	}
}

func TestGermanSpellingsFindAsciiText(t *testing.T) {
	ix := fuzzyIndex(t, map[string]string{"Plain": "Mueller lives on Hauptstrasse."})
	for _, q := range []string{"M\u00fcller", "Hauptstra\u00dfe"} {
		if hits, err := ix.Search(q, Options{}); err != nil || len(hits) != 1 {
			t.Errorf("%q: %v (%v)", q, srcs(hits), err)
		}
	}
}

func TestFoldKey(t *testing.T) {
	for in, want := range map[string]string{"Stra\u00dfe": "strasse", "M\u00fcller": "muller", "\u00d6L": "ol", "plain": "plain"} {
		if got := foldKey(in); got != want {
			t.Errorf("foldKey(%q) = %q, want %q", in, got, want)
		}
	}
}
