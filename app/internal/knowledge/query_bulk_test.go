// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package knowledge

import (
	"fmt"
	"path/filepath"
	"strings"
	"testing"
)

func TestQueryContextBulkSourceScoring(t *testing.T) {
	st, err := Open(filepath.Join(t.TempDir(), "knowledge.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	for i := range 25 {
		excerpt := fmt.Sprintf("Routine status memo %d", i)
		if i == 17 {
			excerpt = "Special photovoltaic inverter warranty expires in 2032"
		}
		err := st.ApplyContribution(SourceContribution{
			SourceKind:  SourceNote,
			SourceID:    fmt.Sprintf("Note-%02d", i),
			SourceLabel: fmt.Sprintf("Note %02d", i),
			Watermark:   "v1",
			Entities: []ExtractedEntity{{
				Slug:    fmt.Sprintf("topic-%02d", i),
				Name:    fmt.Sprintf("Topic %02d", i),
				Kind:    KindTopic,
				Summary: "General summary",
				Excerpt: excerpt,
			}},
		})
		if err != nil {
			t.Fatal(err)
		}
	}

	hits, err := st.QueryContext("photovoltaic warranty", "", 5)
	if err != nil {
		t.Fatalf("QueryContext: %v", err)
	}
	if len(hits) != 1 || hits[0].Entity.Slug != "topic-17" {
		t.Fatalf("QueryContext hits = %+v; want only topic-17", hits)
	}
}

func TestQueryContextBulkSourceScoring600Terms(t *testing.T) {
	st, err := Open(filepath.Join(t.TempDir(), "knowledge.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	err = st.ApplyContribution(SourceContribution{
		SourceKind:  SourceNote,
		SourceID:    "Note-long",
		SourceLabel: "Archive memo",
		Watermark:   "v1",
		Entities: []ExtractedEntity{{
			Slug:    "deep-target",
			Name:    "General Entry",
			Kind:    KindTopic,
			Summary: "Unrelated summary",
			Excerpt: "Contains needleterm590 in source body",
		}},
	})
	if err != nil {
		t.Fatal(err)
	}

	var words []string
	for i := range 600 {
		words = append(words, fmt.Sprintf("needleterm%03d", i))
	}
	hits, err := st.QueryContext(strings.Join(words, " "), "", 5)
	if err != nil {
		t.Fatalf("QueryContext with 600 terms: %v", err)
	}
	if len(hits) != 1 || hits[0].Entity.Slug != "deep-target" {
		t.Fatalf("600-term QueryContext hits = %+v; want deep-target", hits)
	}
}

func TestQueryContextUnicodeCaseInsensitiveUmlauts(t *testing.T) {
	st, err := Open(filepath.Join(t.TempDir(), "knowledge.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	entries := []struct {
		slug    string
		excerpt string
	}{
		{"bank", "SEPA \u00dcberweisung confirmed for landlord"},
		{"medical", "Directory of \u00c4rzte in the district"},
		{"travel", "Rail ticket to \u00d6sterreich booked"},
	}
	for _, e := range entries {
		err := st.ApplyContribution(SourceContribution{
			SourceKind:  SourceDocument,
			SourceID:    "doc-" + e.slug,
			SourceLabel: "Doc " + e.slug,
			Watermark:   "v1",
			Entities: []ExtractedEntity{{
				Slug:    e.slug,
				Name:    "Entry " + e.slug,
				Kind:    KindTopic,
				Summary: "Plain summary",
				Excerpt: e.excerpt,
			}},
		})
		if err != nil {
			t.Fatal(err)
		}
	}

	cases := []struct {
		query string
		want  string
	}{
		{"\u00fcberweisung", "bank"},
		{"\u00dcBERWEISUNG", "bank"},
		{"\u00e4rzte", "medical"},
		{"\u00f6sterreich", "travel"},
	}
	for _, tc := range cases {
		hits, err := st.QueryContext(tc.query, "", 5)
		if err != nil {
			t.Fatalf("QueryContext(%q): %v", tc.query, err)
		}
		if len(hits) != 1 || hits[0].Entity.Slug != tc.want {
			t.Errorf("QueryContext(%q) hits = %+v; want %q", tc.query, hits, tc.want)
		}
	}
}
