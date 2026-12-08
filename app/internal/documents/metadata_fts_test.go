// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/index"
)

func TestGenericTitleFallbackAndSchemaTagFiltering(t *testing.T) {
	t.Run("falls_back_to_markdown_h1_on_generic_title", func(t *testing.T) {
		st := mustOpen(t)
		st.Extractor = &fakeExtractor{resp: ExtractResponse{
			DocType: "Other",
			Title:   "Other",
			Tags: []string{
				"document_type", "doc_type", "sender", "date", "invoice_number",
				"subject", "amount", "currency", "due_date", "title", "tags",
				"manual", "hardware",
			},
			Fields: map[string]string{"subject": "Helios 9"},
		}}
		body := []byte("Intro line\n# Helios 9 Handbuch\nTechnische Daten und Wartung.\n")
		doc, err := st.Ingest(context.Background(), "helios-9-handbuch.md", body, nil)
		if err != nil {
			t.Fatal(err)
		}
		if doc.Title != "Helios 9 Handbuch" {
			t.Fatalf("Title = %q, want %q", doc.Title, "Helios 9 Handbuch")
		}
		gotTags := strings.Join(doc.Tags, ",")
		if gotTags != "manual,hardware" {
			t.Fatalf("Tags = %q, want %q", gotTags, "manual,hardware")
		}
	})

	t.Run("falls_back_to_clean_orig_name_when_no_h1", func(t *testing.T) {
		for _, generic := range []string{"Other", "Document", "Unknown", "Sonstiges"} {
			st := mustOpen(t)
			st.Extractor = &fakeExtractor{resp: ExtractResponse{
				DocType: "Other",
				Title:   generic,
				Tags:    []string{"doc_type", "sender", "title"},
			}}
			doc, err := st.Ingest(context.Background(), "helios-9-handbuch.txt", []byte("Seite 1\nBedienung und Pflege.\n"), nil)
			if err != nil {
				t.Fatal(err)
			}
			if doc.Title != "helios 9 handbuch" {
				t.Errorf("generic %q: Title = %q, want %q", generic, doc.Title, "helios 9 handbuch")
			}
			if len(doc.Tags) != 0 {
				t.Errorf("generic %q: expected schema-only tags filtered out, got %v", generic, doc.Tags)
			}
		}
	})

	t.Run("parseExtractJSON_cleans_generic_title_tags_and_bad_amount", func(t *testing.T) {
		raw := `{"doc_type":"Invoice","title":"Document","tags":["doc_type","amount","utility"],"fields":{"sender":"Stadtwerke","amount":"structured","currency":"EUR"}}`
		resp, err := parseExtractJSON(raw)
		if err != nil {
			t.Fatal(err)
		}
		if resp.Title != "" {
			t.Errorf("expected generic title cleared, got %q", resp.Title)
		}
		if strings.Join(resp.Tags, ",") != "utility" {
			t.Errorf("Tags = %v, want [utility]", resp.Tags)
		}
		if _, exists := resp.Fields["amount"]; exists {
			t.Errorf("expected non-numeric amount dropped, got %q", resp.Fields["amount"])
		}
	})
}

func TestFilenameIndexedInDocumentFTS(t *testing.T) {
	dir := t.TempDir()
	st, err := Open(filepath.Join(dir, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	ix, err := index.Open(filepath.Join(dir, "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer ix.Close()
	st.Index = ix

	doc1, err := st.Ingest(context.Background(), "helios-9-handbuch.txt", []byte("Betriebstemperatur 0 bis 40 Grad.\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	doc2, err := st.Ingest(context.Background(), "rechnung-scan.png", testPNGBytes(t), nil)
	if err != nil {
		t.Fatal(err)
	}

	searcher := testIdxSearch{ix}
	cases := []struct {
		query  string
		wantID string
	}{
		{"helios-9-handbuch.txt", doc1.ID},
		{"helios-9-handbuch", doc1.ID},
		{"rechnung-scan.png", doc2.ID},
		{"rechnung-scan", doc2.ID},
	}
	for _, tc := range cases {
		res, err := st.ExecuteQueryPlan(QueryPlan{
			Mode:    "search",
			Table:   "documents",
			Filters: QueryFilter{Text: tc.query},
		}, searcher)
		if err != nil {
			t.Fatalf("search %q failed: %v", tc.query, err)
		}
		if len(res.Rows) == 0 || res.Rows[0].DocID != tc.wantID {
			t.Errorf("search %q: got rows=%+v, want docID=%s", tc.query, res.Rows, tc.wantID)
		}
	}

	pages, err := st.PageTexts(doc1.ID)
	if err != nil || len(pages) == 0 || !strings.Contains(pages[0], "helios-9-handbuch.txt") {
		t.Fatalf("PageTexts missing orig_name: pages=%v err=%v", pages, err)
	}
}
