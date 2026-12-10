// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package knowledge

import (
	"fmt"
	"path/filepath"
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
