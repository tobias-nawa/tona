// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/documents"
)

func TestQueryDocumentsToolReturnsExactSumsAndCitations(t *testing.T) {
	st, err := documents.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	csv := "Service,Region,CostType,Amount,Currency,Date\nEC2,eu-central-1,Compute,75.25,USD,2025-05-01\nEC2,us-east-1,Compute,24.75,USD,2025-05-01\nTotal,,,100.00,USD,\n"
	doc, err := st.Ingest(context.Background(), "aws-2025-05.csv", []byte(csv), nil)
	if err != nil {
		t.Fatal(err)
	}

	c := &Canvas{Documents: st}
	hasTool := false
	for _, tl := range c.Tools() {
		if tl.Function.Name == "query_documents" {
			hasTool = true
			if len(tl.Function.Description) > 125 {
				t.Errorf("query_documents description exceeds 125 chars: %d (%q)", len(tl.Function.Description), tl.Function.Description)
			}
			if !strings.Contains(tl.Function.Description, "manuals") || !strings.Contains(tl.Function.Description, "scans") {
				t.Errorf("query_documents description should cover general documents: %q", tl.Function.Description)
			}
		}
	}
	if !hasTool {
		t.Fatal("query_documents tool missing when Documents is configured")
	}
	res := c.Call("query_documents", `{"mode":"aggregate","table":"line_items","group_by":"service","metric":"sum","filters":{"service":"EC2"}}`)
	if res.Failed || !strings.Contains(res.Text, "100.00") || !strings.Contains(res.Text, doc.ID) {
		t.Fatalf("unexpected query_documents result: %+v", res)
	}
}
