// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

func assertQueryDocumentsToolDescription(t *testing.T, c *Canvas) {
	t.Helper()
	for _, tl := range c.Tools() {
		if tl.Function.Name != "query_documents" {
			continue
		}
		if len(tl.Function.Description) > 125 {
			t.Errorf("query_documents description exceeds 125 chars: %d (%q)", len(tl.Function.Description), tl.Function.Description)
		}
		if !strings.Contains(tl.Function.Description, "manuals") || !strings.Contains(tl.Function.Description, "scans") {
			t.Errorf("query_documents description should cover general documents: %q", tl.Function.Description)
		}
		return
	}
	t.Fatal("query_documents tool missing when Documents is configured")
}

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
	assertQueryDocumentsToolDescription(t, c)
	res := c.Call("query_documents", `{"mode":"aggregate","table":"line_items","group_by":"service","metric":"sum","filters":{"service":"EC2"}}`)
	wantLink := fmt.Sprintf("](/api/documents/%s#page=1)", doc.ID)
	if res.Failed || !strings.Contains(res.Text, "100.00") || !strings.Contains(res.Text, wantLink) {
		t.Fatalf("unexpected query_documents result: %+v", res)
	}
	// Two EC2 rows on the same (docID, page 1) must deduplicate into one structured citation.
	if len(res.Citations) != 1 {
		t.Fatalf("expected 1 deduplicated citation, got %+v", res.Citations)
	}
	got := res.Citations[0]
	if got.Kind != "document" || got.ID != doc.ID || got.Page != 1 || got.Title == "" {
		t.Fatalf("unexpected citation: %+v", got)
	}
}

func TestExtractDocCitationsDedupesCapsAndValidates(t *testing.T) {
	var rows []documents.QueryResultRow
	// Invalid doc IDs must never become citations.
	rows = append(rows,
		documents.QueryResultRow{DocID: "../escape", Title: "Evil", Page: 1},
		documents.QueryResultRow{DocID: "bad/id", Title: "Bad", Page: 2},
		documents.QueryResultRow{DocID: "", Title: "Empty", Page: 1},
	)
	for i := 1; i <= 16; i++ {
		id := fmt.Sprintf("doc_%02d", i)
		rows = append(rows,
			documents.QueryResultRow{DocID: id, Title: fmt.Sprintf("Doc [%d]", i), Page: 2},
			documents.QueryResultRow{DocID: id, Title: fmt.Sprintf("Doc [%d]", i), Page: 2},
		)
	}
	got := extractDocCitations(rows, maxDocCitations)
	if len(got) != maxDocCitations {
		t.Fatalf("expected cap %d, got %d (%+v)", maxDocCitations, len(got), got)
	}
	if got[0].ID != "doc_01" || got[0].Page != 2 || got[0].Title != "Doc (1)" {
		t.Fatalf("first citation mismatch: %+v", got[0])
	}
	if got[maxDocCitations-1].ID != "doc_12" {
		t.Fatalf("last citation mismatch: %+v", got[maxDocCitations-1])
	}
}

func TestQueryDocumentsCitationsRespectLocalScope(t *testing.T) {
	st, err := documents.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	csv := "Service,Region,CostType,Amount,Currency,Date\nSecretSvc,eu-central-1,Compute,420.00,EUR,2025-06-01\n"
	doc, err := st.Ingest(context.Background(), "private-bill.csv", []byte(csv), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.SetScope(doc.ID, documents.ScopeLocal, "chat-owner-a"); err != nil {
		t.Fatal(err)
	}

	q := `{"mode":"aggregate","table":"line_items","group_by":"service","metric":"sum","filters":{"service":"SecretSvc"}}`
	ownerRes := (&Canvas{Documents: st, Chat: "chat-owner-a"}).Call("query_documents", q)
	if len(ownerRes.Citations) != 1 || ownerRes.Citations[0].ID != doc.ID {
		t.Fatalf("owner chat should receive citation for its local doc: %+v", ownerRes.Citations)
	}

	otherRes := (&Canvas{Documents: st, Chat: "chat-other-b"}).Call("query_documents", q)
	if len(otherRes.Citations) != 0 || strings.Contains(otherRes.Text, doc.ID) {
		t.Fatalf("other chat must never receive another chat's local doc citation: %+v %q", otherRes.Citations, otherRes.Text)
	}
}

func TestNoteToolsReturnStructuredCitations(t *testing.T) {
	store, err := notes.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	env := &Env{Notes: store, Actor: notes.Actor{By: "model", Task: "t1", Label: "test"}, Ask: func(string) bool { return true }}

	check := func(name, raw, wantPath string) {
		t.Helper()
		res := env.Call(name, raw)
		if res.Failed {
			t.Fatalf("%s failed: %+v", name, res)
		}
		want := chats.Citation{Kind: "note", ID: wantPath, Title: wantPath}
		if len(res.Citations) != 1 || res.Citations[0] != want {
			t.Fatalf("%s citations = %+v, want [%+v]", name, res.Citations, want)
		}
	}

	check("create_page", `{"parent":"","name":"Taxes","text":"# Taxes\nInitial."}`, "Taxes")
	check("read_page", `{"path":"Taxes"}`, "Taxes")
	check("write_page", `{"path":"Taxes","text":"# Taxes\nUpdated."}`, "Taxes")
	check("append_to_page", `{"path":"Taxes","text":"Added note."}`, "Taxes")
}
