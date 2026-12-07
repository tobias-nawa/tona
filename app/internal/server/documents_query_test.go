// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/index"
)

func TestDocumentsLineItemsAndQueryAPI(t *testing.T) {
	f := newDocFixture(t)
	ix, err := index.Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ix.Close() })
	f.cfg.Documents.Index = ix
	f.cfg.Search = ix
	f.h = New(f.cfg)
	f.login(t)

	csvText := "Service,Region,CostType,Amount,Currency,Date\nEC2,eu-central-1,Compute,120.00,USD,2025-03-01\nS3,eu-central-1,Storage,30.00,USD,2025-03-01\nTotal,,,150.00,USD,\n"
	doc := mustUploadDoc(t, f, "aws-2025-03.csv", csvText)

	res := f.do(t, f.api(http.MethodGet, "/api/documents/"+doc.ID+"/line-items", ""))
	if res.Code != http.StatusOK || !strings.Contains(res.Body.String(), `"ok":true`) {
		t.Fatalf("line-items GET failed: status=%d body=%s", res.Code, res.Body.String())
	}

	// Update line items with an intentional mismatch -> sum check reports 10.00 USD missing.
	res = f.do(t, f.api(http.MethodPut, "/api/documents/"+doc.ID+"/line-items",
		`{"line_items":[{"service":"EC2","amount":140,"currency":"USD","page":1}]}`))
	if res.Code != http.StatusOK || !strings.Contains(res.Body.String(), "10.00 USD missing") {
		t.Fatalf("line-items PUT mismatch expected: status=%d body=%s", res.Code, res.Body.String())
	}

	// Query via POST /api/documents/query with structured QueryPlan.
	res = f.do(t, f.api(http.MethodPost, "/api/documents/query",
		`{"plan":{"mode":"aggregate","table":"line_items","group_by":"service","metric":"sum","filters":{"service":"EC2"}}}`))
	if res.Code != http.StatusOK {
		t.Fatalf("query status=%d body=%s", res.Code, res.Body.String())
	}
	var qr documents.QueryResult
	if err := json.Unmarshal(res.Body.Bytes(), &qr); err != nil || len(qr.Groups) != 1 || qr.Groups[0].Sum != 140.0 {
		t.Fatalf("unexpected query result: %+v err=%v", qr, err)
	}

	// Query via natural-language text search question ("where does it say ...").
	_ = mustUploadDoc(t, f, "clause.txt", "Home Policy\nFrom: Allianz\nDate: 2025-01-01\n\fGlass breakage clause covers terrace doors.\n")
	res = f.do(t, f.api(http.MethodPost, "/api/documents/query", `{"question":"where does it say terrace doors"}`))
	if res.Code != http.StatusOK || !strings.Contains(res.Body.String(), "terrace doors") {
		t.Fatalf("text search query failed: status=%d body=%s", res.Code, res.Body.String())
	}
}
