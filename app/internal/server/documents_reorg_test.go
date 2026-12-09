// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/documents"
)

func TestDocumentsFoldersAndMoveHTTP(t *testing.T) {
	f := newDocFixture(t)
	res := f.do(t, f.api(http.MethodPost, "/api/documents/folders", `{"path":"Cloud/AWS"}`))
	if res.Code != http.StatusCreated {
		t.Fatalf("create folder status=%d body=%s", res.Code, res.Body.String())
	}
	if bad := f.do(t, f.api(http.MethodPost, "/api/documents/folders", `{"path":"../escape"}`)); bad.Code != http.StatusBadRequest {
		t.Fatalf("expected traversal folder rejected, got %d", bad.Code)
	}

	d1 := mustUploadDoc(t, f, "aws-mar.txt", "Invoice\nFrom: AWS\nDate: 2026-03-31\nTotal: 148.20 EUR\n")
	res = f.do(t, f.api(http.MethodPatch, "/api/documents/"+d1.ID, `{"folder":"Cloud/AWS","summary":"March AWS cloud bill."}`))
	if res.Code != http.StatusOK {
		t.Fatalf("patch folder status=%d body=%s", res.Code, res.Body.String())
	}
	var patched struct {
		Document documents.Document `json:"document"`
	}
	_ = json.Unmarshal(res.Body.Bytes(), &patched)
	if patched.Document.Folder != "Cloud/AWS" || patched.Document.Summary != "March AWS cloud bill." {
		t.Fatalf("unexpected patched doc: %+v", patched.Document)
	}

	res = f.do(t, f.api(http.MethodGet, "/api/documents?view=folder&folder=Cloud", ""))
	var listed struct {
		Documents []documents.Document `json:"documents"`
		Counts    documents.Counts     `json:"counts"`
	}
	_ = json.Unmarshal(res.Body.Bytes(), &listed)
	if res.Code != http.StatusOK || len(listed.Documents) != 1 || listed.Counts.Folders["Cloud"] != 1 {
		t.Fatalf("unexpected folder filter response: code=%d %+v", res.Code, listed)
	}

	_ = f.do(t, f.api(http.MethodPost, "/api/documents/folders", `{"path":"Archive/Temp"}`))
	del := f.do(t, f.api(http.MethodDelete, "/api/documents/folders?path=Archive/Temp", ""))
	if del.Code != http.StatusOK || strings.Contains(del.Body.String(), "Archive/Temp") {
		t.Fatalf("delete empty folder failed: code=%d body=%s", del.Code, del.Body.String())
	}
}

func TestDocumentsReorganizeHTTPAndScopeIsolation(t *testing.T) {
	f := newDocFixture(t)
	d1 := mustUploadDoc(t, f, "aws-mar.txt", "Invoice\nFrom: AWS\nDate: 2026-03-31\nTotal: 148.20 EUR\n")
	_ = f.do(t, f.api(http.MethodPatch, "/api/documents/"+d1.ID, `{"folder":"Cloud/AWS"}`))
	d2 := mustUploadDoc(t, f, "tax-2025.txt", "Tax Notice\nFrom: Finanzamt\nDate: 2026-03-20\n")
	_ = f.do(t, f.api(http.MethodPatch, "/api/documents/"+d2.ID+"/scope", `{"scope":"local","scope_owner":"chat-priv"}`))
	_ = mustUploadDoc(t, f, "insurance.txt", "Insurance Policy 2026\nFrom: Allianz\nDate: 2026-01-10\nTotal: 412.00 EUR\n")

	res := f.do(t, f.api(http.MethodPost, "/api/documents/reorganize/propose", `{}`))
	if res.Code != http.StatusOK {
		t.Fatalf("propose status=%d body=%s", res.Code, res.Body.String())
	}
	var prop documents.ReorgProposal
	if err := json.Unmarshal(res.Body.Bytes(), &prop); err != nil {
		t.Fatal(err)
	}
	if len(prop.Moves) != 1 || prop.Moves[0].DocID != d1.ID || prop.Moves[0].To != "Finance/Cloud/AWS" {
		t.Fatalf("unexpected HTTP proposal: %+v", prop)
	}
	assertNoDocInProposalTree(t, prop, d2.ID)

	applyBody, _ := json.Marshal(map[string]any{"moves": prop.Moves, "preferences": prop.Preferences})
	res = f.do(t, f.api(http.MethodPost, "/api/documents/reorganize/apply", string(applyBody)))
	var applied documents.ReorgApplyResult
	_ = json.Unmarshal(res.Body.Bytes(), &applied)
	if res.Code != http.StatusOK || applied.BatchID == "" || applied.MovedCount != 1 {
		t.Fatalf("unexpected apply HTTP response: code=%d %+v", res.Code, applied)
	}
	undoBody, _ := json.Marshal(map[string]any{"batch_id": applied.BatchID})
	if undo := f.do(t, f.api(http.MethodPost, "/api/documents/reorganize/undo", string(undoBody))); undo.Code != http.StatusOK {
		t.Fatalf("undo status=%d body=%s", undo.Code, undo.Body.String())
	}
}

func assertNoDocInProposalTree(t *testing.T, prop documents.ReorgProposal, forbiddenID string) {
	t.Helper()
	for _, fNode := range prop.ProposedTree {
		for _, docEntry := range fNode.Docs {
			if docEntry.DocID == forbiddenID {
				t.Fatalf("scope=local doc %s leaked in reorganize proposal", forbiddenID)
			}
		}
	}
}
