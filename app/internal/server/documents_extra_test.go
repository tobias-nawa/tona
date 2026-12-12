// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/documents"
)

func TestDocumentsDeadlinesICSAndRetentionAPI(t *testing.T) {
	f := newDocFixture(t)
	_ = mustUploadDoc(t, f, "tax-2025.txt", "Tax Notice\nFrom: Finanzamt\nDate: 2025-03-10\nWithin one month after notification.\n")

	res := f.do(t, f.api(http.MethodGet, "/api/documents/deadlines", ""))
	if res.Code != http.StatusOK {
		t.Fatalf("deadlines status=%d body=%s", res.Code, res.Body.String())
	}
	var dlResp struct {
		Deadlines []documents.DeadlineItem `json:"deadlines"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &dlResp); err != nil || len(dlResp.Deadlines) != 1 || dlResp.Deadlines[0].Date != "2025-04-14" {
		t.Fatalf("unexpected deadlines response: %+v err=%v", dlResp, err)
	}

	res = f.do(t, f.api(http.MethodGet, "/api/documents/deadlines.ics", ""))
	if res.Code != http.StatusOK || !strings.Contains(res.Header().Get("Content-Type"), "text/calendar") || !strings.Contains(res.Body.String(), "BEGIN:VCALENDAR") {
		t.Fatalf("unexpected ICS export: status=%d ct=%q", res.Code, res.Header().Get("Content-Type"))
	}

	res = f.do(t, f.api(http.MethodPut, "/api/documents/retention", `{"policies":[{"doc_type":"Invoice","years":10},{"doc_type":"Tax","years":10}]}`))
	if res.Code != http.StatusOK {
		t.Fatalf("retention PUT status=%d body=%s", res.Code, res.Body.String())
	}
	res = f.do(t, f.api(http.MethodGet, "/api/documents/retention", ""))
	if res.Code != http.StatusOK || !strings.Contains(res.Body.String(), `"years":10`) {
		t.Fatalf("retention GET status=%d body=%s", res.Code, res.Body.String())
	}
}

func TestDocumentsDuplicatesAndRulesAPI(t *testing.T) {
	f := newDocFixture(t)
	raw := "Monthly Statement\nFrom: PowerCo\nDate: 2025-03-10\nTotal: 75.00 EUR\n"
	d1 := mustUploadDoc(t, f, "first.txt", raw)
	d2 := mustUploadDoc(t, f, "second.txt", raw)
	if d2.DuplicateOf != d1.ID {
		t.Fatalf("expected duplicate_of=%s, got %+v", d1.ID, d2)
	}

	res := f.do(t, f.api(http.MethodPost, "/api/documents/"+d2.ID+"/resolve-duplicate", `{"action":"keep_existing"}`))
	if res.Code != http.StatusOK {
		t.Fatalf("resolve-duplicate status=%d body=%s", res.Code, res.Body.String())
	}

	// PUT /api/documents/{id} learns a rule automatically.
	res = f.do(t, f.api(http.MethodPut, "/api/documents/"+d1.ID, `{"doc_type":"Invoice","sender":"PowerCo AG","tags":["power"]}`))
	if res.Code != http.StatusOK {
		t.Fatalf("PUT doc status=%d body=%s", res.Code, res.Body.String())
	}
	res = f.do(t, f.api(http.MethodGet, "/api/documents/rules", ""))
	var rulesResp struct {
		Rules []documents.Rule `json:"rules"`
	}
	_ = json.Unmarshal(res.Body.Bytes(), &rulesResp)
	if res.Code != http.StatusOK || len(rulesResp.Rules) != 1 {
		t.Fatalf("expected 1 learned rule, status=%d rules=%+v", res.Code, rulesResp.Rules)
	}
	ruleID := rulesResp.Rules[0].ID
	res = f.do(t, f.api(http.MethodPut, "/api/documents/rules/"+ruleID, `{"match_sender":"PowerCo","set_doc_type":"Invoice","set_sender":"PowerCo AG","add_tags":["power","utilities"]}`))
	if res.Code != http.StatusOK || !strings.Contains(res.Body.String(), "utilities") {
		t.Fatalf("update rule failed: status=%d body=%s", res.Code, res.Body.String())
	}
	res = f.do(t, f.api(http.MethodDelete, "/api/documents/rules/"+ruleID, ""))
	if res.Code != http.StatusNoContent {
		t.Fatalf("delete rule status=%d", res.Code)
	}
}

func TestDocumentsRawUploadInvalidUTF8NameAndICSExport(t *testing.T) {
	f := newDocFixture(t)
	badQuery := strings.Repeat("%80", 80) + ".txt"
	req := f.api(http.MethodPost, "/api/documents?name="+badQuery, "Invoice\nFrom: PowerCo\nDate: 2025-03-10\nDue by: 2025-03-25\n")
	req.Header.Set("Content-Type", "application/octet-stream")

	res := f.do(t, req)
	if res.Code != http.StatusCreated {
		t.Fatalf("raw upload status=%d body=%s", res.Code, res.Body.String())
	}
	var up struct {
		Document documents.Document `json:"document"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &up); err != nil {
		t.Fatalf("decode upload response: %v", err)
	}
	if !utf8.ValidString(up.Document.OrigName) || !utf8.ValidString(up.Document.Title) {
		t.Fatalf("expected valid UTF-8 metadata, got orig=%q title=%q", up.Document.OrigName, up.Document.Title)
	}

	icsRes := f.do(t, f.api(http.MethodGet, "/api/documents/deadlines.ics", ""))
	if icsRes.Code != http.StatusOK {
		t.Fatalf("deadlines.ics status=%d body=%s", icsRes.Code, icsRes.Body.String())
	}
	body := icsRes.Body.String()
	if !utf8.ValidString(body) || !strings.HasSuffix(body, "\r\n") || !strings.Contains(body, "END:VCALENDAR\r\n") {
		t.Fatalf("unexpected ICS export body:\n%s", body)
	}
}
