// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/base64"
	"encoding/json"
	"net/http"
	"path/filepath"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/index"
)

func newDocFixture(t *testing.T) *fixture {
	t.Helper()
	f := newFixture(t, "http://127.0.0.1:8662", "")
	docs, err := documents.Open(filepath.Join(t.TempDir(), "documents"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = docs.Close() })
	f.cfg.Documents = docs
	f.h = New(f.cfg)
	f.login(t)
	return f
}

func mustUploadDoc(t *testing.T, f *fixture, name, text string) documents.Document {
	t.Helper()
	payload, _ := json.Marshal(map[string]string{
		"filename":       name,
		"content_base64": base64.StdEncoding.EncodeToString([]byte(text)),
	})
	res := f.do(t, f.api(http.MethodPost, "/api/documents", string(payload)))
	if res.Code != http.StatusCreated {
		t.Fatalf("upload status=%d body=%s", res.Code, res.Body.String())
	}
	var up struct {
		Document documents.Document `json:"document"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &up); err != nil {
		t.Fatal(err)
	}
	return up.Document
}

func TestDocumentsUploadListAndSettings(t *testing.T) {
	f := newDocFixture(t)
	raw := "Invoice March 2025\nFrom: Stadtwerke\nDate: 2025-03-14\nTotal: 148.50 EUR\nDue by: 2025-03-31\n"
	doc := mustUploadDoc(t, f, "bill.txt", raw)
	if doc.State != documents.StateFiled || doc.Amount != "148.50" || doc.Folder != "Invoices/Stadtwerke" {
		t.Fatalf("unexpected uploaded doc: %+v", doc)
	}

	res := f.do(t, f.api(http.MethodGet, "/api/documents?view=all", ""))
	if res.Code != http.StatusOK {
		t.Fatalf("list status=%d", res.Code)
	}
	var listed struct {
		Documents []documents.Document `json:"documents"`
		Counts    documents.Counts     `json:"counts"`
		Folders   []string             `json:"folders"`
		Settings  documents.Settings   `json:"settings"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &listed); err != nil {
		t.Fatal(err)
	}
	if len(listed.Documents) != 1 || listed.Counts.All != 1 || !listed.Settings.AutoFileWhenSure || len(listed.Folders) < 2 {
		t.Fatalf("unexpected list response: %+v", listed)
	}

	res = f.do(t, f.api(http.MethodPatch, "/api/documents/settings", `{"auto_file_when_sure":false,"watch_folders":[]}`))
	if res.Code != http.StatusOK {
		t.Fatalf("settings status=%d body=%s", res.Code, res.Body.String())
	}
}

func TestDocumentsPatchFileUndoAndDelete(t *testing.T) {
	f := newDocFixture(t)
	_ = f.do(t, f.api(http.MethodPatch, "/api/documents/settings", `{"auto_file_when_sure":false}`))
	doc := mustUploadDoc(t, f, "bill.txt", "Invoice\nFrom: PowerCo\nDate: 2025-03-14\nTotal: 50.00 EUR\n")
	id := doc.ID

	res := f.do(t, f.api(http.MethodPatch, "/api/documents/"+id, `{"title":"March Power Bill","tags":["invoice","home"]}`))
	if res.Code != http.StatusOK {
		t.Fatalf("patch status=%d body=%s", res.Code, res.Body.String())
	}
	res = f.do(t, f.api(http.MethodPost, "/api/documents/"+id+"/file", `{}`))
	if res.Code != http.StatusOK {
		t.Fatalf("file status=%d body=%s", res.Code, res.Body.String())
	}
	res = f.do(t, f.api(http.MethodPost, "/api/documents/"+id+"/undo", `{}`))
	if res.Code != http.StatusOK {
		t.Fatalf("undo status=%d body=%s", res.Code, res.Body.String())
	}
	res = f.do(t, f.api(http.MethodGet, "/api/documents/"+id, ""))
	if res.Code != http.StatusOK {
		t.Fatalf("get status=%d", res.Code)
	}
	var got struct {
		Document documents.Document  `json:"document"`
		Versions []documents.Version `json:"versions"`
	}
	_ = json.Unmarshal(res.Body.Bytes(), &got)
	if got.Document.State != documents.StateNeedsYou || len(got.Document.Pages) != 1 || len(got.Versions) < 4 {
		t.Fatalf("unexpected detail: state=%q pages=%d versions=%d", got.Document.State, len(got.Document.Pages), len(got.Versions))
	}
	res = f.do(t, f.api(http.MethodDelete, "/api/documents/"+id, ""))
	if res.Code != http.StatusNoContent {
		t.Fatalf("delete status=%d", res.Code)
	}
}

func TestDocumentsSchemasAPI(t *testing.T) {
	f := newDocFixture(t)
	res := f.do(t, f.api(http.MethodGet, "/api/documents/schemas", ""))
	if res.Code != http.StatusOK {
		t.Fatalf("schemas GET status=%d", res.Code)
	}
	var schResp struct {
		Schemas []documents.TypeSchema `json:"schemas"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &schResp); err != nil || len(schResp.Schemas) < 5 {
		t.Fatalf("unexpected schemas: %+v err=%v", schResp, err)
	}
	schResp.Schemas = append(schResp.Schemas, documents.TypeSchema{
		DocType: "Insurance",
		Fields:  []documents.FieldSpec{{Key: "insurer", Label: "Insurer", Kind: documents.KindText, Required: true}},
	})
	body, _ := json.Marshal(map[string]any{"schemas": schResp.Schemas})
	res = f.do(t, f.api(http.MethodPut, "/api/documents/schemas", string(body)))
	if res.Code != http.StatusOK {
		t.Fatalf("schemas PUT status=%d body=%s", res.Code, res.Body.String())
	}
}

func TestDocumentsFieldsAndUnifiedSearch(t *testing.T) {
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

	d1 := mustUploadDoc(t, f, "jan.txt", "Invoice RE-2025-101\nFrom: Stadtwerke\nDate: 2025-01-10\nTotal: 100,50 EUR\n\fSonderklausel Photovoltaik99\n")
	_ = mustUploadDoc(t, f, "feb.txt", "Invoice RE-2025-102\nFrom: Stadtwerke\nDate: 2025-02-10\nTotal: 99,50 EUR\n")

	res := f.do(t, f.api(http.MethodGet, "/api/documents/fields?type=Invoice&sender=Stadtwerke&key=amount&grounded=true", ""))
	if res.Code != http.StatusOK {
		t.Fatalf("fields query status=%d body=%s", res.Code, res.Body.String())
	}
	var qResp struct {
		Rows      []documents.FieldRow     `json:"rows"`
		Aggregate documents.FieldAggregate `json:"aggregate"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &qResp); err != nil {
		t.Fatal(err)
	}
	if len(qResp.Rows) != 2 || qResp.Aggregate.Count != 2 || qResp.Aggregate.Sum != 200.0 {
		t.Fatalf("unexpected fields query response: %+v", qResp)
	}

	res = f.do(t, f.api(http.MethodGet, "/api/search?kinds=document&q=Photovoltaik99", ""))
	var sResp struct {
		Hits []index.Hit `json:"hits"`
	}
	_ = json.Unmarshal(res.Body.Bytes(), &sResp)
	if res.Code != http.StatusOK || len(sResp.Hits) != 1 || sResp.Hits[0].Src != d1.ID || sResp.Hits[0].Page != 2 {
		t.Fatalf("unexpected document search hits (code=%d): %+v", res.Code, sResp.Hits)
	}
	if del := f.do(t, f.api(http.MethodDelete, "/api/documents/"+d1.ID, "")); del.Code != http.StatusNoContent {
		t.Fatalf("delete status=%d", del.Code)
	}
	res = f.do(t, f.api(http.MethodGet, "/api/search?kinds=document&q=Photovoltaik99", ""))
	_ = json.Unmarshal(res.Body.Bytes(), &sResp)
	if len(sResp.Hits) != 0 {
		t.Fatalf("expected 0 hits after delete, got %+v", sResp.Hits)
	}
}

func TestDocumentRawBinaryUploadAndSettingsPreserveWatchFolders(t *testing.T) {
	f := newDocFixture(t)

	// Raw binary upload (application/octet-stream) works without base64 JSON bloat.
	req := f.api(http.MethodPost, "/api/documents?name=raw-invoice.txt", "Invoice 2026-01\nFrom: Nordic Power\nTotal: 89.00 EUR\n")
	req.Header.Set("Content-Type", "application/octet-stream")
	res := f.do(t, req)
	if res.Code != http.StatusCreated {
		t.Fatalf("raw binary upload status=%d body=%s", res.Code, res.Body.String())
	}
	var up struct {
		Document documents.Document `json:"document"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &up); err != nil {
		t.Fatal(err)
	}
	if up.Document.OrigName != "raw-invoice.txt" || up.Document.ID == "" {
		t.Fatalf("unexpected raw uploaded doc: %+v", up.Document)
	}

	// Configure watch_folders, then toggle auto_file_when_sure without sending watch_folders.
	res = f.do(t, f.api(http.MethodPatch, "/api/documents/settings", `{"auto_file_when_sure":false,"watch_folders":["/tmp/inbox-a","/tmp/inbox-b"]}`))
	if res.Code != http.StatusOK {
		t.Fatalf("seed settings status=%d body=%s", res.Code, res.Body.String())
	}
	res = f.do(t, f.api(http.MethodPatch, "/api/documents/settings", `{"auto_file_when_sure":true}`))
	if res.Code != http.StatusOK {
		t.Fatalf("toggle settings status=%d body=%s", res.Code, res.Body.String())
	}
	var stResp struct {
		Settings documents.Settings `json:"settings"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &stResp); err != nil {
		t.Fatal(err)
	}
	if !stResp.Settings.AutoFileWhenSure {
		t.Fatalf("auto_file_when_sure = false, want true")
	}
	if len(stResp.Settings.WatchFolders) != 2 || stResp.Settings.WatchFolders[0] != "/tmp/inbox-a" {
		t.Fatalf("watch_folders wiped on auto-file toggle: %+v", stResp.Settings.WatchFolders)
	}
}
