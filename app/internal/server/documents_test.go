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
	if doc.State != documents.StateNeedsYou || doc.Amount != "148.50" {
		t.Fatalf("unexpected uploaded doc: %+v", doc)
	}

	res := f.do(t, f.api(http.MethodGet, "/api/documents?view=inbox", ""))
	if res.Code != http.StatusOK {
		t.Fatalf("list status=%d", res.Code)
	}
	var listed struct {
		Documents []documents.Document `json:"documents"`
		Counts    documents.Counts     `json:"counts"`
		Settings  documents.Settings   `json:"settings"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &listed); err != nil {
		t.Fatal(err)
	}
	if len(listed.Documents) != 1 || listed.Counts.Inbox != 1 || listed.Settings.AutoFileWhenSure {
		t.Fatalf("unexpected list response: %+v", listed)
	}

	res = f.do(t, f.api(http.MethodPatch, "/api/documents/settings", `{"auto_file_when_sure":true,"watch_folders":[]}`))
	if res.Code != http.StatusOK {
		t.Fatalf("settings status=%d body=%s", res.Code, res.Body.String())
	}
}

func TestDocumentsPatchFileUndoAndDelete(t *testing.T) {
	f := newDocFixture(t)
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
