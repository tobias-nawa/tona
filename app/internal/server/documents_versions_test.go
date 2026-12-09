// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"bytes"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/documents"
)

func newMultipartVersionReq(t *testing.T, f *fixture, path, fieldFile, content, note string) *http.Request {
	t.Helper()
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	if note != "" {
		_ = mw.WriteField("note", note)
	}
	fw, err := mw.CreateFormFile("file", fieldFile)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.WriteString(fw, content); err != nil {
		t.Fatal(err)
	}
	if err := mw.Close(); err != nil {
		t.Fatal(err)
	}
	req := f.api(http.MethodPost, path, "")
	req.Body = io.NopCloser(&buf)
	req.ContentLength = int64(buf.Len())
	req.Header.Set("Content-Type", mw.FormDataContentType())
	return req
}

func TestDocumentVersionsEndpointsMultipartPreviewRestoreSplit(t *testing.T) {
	f := newDocViewerFixture(t)
	v1Body := "%PDF-1.4\n%version-1\n"
	v2Body := "%PDF-1.4\n%version-2\n"
	doc := mustUploadDoc(t, f, "policy-v1.pdf", v1Body)

	assertMultipartVersionUploadAndList(t, f, doc.ID, v2Body)
	assertVersionDownloadAndPreview(t, f, doc.ID, v1Body)
	assertVersionRestoreAndSplit(t, f, doc.ID)
}

func assertMultipartVersionUploadAndList(t *testing.T, f *fixture, docID, v2Body string) {
	t.Helper()
	upReq := newMultipartVersionReq(t, f, "/api/documents/"+docID+"/versions", "policy-v2.pdf", v2Body, "Updated clauses")
	res := f.do(t, upReq)
	if res.Code != http.StatusCreated {
		t.Fatalf("POST /versions status=%d body=%s", res.Code, res.Body.String())
	}
	var upOut struct {
		Document documents.Document      `json:"document"`
		Versions []documents.FileVersion `json:"versions"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &upOut); err != nil {
		t.Fatal(err)
	}
	if upOut.Document.VersionCount != 2 || len(upOut.Versions) != 2 || upOut.Versions[0].VersionNum != 2 {
		t.Fatalf("unexpected upload response: doc=%+v vers=%+v", upOut.Document, upOut.Versions)
	}
	listRes := f.do(t, f.api(http.MethodGet, "/api/documents/"+docID+"/versions", ""))
	if listRes.Code != http.StatusOK {
		t.Fatalf("GET /versions status=%d", listRes.Code)
	}
	var listOut struct {
		Versions     []documents.FileVersion `json:"versions"`
		VersionCount int                     `json:"version_count"`
	}
	_ = json.Unmarshal(listRes.Body.Bytes(), &listOut)
	if listOut.VersionCount != 2 || len(listOut.Versions) != 2 || !listOut.Versions[0].IsCurrent || listOut.Versions[1].IsCurrent {
		t.Fatalf("unexpected GET /versions: %+v", listOut)
	}
}

func assertVersionDownloadAndPreview(t *testing.T, f *fixture, docID, v1Body string) {
	t.Helper()
	dl := f.do(t, f.api(http.MethodGet, "/api/documents/"+docID+"/versions/1/download", ""))
	if dl.Code != http.StatusOK || dl.Header().Get("X-Content-Type-Options") != "nosniff" ||
		!strings.Contains(dl.Header().Get("Content-Disposition"), `attachment; filename="policy-v1.pdf"`) ||
		dl.Body.String() != v1Body {
		t.Fatalf("v1 download mismatch: code=%d cd=%q body=%q", dl.Code, dl.Header().Get("Content-Disposition"), dl.Body.String())
	}
	prev := f.do(t, newImgSubresourceReq(f, "/api/documents/"+docID+"/versions/1/preview", "same-origin", "image"))
	if prev.Code != http.StatusOK || prev.Header().Get("Content-Type") != "image/png" ||
		prev.Header().Get("X-Content-Type-Options") != "nosniff" {
		t.Fatalf("v1 img preview failed: code=%d ct=%q", prev.Code, prev.Header().Get("Content-Type"))
	}
	if bad := f.do(t, newImgSubresourceReq(f, "/api/documents/"+docID+"/versions/1/preview", "cross-site", "image")); bad.Code != http.StatusForbidden {
		t.Fatalf("cross-site v1 preview = %d, want 403", bad.Code)
	}
}

func assertVersionRestoreAndSplit(t *testing.T, f *fixture, docID string) {
	t.Helper()
	restRes := f.do(t, f.api(http.MethodPost, "/api/documents/"+docID+"/versions/1/restore", `{}`))
	if restRes.Code != http.StatusOK {
		t.Fatalf("POST /restore status=%d body=%s", restRes.Code, restRes.Body.String())
	}
	var restOut struct {
		Document documents.Document      `json:"document"`
		Versions []documents.FileVersion `json:"versions"`
	}
	_ = json.Unmarshal(restRes.Body.Bytes(), &restOut)
	if restOut.Document.VersionCount != 3 || len(restOut.Versions) != 3 {
		t.Fatalf("unexpected restore result: %+v", restOut)
	}
	splitRes := f.do(t, f.api(http.MethodPost, "/api/documents/"+docID+"/versions/3/split", `{}`))
	if splitRes.Code != http.StatusCreated {
		t.Fatalf("POST /split status=%d body=%s", splitRes.Code, splitRes.Body.String())
	}
	var splitOut struct {
		Document documents.Document `json:"document"`
		Parent   documents.Document `json:"parent"`
	}
	_ = json.Unmarshal(splitRes.Body.Bytes(), &splitOut)
	if splitOut.Document.ID == "" || splitOut.Document.ID == docID || splitOut.Parent.VersionCount != 2 {
		t.Fatalf("unexpected split result: %+v", splitOut)
	}
}

func TestDocumentVersionsScopeLocalIsolationAPI(t *testing.T) {
	f := newDocViewerFixture(t)
	doc := mustUploadDoc(t, f, "private-spec-v1.pdf", "%PDF-1.4\n%secret-v1\n")
	if r := f.do(t, f.api(http.MethodPatch, "/api/documents/"+doc.ID+"/scope", `{"scope":"local","scope_owner":"chatA"}`)); r.Code != http.StatusOK {
		t.Fatalf("set scope status=%d", r.Code)
	}

	if r := f.do(t, newMultipartVersionReq(t, f, "/api/documents/"+doc.ID+"/versions?owner=chatB", "private-spec-v2.pdf", "%PDF-1.4\n%v2\n", "")); r.Code != http.StatusNotFound {
		t.Fatalf("mismatched owner upload = %d, want 404", r.Code)
	}
	if r := f.do(t, f.api(http.MethodGet, "/api/documents/"+doc.ID+"/versions?owner=chatB", "")); r.Code != http.StatusNotFound {
		t.Fatalf("mismatched owner list = %d, want 404", r.Code)
	}
	if r := f.do(t, newMultipartVersionReq(t, f, "/api/documents/"+doc.ID+"/versions?owner=chatA", "private-spec-v2.pdf", "%PDF-1.4\n%v2\n", "Owner revision")); r.Code != http.StatusCreated {
		t.Fatalf("owner upload = %d, want 201 (%s)", r.Code, r.Body.String())
	}
	if r := f.do(t, f.api(http.MethodGet, "/api/documents/"+doc.ID+"/versions/1/preview?owner=chatB", "")); r.Code != http.StatusNotFound {
		t.Fatalf("mismatched owner v1 preview = %d, want 404", r.Code)
	}
	if r := f.do(t, f.api(http.MethodGet, "/api/documents/"+doc.ID+"/versions/1/preview?owner=chatA", "")); r.Code != http.StatusOK {
		t.Fatalf("owner v1 preview = %d, want 200", r.Code)
	}
	if r := f.do(t, f.api(http.MethodGet, "/api/documents/"+doc.ID+"/versions/1/download?owner=chatB", "")); r.Code != http.StatusNotFound {
		t.Fatalf("mismatched owner v1 download = %d, want 404", r.Code)
	}
}
