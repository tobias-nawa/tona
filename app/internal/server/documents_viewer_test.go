// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

type stubServerPDF struct{ pages int }

func (p stubServerPDF) Parse(_ context.Context, kind parseclient.Kind, _ []byte) (*parseclient.Result, error) {
	if kind != parseclient.PDF {
		return nil, parseclient.ErrNoSandbox
	}
	pages := make([]parseclient.Page, p.pages)
	for i := 0; i < p.pages; i++ {
		pages[i] = parseclient.Page{N: i + 1, Text: fmt.Sprintf("Invoice page %d\nFrom: Nordstrom\nTotal: 99.00 EUR\n", i+1)}
	}
	return &parseclient.Result{Kind: string(kind), PageCount: p.pages, Pages: pages}, nil
}

func (p stubServerPDF) RenderPDFPage(_ context.Context, _ []byte, page int, _ int) (*parseclient.RenderedPage, error) {
	if page < 1 || page > p.pages {
		return nil, fmt.Errorf("page %d out of range", page)
	}
	raw := makeTinyPNG(uint8(page * 50))
	return &parseclient.RenderedPage{
		Kind:        string(parseclient.PDFRender),
		Page:        page,
		PageCount:   p.pages,
		Width:       32,
		Height:      44,
		ImageMime:   "image/png",
		ImageBase64: base64.StdEncoding.EncodeToString(raw),
		ImageData:   raw,
	}, nil
}

func makeTinyPNG(shade uint8) []byte {
	img := image.NewRGBA(image.Rect(0, 0, 32, 44))
	c := color.RGBA{R: shade, G: 112, B: 168, A: 255}
	for y := 0; y < 44; y++ {
		for x := 0; x < 32; x++ {
			img.SetRGBA(x, y, c)
		}
	}
	var buf bytes.Buffer
	_ = png.Encode(&buf, img)
	return buf.Bytes()
}

func newDocViewerFixture(t *testing.T) *fixture {
	t.Helper()
	f := newFixture(t, "http://127.0.0.1:8662", "")
	docs, err := documents.Open(filepath.Join(t.TempDir(), "documents"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = docs.Close() })
	pdf := stubServerPDF{pages: 2}
	f.cfg.Documents = docs
	f.cfg.Parser = pdf
	f.cfg.PDFRenderer = pdf
	f.h = New(f.cfg)
	f.login(t)
	return f
}

func newImgSubresourceReq(f *fixture, path, site, dest string) *http.Request {
	req := f.api(http.MethodGet, path, "")
	req.Header.Del(apiHeader)
	req.Header.Set("Sec-Fetch-Site", site)
	req.Header.Set("Sec-Fetch-Dest", dest)
	return req
}

func TestDocumentPreviewPagesAndGuard(t *testing.T) {
	f := newDocViewerFixture(t)
	pdfDoc := mustUploadDoc(t, f, "invoice-2026.pdf", "%PDF-1.4\n%valid\n")
	txtDoc := mustUploadDoc(t, f, "readme.md", "# Readme\nPlain markdown note.\n")

	res := f.do(t, f.api(http.MethodGet, "/api/documents/"+pdfDoc.ID, ""))
	if res.Code != http.StatusOK {
		t.Fatalf("get pdf doc status=%d", res.Code)
	}
	var detail struct {
		Document documents.Document `json:"document"`
	}
	_ = json.Unmarshal(res.Body.Bytes(), &detail)
	if detail.Document.PageCount != 2 || !detail.Document.HasPreview || detail.Document.FileExt != "pdf" {
		t.Fatalf("unexpected pdf detail meta: %+v", detail.Document)
	}

	// Browser <img> request (same-origin + Sec-Fetch-Dest: image, NO X-Tona-App) works for /preview and /page/{n}.
	res = f.do(t, newImgSubresourceReq(f, "/api/documents/"+pdfDoc.ID+"/preview", "same-origin", "image"))
	if res.Code != http.StatusOK || res.Header().Get("Content-Type") != "image/png" ||
		res.Header().Get("X-Content-Type-Options") != "nosniff" {
		t.Fatalf("img preview failed: code=%d ct=%q", res.Code, res.Header().Get("Content-Type"))
	}
	assertPreviewGuardAndPageErrors(t, f, pdfDoc.ID, txtDoc.ID)
}

func assertPreviewGuardAndPageErrors(t *testing.T, f *fixture, pdfID, txtID string) {
	t.Helper()
	if r := f.do(t, newImgSubresourceReq(f, "/api/documents/"+pdfID+"/preview", "cross-site", "image")); r.Code != http.StatusForbidden {
		t.Fatalf("cross-site img preview = %d, want 403", r.Code)
	}
	if r := f.do(t, newImgSubresourceReq(f, "/api/documents/"+pdfID+"/preview", "same-origin", "document")); r.Code != http.StatusForbidden {
		t.Fatalf("document-dest preview without header = %d, want 403", r.Code)
	}
	if r := f.do(t, f.api(http.MethodGet, "/api/documents/"+txtID+"/preview", "")); r.Code != http.StatusNoContent {
		t.Fatalf("markdown preview = %d, want 204", r.Code)
	}
	if r := f.do(t, newImgSubresourceReq(f, "/api/documents/"+pdfID+"/page/2", "same-origin", "image")); r.Code != http.StatusOK || r.Header().Get("Content-Type") != "image/png" {
		t.Fatalf("page 2 failed: code=%d ct=%q", r.Code, r.Header().Get("Content-Type"))
	}
	if r := f.do(t, f.api(http.MethodGet, "/api/documents/"+pdfID+"/page/3", "")); r.Code != http.StatusNotFound {
		t.Fatalf("page 3 = %d, want 404", r.Code)
	}
	if r := f.do(t, f.api(http.MethodGet, "/api/documents/"+pdfID+"/page/0", "")); r.Code != http.StatusBadRequest {
		t.Fatalf("page 0 = %d, want 400", r.Code)
	}
	if r := f.do(t, f.api(http.MethodGet, "/api/documents/"+txtID+"/page/1", "")); r.Code != http.StatusBadRequest {
		t.Fatalf("non-pdf page = %d, want 400", r.Code)
	}
}

func TestDocumentDownloadAndThumbCleanup(t *testing.T) {
	f := newDocViewerFixture(t)
	pdfDoc := mustUploadDoc(t, f, "invoice-2026.pdf", "%PDF-1.4\n%valid\n")
	if r := f.do(t, f.api(http.MethodGet, "/api/documents/"+pdfDoc.ID+"/preview", "")); r.Code != http.StatusOK {
		t.Fatalf("preview status=%d", r.Code)
	}
	if r := f.do(t, newImgSubresourceReq(f, "/api/documents/"+pdfDoc.ID+"/download", "same-origin", "image")); r.Code != http.StatusForbidden {
		t.Fatalf("download without X-Tona-App = %d, want 403", r.Code)
	}
	dl := f.do(t, f.api(http.MethodGet, "/api/documents/"+pdfDoc.ID+"/download", ""))
	if dl.Code != http.StatusOK || dl.Header().Get("X-Content-Type-Options") != "nosniff" ||
		!strings.Contains(dl.Header().Get("Content-Disposition"), `attachment; filename="invoice-2026.pdf"`) ||
		dl.Body.String() != "%PDF-1.4\n%valid\n" {
		t.Fatalf("download mismatch: code=%d cd=%q body=%q", dl.Code, dl.Header().Get("Content-Disposition"), dl.Body.String())
	}

	thumbPath := filepath.Join(f.cfg.Documents.Root(), ".tona", "thumbs", fmt.Sprintf("%s_p1_%d.png", pdfDoc.ID, documents.PreviewMaxDim))
	if _, err := os.Stat(thumbPath); err != nil {
		t.Fatalf("expected thumb cached before delete: %v", err)
	}
	if del := f.do(t, f.api(http.MethodDelete, "/api/documents/"+pdfDoc.ID, "")); del.Code != http.StatusNoContent {
		t.Fatalf("delete status=%d", del.Code)
	}
	if _, err := os.Stat(thumbPath); !os.IsNotExist(err) {
		t.Fatalf("expected thumb purged on delete, err=%v", err)
	}
}

func TestDocumentViewerScopeLocalIsolation(t *testing.T) {
	f := newDocViewerFixture(t)
	pdfDoc := mustUploadDoc(t, f, "secret-contract.pdf", "%PDF-1.4\n%secret\n")
	res := f.do(t, f.api(http.MethodPatch, "/api/documents/"+pdfDoc.ID+"/scope", `{"scope":"local","scope_owner":"chatA"}`))
	if res.Code != http.StatusOK {
		t.Fatalf("set scope status=%d", res.Code)
	}
	for _, path := range []string{
		"/api/documents/" + pdfDoc.ID + "/preview?owner=chatB",
		"/api/documents/" + pdfDoc.ID + "/page/1?owner=chatB",
		"/api/documents/" + pdfDoc.ID + "/download?owner=chatB",
	} {
		if r := f.do(t, f.api(http.MethodGet, path, "")); r.Code != http.StatusNotFound {
			t.Fatalf("GET %s = %d, want 404", path, r.Code)
		}
	}
	if r := f.do(t, f.api(http.MethodGet, "/api/documents/"+pdfDoc.ID+"/preview?owner=chatA", "")); r.Code != http.StatusOK {
		t.Fatalf("owner preview = %d, want 200", r.Code)
	}
	if r := f.do(t, f.api(http.MethodGet, "/api/documents/"+pdfDoc.ID+"/page/1?owner=chatA", "")); r.Code != http.StatusOK {
		t.Fatalf("owner page 1 = %d, want 200", r.Code)
	}
	thumbsDir := filepath.Join(f.cfg.Documents.Root(), ".tona", "thumbs")
	if entries, err := os.ReadDir(thumbsDir); err == nil && len(entries) > 0 {
		t.Fatalf("scope=local document left %d files in .tona/thumbs/", len(entries))
	}
}
