// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"runtime"
	"sync/atomic"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

type stubPDFTool struct {
	pages   int
	renders atomic.Int32
}

func (p *stubPDFTool) Parse(_ context.Context, kind parseclient.Kind, _ []byte) (*parseclient.Result, error) {
	if kind != parseclient.PDF {
		return nil, parseclient.ErrNoSandbox
	}
	pages := make([]parseclient.Page, p.pages)
	for i := 0; i < p.pages; i++ {
		pages[i] = parseclient.Page{N: i + 1, Text: fmt.Sprintf("Invoice page %d\nFrom: Nordstrom\nTotal: 42.00 EUR\n", i+1)}
	}
	return &parseclient.Result{Kind: string(kind), PageCount: p.pages, Pages: pages}, nil
}

func (p *stubPDFTool) RenderPDFPage(_ context.Context, _ []byte, page int, _ int) (*parseclient.RenderedPage, error) {
	if page < 1 || page > p.pages {
		return nil, fmt.Errorf("page %d out of range", page)
	}
	p.renders.Add(1)
	raw := mustTestPNG(48, 64, uint8(page*40))
	return &parseclient.RenderedPage{
		Kind:        string(parseclient.PDFRender),
		Page:        page,
		PageCount:   p.pages,
		Width:       48,
		Height:      64,
		ImageMime:   "image/png",
		ImageBase64: base64.StdEncoding.EncodeToString(raw),
		ImageData:   raw,
	}, nil
}

func mustTestPNG(w, h int, shade uint8) []byte {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	c := color.RGBA{R: shade, G: 100, B: 180, A: 255}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetRGBA(x, y, c)
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		panic(err)
	}
	return buf.Bytes()
}

func openPreviewTestStore(t *testing.T) *Store {
	t.Helper()
	st, err := Open(filepath.Join(t.TempDir(), "documents"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	return st
}

func assertFileMode(t *testing.T, path string, want os.FileMode) {
	t.Helper()
	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("stat %s: %v", path, err)
	}
	if runtime.GOOS != "windows" && info.Mode().Perm() != want {
		t.Fatalf("%s mode = %o, want %o", path, info.Mode().Perm(), want)
	}
}

func assertNotExists(t *testing.T, path string) {
	t.Helper()
	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected %s absent, err=%v", path, err)
	}
}

func TestPreviewCachePermissionsAndCleanup(t *testing.T) {
	st := openPreviewTestStore(t)
	tool := &stubPDFTool{pages: 3}
	doc, err := st.Ingest(context.Background(), "invoice.pdf", []byte("%PDF-1.4\n%sample\n"), tool)
	if err != nil {
		t.Fatal(err)
	}
	if doc.PageCount != 3 || !doc.HasPreview || doc.FileExt != "pdf" {
		t.Fatalf("unexpected PDF preview metadata: %+v", doc)
	}
	p1, err := st.Preview(context.Background(), doc.ID, tool)
	if err != nil || p1.Mime != "image/png" || !bytes.HasPrefix(p1.Data, pngHeader) {
		t.Fatalf("preview failed: prev=%+v err=%v", p1, err)
	}
	if _, err := st.Preview(context.Background(), doc.ID, tool); err != nil {
		t.Fatal(err)
	}
	if tool.renders.Load() != 1 {
		t.Fatalf("cache miss: renders=%d, want 1", tool.renders.Load())
	}
	if _, err := st.RenderPDFPage(context.Background(), doc.ID, 2, 0, tool); err != nil {
		t.Fatalf("page 2 render failed: %v", err)
	}
	if tool.renders.Load() != 2 {
		t.Fatalf("renders=%d, want 2", tool.renders.Load())
	}

	thumbsDir := filepath.Join(st.Root(), ".tona", "thumbs")
	cache1 := filepath.Join(thumbsDir, fmt.Sprintf("%s_p1_%d.png", doc.ID, PreviewMaxDim))
	cache2 := filepath.Join(thumbsDir, fmt.Sprintf("%s_p2_%d.png", doc.ID, ViewerMaxDim))
	assertFileMode(t, thumbsDir, 0o700)
	assertFileMode(t, cache1, 0o600)
	assertFileMode(t, cache2, 0o600)

	assertPageBoundsAndDeleteCleanup(t, st, doc.ID, tool, cache1, cache2)
}

func assertPageBoundsAndDeleteCleanup(t *testing.T, st *Store, docID string, tool *stubPDFTool, cache1, cache2 string) {
	t.Helper()
	if _, err := st.RenderPDFPage(context.Background(), docID, 4, 0, tool); !errors.Is(err, ErrPageOutOfRange) {
		t.Fatalf("page 4 err=%v, want ErrPageOutOfRange", err)
	}
	if _, err := st.RenderPDFPage(context.Background(), docID, 0, 0, tool); !errors.Is(err, ErrPageOutOfRange) {
		t.Fatalf("page 0 err=%v, want ErrPageOutOfRange", err)
	}
	if _, err := st.thumbCachePath("../escape", 1, 900); err == nil {
		t.Fatalf("expected traversal cache key rejected")
	}
	if err := st.Delete(docID); err != nil {
		t.Fatal(err)
	}
	assertNotExists(t, cache1)
	assertNotExists(t, cache2)
}

func TestPreviewLocalScopeDoesNotCacheAndPurgesOnLock(t *testing.T) {
	st := openPreviewTestStore(t)
	tool := &stubPDFTool{pages: 2}
	doc, err := st.Ingest(context.Background(), "private.pdf", []byte("%PDF-1.4\n%priv\n"), tool)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.Preview(context.Background(), doc.ID, tool); err != nil {
		t.Fatal(err)
	}
	cache1 := filepath.Join(st.Root(), ".tona", "thumbs", fmt.Sprintf("%s_p1_%d.png", doc.ID, PreviewMaxDim))
	assertFileMode(t, cache1, 0o600)

	if _, err := st.SetScope(doc.ID, ScopeLocal, "chatA"); err != nil {
		t.Fatal(err)
	}
	assertNotExists(t, cache1)
	if _, err := st.Preview(context.Background(), doc.ID, tool); err != nil {
		t.Fatal(err)
	}
	assertNotExists(t, cache1)
}

func TestPreviewRasterImages(t *testing.T) {
	st := openPreviewTestStore(t)
	pngBytes := mustTestPNG(32, 32, 80)
	imgDoc, err := st.Ingest(context.Background(), "receipt.png", pngBytes, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !imgDoc.HasPreview || imgDoc.FileExt != "png" || imgDoc.PageCount != 1 {
		t.Fatalf("unexpected PNG metadata: %+v", imgDoc)
	}
	prev, err := st.Preview(context.Background(), imgDoc.ID, nil)
	if err != nil || prev.Mime != "image/png" || !bytes.Equal(prev.Data, pngBytes) {
		t.Fatalf("PNG preview mismatch: prev=%+v err=%v", prev, err)
	}
	spoof, err := st.Ingest(context.Background(), "spoof.png", []byte("<html><script>alert(1)</script></html>"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.Preview(context.Background(), spoof.ID, nil); !errors.Is(err, ErrNoPreview) {
		t.Fatalf("spoofed PNG err=%v, want ErrNoPreview", err)
	}
}

func TestPreviewNonRasterFormats(t *testing.T) {
	st := openPreviewTestStore(t)
	txtDoc, err := st.Ingest(context.Background(), "notes.md", []byte("# Notes\nHello world\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if txtDoc.HasPreview || txtDoc.FileExt != "md" {
		t.Fatalf("unexpected markdown metadata: %+v", txtDoc)
	}
	if _, err := st.Preview(context.Background(), txtDoc.ID, nil); !errors.Is(err, ErrNoPreview) {
		t.Fatalf("markdown preview err=%v, want ErrNoPreview", err)
	}
	if _, err := st.RenderPDFPage(context.Background(), txtDoc.ID, 1, 0, nil); !errors.Is(err, ErrNotPDF) {
		t.Fatalf("markdown page render err=%v, want ErrNotPDF", err)
	}
}
