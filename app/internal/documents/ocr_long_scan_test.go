// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

// renderingParser is a parser that also renders single pages, like tona-parse: its parse result carries no page images
// (a result caps the images it holds, so the later pages of a long scan come without one).
type renderingParser struct {
	fakeParser
	mu    sync.Mutex
	dims  []int
	image []byte
}

func (r *renderingParser) RenderPDFPage(_ context.Context, _ []byte, page, maxDim int) (*parseclient.RenderedPage, error) {
	r.mu.Lock()
	r.dims = append(r.dims, maxDim)
	r.mu.Unlock()
	return &parseclient.RenderedPage{Kind: "pdf-render", Page: page, ImageMime: "image/png", ImageData: r.image}, nil
}

func TestTwentyPageScanReachesTheReaderWhole(t *testing.T) {
	const pageCount = 20
	var mu sync.Mutex
	seen := map[int]bool{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Image string `json:"image"`
			Page  int    `json:"page"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		if r.URL.Path != "/v1/ocr" || !strings.HasPrefix(req.Image, "data:image/png;base64,") {
			http.Error(w, "unexpected request", http.StatusBadRequest)
			return
		}
		mu.Lock()
		seen[req.Page] = true
		mu.Unlock()
		text := fmt.Sprintf("Page %d of the long scan", req.Page)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"model": "mineru-2.5-pro", "page": req.Page, "width": 1654, "height": 2339, "markdown": text,
			"blocks": []map[string]any{{"type": "text", "bbox": []float64{0.1, 0.1, 0.9, 0.2}, "angle": 0, "content": text, "merge_prev": false}},
		})
	}))
	defer srv.Close()
	eng, err := engine.New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	st, err := Open(filepath.Join(t.TempDir(), "docs"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	st.OCR = &ModelOCR{Client: eng}

	pages := make([]parseclient.Page, pageCount)
	for i := range pages {
		pages[i] = parseclient.Page{N: i + 1, Width: 595, Height: 842, NeedsOCR: true}
	}
	parser := &renderingParser{fakeParser: fakeParser{res: &parseclient.Result{Kind: "pdf", PageCount: pageCount, Pages: pages}}, image: testPNGBytes(t)}
	doc, err := st.Ingest(context.Background(), "long-scan.pdf", []byte("%PDF-1.4\n"), parser)
	if err != nil {
		t.Fatal(err)
	}
	if doc.OCRStatus != OCRStatusCompleted || len(doc.Pages) != pageCount {
		t.Fatalf("ocr_status=%q pages=%d, want %q and %d", doc.OCRStatus, len(doc.Pages), OCRStatusCompleted, pageCount)
	}
	for n := 1; n <= pageCount; n++ {
		if !seen[n] {
			t.Errorf("page %d never reached /v1/ocr", n)
		}
	}
	if !strings.Contains(doc.Pages[pageCount-1].Text, "Page 20 of the long scan") {
		t.Errorf("the last page was not read: %q", doc.Pages[pageCount-1].Text)
	}
	if len(parser.dims) != pageCount {
		t.Fatalf("%d page renders, want %d", len(parser.dims), pageCount)
	}
	for _, d := range parser.dims {
		if d != parseclient.OCRRenderDim {
			t.Fatalf("a page was rendered with a longest edge of %d, want %d", d, parseclient.OCRRenderDim)
		}
	}
}

func TestOCRRenderDimIsA4At200DPI(t *testing.T) {
	// 297 mm at 200 DPI; the sandbox scales an A4 page to 1654 x 2339 px at this edge (parse/internal/pdf render_test)
	mm := 297.0
	if want := int(mm/25.4*200.0 + 0.5); parseclient.OCRRenderDim != want {
		t.Fatalf("OCRRenderDim = %d, want %d", parseclient.OCRRenderDim, want)
	}
}
