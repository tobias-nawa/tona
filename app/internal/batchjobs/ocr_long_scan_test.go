// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package batchjobs

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

// longScanParser answers a parse with 20 scanned pages without images (a result caps the images it carries) and
// renders each page on request.
type longScanParser struct {
	mu    sync.Mutex
	pages map[int]int // page -> longest edge asked for
}

func (p *longScanParser) Parse(context.Context, parseclient.Kind, []byte) (*parseclient.Result, error) {
	pages := make([]parseclient.Page, 20)
	for i := range pages {
		pages[i] = parseclient.Page{N: i + 1, NeedsOCR: true}
	}
	return &parseclient.Result{Kind: "pdf", PageCount: len(pages), Pages: pages}, nil
}

func (p *longScanParser) RenderPDFPage(_ context.Context, _ []byte, page, maxDim int) (*parseclient.RenderedPage, error) {
	p.mu.Lock()
	p.pages[page] = maxDim
	p.mu.Unlock()
	return &parseclient.RenderedPage{Kind: "pdf-render", Page: page, ImageMime: "image/png", ImageData: []byte{0x89, 'P', 'N', 'G'}}, nil
}

type pageTextOCR struct {
	mu   sync.Mutex
	seen map[int]bool
}

func (o *pageTextOCR) OCRPage(_ context.Context, _ string, _ []byte, page int) (*engine.OCRResult, error) {
	o.mu.Lock()
	o.seen[page] = true
	o.mu.Unlock()
	return &engine.OCRResult{Page: page, Blocks: []engine.OCRBlock{{Type: "text", BBox: [4]float64{0.1, 0.1, 0.9, 0.2}, Content: fmt.Sprintf("Page %d", page)}}}, nil
}

func TestTwentyPageScanIsReadWhole(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "scan.pdf"), []byte("%PDF-1.4\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	parser := &longScanParser{pages: map[int]int{}}
	ocr := &pageTextOCR{seen: map[int]bool{}}
	proc := &Processor{Parser: parser, OCR: ocr}
	pages, degraded, err := proc.readPages(context.Background(), dir, "scan.pdf")
	if err != nil || degraded || len(pages) != 20 {
		t.Fatalf("pages=%d degraded=%v err=%v", len(pages), degraded, err)
	}
	for n := 1; n <= 20; n++ {
		if !ocr.seen[n] || parser.pages[n] != parseclient.OCRRenderDim || !strings.Contains(pages[n-1].Text, fmt.Sprintf("Page %d", n)) {
			t.Errorf("page %d: read=%v render edge=%d text=%q", n, ocr.seen[n], parser.pages[n], pages[n-1].Text)
		}
	}
}
