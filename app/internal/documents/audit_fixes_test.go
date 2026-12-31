// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

func TestOpenSpecialCharsInPathPreservesPragmas(t *testing.T) {
	dir := filepath.Join(t.TempDir(), specialDirName("docs"))
	st, err := Open(dir)
	if err != nil {
		t.Fatalf("Open(%q): %v", dir, err)
	}
	defer st.Close()
	var mode string
	if err := st.db.QueryRow(`PRAGMA journal_mode`).Scan(&mode); err != nil || strings.ToLower(mode) != "wal" {
		t.Fatalf("journal_mode = %q err=%v; want wal", mode, err)
	}
	var busy int
	if err := st.db.QueryRow(`PRAGMA busy_timeout`).Scan(&busy); err != nil || busy != 5000 {
		t.Fatalf("busy_timeout = %d err=%v; want 5000", busy, err)
	}
	var fk int
	if err := st.db.QueryRow(`PRAGMA foreign_keys`).Scan(&fk); err != nil || fk != 1 {
		t.Fatalf("foreign_keys = %d err=%v; want 1", fk, err)
	}
}

type auditDeadlineSink struct {
	mu      sync.Mutex
	synced  []string
	removed []string
}

func (r *auditDeadlineSink) SyncDocumentDeadline(docID, _, _ string, _ time.Time) error {
	r.mu.Lock()
	r.synced = append(r.synced, docID)
	r.mu.Unlock()
	return nil
}

func (r *auditDeadlineSink) RemoveDocumentDeadline(docID string) error {
	r.mu.Lock()
	r.removed = append(r.removed, docID)
	r.mu.Unlock()
	return nil
}

func TestDeleteDocumentRemovesDeadline(t *testing.T) {
	st, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	sink := &auditDeadlineSink{}
	st.DeadlinesSink = sink

	doc, err := st.Ingest(context.Background(), "invoice.txt", []byte("Invoice due by 2027-01-15 for 100.00 EUR"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := st.Delete(doc.ID); err != nil {
		t.Fatal(err)
	}
	sink.mu.Lock()
	defer sink.mu.Unlock()
	if len(sink.removed) != 1 || sink.removed[0] != doc.ID {
		t.Fatalf("removed deadlines = %v; want [%s]", sink.removed, doc.ID)
	}
}

type slowPDFRenderer struct {
	calls     atomic.Int32
	active    atomic.Int32
	maxActive atomic.Int32
	entered   chan struct{}
	release   chan struct{}
}

func (r *slowPDFRenderer) RenderPDFPage(_ context.Context, _ []byte, page, maxDim int) (*parseclient.RenderedPage, error) {
	r.calls.Add(1)
	cur := r.active.Add(1)
	for {
		prev := r.maxActive.Load()
		if cur <= prev || r.maxActive.CompareAndSwap(prev, cur) {
			break
		}
	}
	if r.entered != nil {
		r.entered <- struct{}{}
	}
	<-r.release
	r.active.Add(-1)
	return &parseclient.RenderedPage{
		Page:      page,
		PageCount: 10,
		Width:     maxDim,
		Height:    maxDim,
		ImageMime: "image/png",
		ImageData: append([]byte{}, pngHeader...),
	}, nil
}

type stubPDFParser struct{}

func (stubPDFParser) Parse(_ context.Context, _ parseclient.Kind, _ []byte) (*parseclient.Result, error) {
	pages := make([]parseclient.Page, 10)
	for i := range pages {
		pages[i] = parseclient.Page{N: i + 1, Text: "Sample invoice text"}
	}
	return &parseclient.Result{Kind: "pdf", PageCount: 10, Pages: pages}, nil
}

func TestRenderPDFPageSingleflightAndSemaphore(t *testing.T) {
	st, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	doc, err := st.Ingest(context.Background(), "report.pdf", []byte("%PDF-1.4\n"), stubPDFParser{})
	if err != nil {
		t.Fatal(err)
	}

	// 1) Same (docID, page, maxDim) coalesces into 1 render call.
	r1 := &slowPDFRenderer{entered: make(chan struct{}, 6), release: make(chan struct{})}
	var wg sync.WaitGroup
	for i := 0; i < 6; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := st.RenderPDFPage(context.Background(), doc.ID, 1, 800, r1); err != nil {
				t.Errorf("RenderPDFPage: %v", err)
			}
		}()
	}
	select {
	case <-r1.entered:
	case <-time.After(5 * time.Second):
		close(r1.release)
		t.Fatal("timed out waiting for singleflight render to enter")
	}
	close(r1.release)
	wg.Wait()
	if r1.calls.Load() != 1 {
		t.Fatalf("expected 1 coalesced render call, got %d", r1.calls.Load())
	}

	// 2) Distinct pages stay bounded at maxConcurrentPDFRenders (4).
	r2 := &slowPDFRenderer{entered: make(chan struct{}, 8), release: make(chan struct{})}
	for p := 2; p <= 9; p++ {
		wg.Add(1)
		go func(page int) {
			defer wg.Done()
			if _, err := st.RenderPDFPage(context.Background(), doc.ID, page, 800, r2); err != nil {
				t.Errorf("RenderPDFPage(%d): %v", page, err)
			}
		}(p)
	}
	deadline := time.After(5 * time.Second)
	for range maxConcurrentPDFRenders {
		select {
		case <-r2.entered:
		case <-deadline:
			close(r2.release)
			t.Fatalf("timed out waiting for %d concurrent renders (active=%d)", maxConcurrentPDFRenders, r2.active.Load())
		}
	}
	if got := r2.active.Load(); got != maxConcurrentPDFRenders {
		close(r2.release)
		t.Fatalf("active concurrent renders = %d; want %d", got, maxConcurrentPDFRenders)
	}
	close(r2.release)
	wg.Wait()
	if r2.maxActive.Load() > maxConcurrentPDFRenders {
		t.Fatalf("max concurrent renders = %d; want <= %d", r2.maxActive.Load(), maxConcurrentPDFRenders)
	}
}

// specialDirName returns a folder name with the characters that matter to a SQLite URI: "#", "%" and, where the file
// system allows it, "?" (Windows does not allow "?" in a name).
func specialDirName(prefix string) string {
	if runtime.GOOS == "windows" {
		return prefix + "#1&q=a%20b"
	}
	return prefix + "#1?q=a%20b"
}
