// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"archive/zip"
	"bytes"
	"context"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/extract"
)

func TestIngestArchiveSafeFilingAndTextSniffing(t *testing.T) {
	s, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	var zbuf bytes.Buffer
	zw := zip.NewWriter(&zbuf)
	w, err := zw.Create("inside.txt")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = w.Write([]byte("DO_NOT_EXTRACT_THIS"))
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}

	doc, err := s.Ingest(context.Background(), "receipts-2025.zip", zbuf.Bytes(), nil)
	if err != nil {
		t.Fatalf("Ingest archive: %v", err)
	}
	if doc.State != StateNeedsYou {
		t.Errorf("archive state = %q, want %q", doc.State, StateNeedsYou)
	}
	if len(doc.Pages) != 1 || doc.Pages[0].Text != extract.ArchiveNotice {
		t.Errorf("archive pages = %+v, want ArchiveNotice", doc.Pages)
	}
	if strings.Contains(doc.Pages[0].Text, "DO_NOT_EXTRACT_THIS") {
		t.Fatal("archive content was extracted!")
	}
	raw, _, err := s.FileBytes(doc.ID)
	if err != nil || !bytes.Equal(raw, zbuf.Bytes()) {
		t.Fatalf("stored archive bytes mismatch (%v)", err)
	}

	// Arbitrary code/text sniffing + Windows-1252 decoding in Documents.
	rb, err := s.Ingest(context.Background(), "deploy.rb", []byte("puts 'Gr\xf6\xdfe: 42 \x80'\n"), nil)
	if err != nil {
		t.Fatalf("Ingest .rb: %v", err)
	}
	wantText := "Gr\u00f6\u00dfe: 42 \u20ac"
	if rb.State != StateNeedsYou || len(rb.Pages) == 0 || !strings.Contains(rb.Pages[0].Text, wantText) {
		t.Errorf(".rb doc pages = %+v, state = %q", rb.Pages, rb.State)
	}
}
