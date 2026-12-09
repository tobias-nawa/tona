// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (linux || darwin || windows) && cgo

package pdf

import (
	"bytes"
	"fmt"
	"strings"
	"testing"
	"time"
)

// pdfOf builds a PDF with one text line per page; the cross-reference table is exact.
func pdfOf(lines ...string) []byte {
	var b bytes.Buffer
	offsets := []int{}
	obj := func(body string) {
		offsets = append(offsets, b.Len())
		fmt.Fprintf(&b, "%d 0 obj\n%s\nendobj\n", len(offsets), body)
	}
	b.WriteString("%PDF-1.4\n")
	kids := []string{}
	for i := range lines {
		kids = append(kids, fmt.Sprintf("%d 0 R", 4+2*i))
	}
	obj("<< /Type /Catalog /Pages 2 0 R >>")
	obj(fmt.Sprintf("<< /Type /Pages /Kids [%s] /Count %d >>", strings.Join(kids, " "), len(lines)))
	obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
	for i, l := range lines {
		stream := fmt.Sprintf("BT /F1 12 Tf 72 700 Td (%s) Tj ET", l)
		obj(fmt.Sprintf("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>", 5+2*i))
		obj(fmt.Sprintf("<< /Length %d >>\nstream\n%s\nendstream", len(stream), stream))
	}
	xref := b.Len()
	fmt.Fprintf(&b, "xref\n0 %d\n0000000000 65535 f \n", len(offsets)+1)
	for _, o := range offsets {
		fmt.Fprintf(&b, "%010d 00000 n \n", o)
	}
	fmt.Fprintf(&b, "trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n", len(offsets)+1, xref)
	return b.Bytes()
}

func soon() time.Time { return time.Now().Add(30 * time.Second) }

func TestPagesKeepTheirNumbers(t *testing.T) {
	res, err := Parse(pdfOf("alpha one", "beta two", "gamma three"), soon())
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Pages) != 3 || res.Truncated {
		t.Fatalf("pages=%d truncated=%v", len(res.Pages), res.Truncated)
	}
	for i, want := range []string{"alpha one", "beta two", "gamma three"} {
		p := res.Pages[i]
		if p.N != i+1 || !strings.Contains(p.Text, want) {
			t.Errorf("page %d: %+v, want text %q", i+1, p, want)
		}
	}
}

func TestBrokenFilesFail(t *testing.T) {
	for name, data := range map[string][]byte{
		"empty":     nil,
		"text":      []byte("%PDF-1.4 and nothing else"),
		"truncated": pdfOf("x")[:60],
	} {
		if res, err := Parse(data, soon()); err == nil && len(res.Pages) > 0 {
			t.Errorf("%s: want an error or no pages, got %+v", name, res.Pages)
		}
	}
}

func TestTimeLimitKeepsWhatWasRead(t *testing.T) {
	res, err := Parse(pdfOf("a", "b", "c"), time.Now().Add(-time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if !res.Truncated || len(res.Pages) != 0 {
		t.Fatalf("truncated=%v pages=%d", res.Truncated, len(res.Pages))
	}
}

func TestHostilePageTree(t *testing.T) {
	// A page tree that loops and claims a billion pages, and a page of 10^8 points
	data := []byte("%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[2 0 R 3 0 R]/Count 999999999>>endobj\n" +
		"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 99999999 99999999]>>endobj\ntrailer<</Root 1 0 R/Size 4>>\n%%EOF\n")
	done := make(chan struct{})
	go func() {
		defer close(done)
		_, _ = Parse(data, soon())
	}()
	select {
	case <-done:
	case <-time.After(20 * time.Second):
		t.Fatal("the page tree loop did not end")
	}
}

func FuzzPDF(f *testing.F) {
	f.Add(pdfOf("fuzz seed"))
	f.Add(pdfOf("a", "b"))
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<20 {
			t.Skip()
		}
		_, _ = Parse(data, time.Now().Add(5*time.Second))
	})
}
