// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (linux || darwin || windows) && cgo

package pdf

import (
	"bytes"
	"compress/zlib"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

// syntheticFlatePDF builds a multi-page PDF where every page shares one FlateDecode content stream.
func syntheticFlatePDF(t *testing.T, pages int, streamContent string) []byte {
	t.Helper()
	var zbuf bytes.Buffer
	zw := zlib.NewWriter(&zbuf)
	if _, err := zw.Write([]byte(streamContent)); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	compressed := zbuf.Bytes()

	var b bytes.Buffer
	offsets := []int{}
	addObj := func(fn func(*bytes.Buffer)) {
		offsets = append(offsets, b.Len())
		fmt.Fprintf(&b, "%d 0 obj\n", len(offsets))
		fn(&b)
		b.WriteString("\nendobj\n")
	}
	b.WriteString("%PDF-1.4\n")
	kids := make([]string, pages)
	for i := range pages {
		kids[i] = fmt.Sprintf("%d 0 R", 5+i)
	}
	addObj(func(buf *bytes.Buffer) { buf.WriteString("<< /Type /Catalog /Pages 2 0 R >>") })
	addObj(func(buf *bytes.Buffer) {
		fmt.Fprintf(buf, "<< /Type /Pages /Kids [%s] /Count %d >>", strings.Join(kids, " "), pages)
	})
	addObj(func(buf *bytes.Buffer) {
		buf.WriteString("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
	})
	addObj(func(buf *bytes.Buffer) {
		fmt.Fprintf(buf, "<< /Filter /FlateDecode /Length %d >>\nstream\n", len(compressed))
		buf.Write(compressed)
		buf.WriteString("\nendstream")
	})
	for range pages {
		addObj(func(buf *bytes.Buffer) {
			buf.WriteString("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>")
		})
	}
	xref := b.Len()
	fmt.Fprintf(&b, "xref\n0 %d\n0000000000 65535 f \n", len(offsets)+1)
	for _, o := range offsets {
		fmt.Fprintf(&b, "%010d 00000 n \n", o)
	}
	fmt.Fprintf(&b, "trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n", len(offsets)+1, xref)
	return b.Bytes()
}

func TestParsePreservesNormalMultiWordCoordinates(t *testing.T) {
	data := pdfOf("Invoice Total 1250.00 EUR", "Second page summary")
	res, err := Parse(data, soon())
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}
	if res.Truncated {
		t.Fatal("expected Truncated=false for normal multi-word PDF")
	}
	if len(res.Pages) != 2 {
		t.Fatalf("pages = %d, want 2", len(res.Pages))
	}
	wantPage1 := []string{"Invoice", "Total", "1250.00", "EUR"}
	if len(res.Pages[0].Words) != len(wantPage1) {
		t.Fatalf("page 1 words = %+v, want %v", res.Pages[0].Words, wantPage1)
	}
	for i, want := range wantPage1 {
		w := res.Pages[0].Words[i]
		if w.Text != want || w.W <= 0 || w.H <= 0 {
			t.Errorf("page 1 word %d = %+v, want %q with positive box", i, w, want)
		}
	}
	if len(res.Pages[1].Words) != 3 {
		t.Fatalf("page 2 words = %+v, want 3 words", res.Pages[1].Words)
	}
}

func TestParseFlateLongNonSpaceRunStaysBounded(t *testing.T) {
	// Each page emits 100,000 contiguous 'A' characters inside a small FlateDecode stream.
	var stream strings.Builder
	stream.WriteString("BT /F1 1 Tf 10 700 Td ")
	chunk := "(" + strings.Repeat("A", 1000) + ") Tj "
	for range 100 {
		stream.WriteString(chunk)
	}
	stream.WriteString("ET")

	const totalPages = 40
	data := syntheticFlatePDF(t, totalPages, stream.String())

	res, err := Parse(data, soon())
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}
	if !res.Truncated {
		t.Fatal("expected res.Truncated=true for pages with oversized non-space runs")
	}
	if len(res.Pages) != totalPages {
		t.Fatalf("pages = %d, want %d", len(res.Pages), totalPages)
	}
	for _, p := range res.Pages {
		assertBoundedLongRunPage(t, p)
	}
	raw, err := json.Marshal(res)
	if err != nil {
		t.Fatalf("json.Marshal failed: %v", err)
	}
	const clientMaxOutput = 16 << 20
	if len(raw) >= clientMaxOutput {
		t.Fatalf("serialized JSON = %d bytes, must stay below %d", len(raw), clientMaxOutput)
	}
}

func assertBoundedLongRunPage(t *testing.T, p doc.Page) {
	t.Helper()
	if len(p.Text) != doc.MaxCellBytes {
		t.Fatalf("page %d text len = %d, want clipped %d", p.N, len(p.Text), doc.MaxCellBytes)
	}
	if len(p.Words) == 0 || len(p.Words[0].Text) != doc.MaxWordTextBytes {
		firstLen := 0
		if len(p.Words) > 0 {
			firstLen = len(p.Words[0].Text)
		}
		t.Fatalf("page %d words = %d (first len = %d), want clipped word of %d bytes", p.N, len(p.Words), firstLen, doc.MaxWordTextBytes)
	}
	pageWordBytes := 0
	for _, w := range p.Words {
		if len(w.Text) > doc.MaxWordTextBytes {
			t.Fatalf("page %d word len = %d, want <= %d", p.N, len(w.Text), doc.MaxWordTextBytes)
		}
		if !utf8.ValidString(w.Text) {
			t.Fatalf("page %d produced invalid UTF-8 word", p.N)
		}
		pageWordBytes += len(w.Text)
	}
	if pageWordBytes > doc.MaxPageWordBytes {
		t.Fatalf("page %d total word bytes = %d, want <= %d", p.N, pageWordBytes, doc.MaxPageWordBytes)
	}
}

func TestParseManyWordsExhaustsWordByteBudgetAndStaysBelowClientCap(t *testing.T) {
	// 500 distinct short words per page (~28 KiB JSON/page) across 100 pages (~2.8 MiB uncapped)
	// exceeds doc.MaxWordBytes (2 MiB) so later pages must skip word extraction cleanly.
	var stream strings.Builder
	stream.WriteString("BT /F1 4 Tf 10 780 Td 5 TL ")
	for line := range 25 {
		var row strings.Builder
		for col := range 20 {
			if col > 0 {
				row.WriteByte(' ')
			}
			fmt.Fprintf(&row, "w%d", line*20+col)
		}
		fmt.Fprintf(&stream, "(%s) Tj T* ", row.String())
	}
	stream.WriteString("ET")

	const totalPages = 100
	data := syntheticFlatePDF(t, totalPages, stream.String())

	res, err := Parse(data, soon())
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}
	if !res.Truncated {
		t.Fatal("expected res.Truncated=true after exhausting word byte budget")
	}
	if len(res.Pages) != totalPages {
		t.Fatalf("pages = %d, want %d", len(res.Pages), totalPages)
	}
	withWords, withoutWords, totalWordJSON := 0, 0, 0
	for _, p := range res.Pages {
		if len(p.Words) > 0 {
			withWords++
			for _, w := range p.Words {
				totalWordJSON += doc.WordJSONBytes(w)
			}
		} else {
			withoutWords++
		}
	}
	if withWords == 0 || withoutWords == 0 {
		t.Fatalf("expected some pages with words and trailing pages skipped, got with=%d without=%d", withWords, withoutWords)
	}
	if totalWordJSON > doc.MaxWordBytes {
		t.Fatalf("total word JSON estimate = %d, want <= %d", totalWordJSON, doc.MaxWordBytes)
	}
	raw, err := json.Marshal(res)
	if err != nil {
		t.Fatalf("json.Marshal failed: %v", err)
	}
	const clientMaxOutput = 16 << 20
	if len(raw) >= clientMaxOutput {
		t.Fatalf("serialized JSON = %d bytes, must stay below %d", len(raw), clientMaxOutput)
	}
}
