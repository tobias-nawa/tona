// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package office

import (
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"
)

func buildHostileEPUBZip(t *testing.T, manifestItems, spineItems string, extra map[string]string) []byte {
	t.Helper()
	parts := map[string]string{
		"META-INF/container.xml": `<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>`,
		"OEBPS/content.opf":      `<package><manifest>` + manifestItems + `</manifest><spine>` + spineItems + `</spine></package>`,
	}
	for k, v := range extra {
		parts[k] = v
	}
	return makeZip(t, parts)
}

func TestParseEPUBRepeatedZeroByteSpineBounded(t *testing.T) {
	var spine strings.Builder
	spine.WriteString(`<itemref idref="ch1"/>`)
	for range 50_000 {
		spine.WriteString(`<itemref idref="empty"/>`)
	}
	raw := buildHostileEPUBZip(
		t,
		`<item id="ch1" href="ch1.xhtml"/><item id="empty" href="empty.xhtml"/>`,
		spine.String(),
		map[string]string{
			"OEBPS/ch1.xhtml":   `<html><body><p>Valid chapter</p></body></html>`,
			"OEBPS/empty.xhtml": "",
		},
	)

	start := time.Now()
	res, err := ParseEPUB(raw)
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("ParseEPUB failed: %v", err)
	}
	if elapsed > 10*time.Second {
		t.Fatalf("ParseEPUB took %v, want < 10s", elapsed)
	}
	if len(res.Pages) != 1 || !strings.Contains(res.Pages[0].Text, "Valid chapter") {
		t.Fatalf("unexpected pages: %+v", res.Pages)
	}
	if !res.Truncated {
		t.Fatal("expected res.Truncated=true when spine exceeds maxEPUBSpineItems")
	}
}

func TestParseEPUBRepeatedChapterDeduplicated(t *testing.T) {
	var spine strings.Builder
	for range 50_000 {
		spine.WriteString(`<itemref idref="ch1"/>`)
	}
	raw := buildHostileEPUBZip(
		t,
		`<item id="ch1" href="ch1.xhtml"/>`,
		spine.String(),
		map[string]string{"OEBPS/ch1.xhtml": `<html><body><p>Single chapter</p></body></html>`},
	)

	start := time.Now()
	res, err := ParseEPUB(raw)
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("ParseEPUB failed: %v", err)
	}
	if elapsed > 10*time.Second {
		t.Fatalf("ParseEPUB took %v, want < 10s", elapsed)
	}
	if len(res.Pages) != 1 {
		t.Fatalf("expected 1 deduplicated page, got %d", len(res.Pages))
	}
	if !res.Truncated {
		t.Fatal("expected res.Truncated=true for oversized spine")
	}
}

func TestParseEPUBCapsDistinctChaptersAndOPF(t *testing.T) {
	var manifest, spine strings.Builder
	extra := make(map[string]string, maxEPUBChapters+20)
	for i := range maxEPUBChapters + 20 {
		fmt.Fprintf(&manifest, `<item id="c%d" href="c%d.xhtml"/>`, i, i)
		fmt.Fprintf(&spine, `<itemref idref="c%d"/>`, i)
		extra[fmt.Sprintf("OEBPS/c%d.xhtml", i)] = fmt.Sprintf(`<p>Chapter %d</p>`, i)
	}
	res, err := ParseEPUB(buildHostileEPUBZip(t, manifest.String(), spine.String(), extra))
	if err != nil {
		t.Fatalf("ParseEPUB failed: %v", err)
	}
	if len(res.Pages) != maxEPUBChapters || !res.Truncated {
		t.Fatalf("got pages=%d truncated=%v, want %d true", len(res.Pages), res.Truncated, maxEPUBChapters)
	}

	var opf strings.Builder
	opf.WriteString(`<package><manifest>`)
	for i := range maxEPUBManifestItems + 500 {
		fmt.Fprintf(&opf, `<item id="i%d" href="c%d.xhtml"/>`, i, i)
	}
	opf.WriteString(`</manifest><spine>`)
	for range maxEPUBSpineItems + 5000 {
		opf.WriteString(`<itemref idref="i0"/>`)
	}
	opf.WriteString(`</spine></package>`)

	gotManifest, gotSpine, truncated, err := parseOPF([]byte(opf.String()))
	if err != nil {
		t.Fatalf("parseOPF failed: %v", err)
	}
	if len(gotManifest) != maxEPUBManifestItems || len(gotSpine) != maxEPUBSpineItems || !truncated {
		t.Fatalf("manifest=%d spine=%d truncated=%v, want %d %d true",
			len(gotManifest), len(gotSpine), truncated, maxEPUBManifestItems, maxEPUBSpineItems)
	}
}

func TestArchiveReadCapsZeroByteRepeatedReads(t *testing.T) {
	a, err := openArchive(makeZip(t, map[string]string{"empty.xml": ""}))
	if err != nil {
		t.Fatalf("openArchive failed: %v", err)
	}
	for i := range maxPartReads {
		got, rerr := a.read("empty.xml")
		if rerr != nil {
			t.Fatalf("read %d failed unexpectedly: %v", i, rerr)
		}
		if len(got) != 0 {
			t.Fatalf("read %d returned %d bytes, want 0", i, len(got))
		}
	}
	wantMinTotal := int64(maxPartReads) * minPartReadCharge
	if a.totalRead < wantMinTotal {
		t.Fatalf("totalRead = %d, want >= %d", a.totalRead, wantMinTotal)
	}
	if _, err := a.read("empty.xml"); !errors.Is(err, errBomb) {
		t.Fatalf("read beyond maxPartReads err = %v, want errBomb", err)
	}
}
