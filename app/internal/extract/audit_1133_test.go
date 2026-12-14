// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"
)

func buildHostileEPUB(t *testing.T, manifestItems, spineItems string, extra map[string]string) []byte {
	t.Helper()
	parts := map[string]string{
		"META-INF/container.xml": `<?xml version="1.0" encoding="UTF-8"?>` +
			`<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">` +
			`<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>`,
		"OEBPS/content.opf": `<?xml version="1.0" encoding="UTF-8"?>` +
			`<package xmlns="http://www.idpf.org/2007/opf" version="3.0">` +
			`<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Hostile Book</dc:title></metadata>` +
			`<manifest>` + manifestItems + `</manifest>` +
			`<spine>` + spineItems + `</spine></package>`,
	}
	for k, v := range extra {
		parts[k] = v
	}
	return buildStoredZipParts(t, parts)
}

func TestExtractEPUBRepeatedZeroByteSpineBounded(t *testing.T) {
	t.Run("repeated_zero_byte_itemref", func(t *testing.T) {
		var spine strings.Builder
		spine.WriteString(`<itemref idref="ch1"/>`)
		for range 50_000 {
			spine.WriteString(`<itemref idref="empty"/>`)
		}
		manifest := `<item id="ch1" href="ch1.xhtml"/><item id="empty" href="empty.xhtml"/>`
		raw := buildHostileEPUB(t, manifest, spine.String(), map[string]string{
			"OEBPS/ch1.xhtml":   `<html><body><p>First chapter text</p></body></html>`,
			"OEBPS/empty.xhtml": "",
		})

		start := time.Now()
		res, err := Extract(context.Background(), "hostile-empty-spine.epub", raw)
		elapsed := time.Since(start)
		if err != nil {
			t.Fatalf("Extract failed: %v", err)
		}
		if elapsed > 10*time.Second {
			t.Fatalf("Extract took %v, want < 10s", elapsed)
		}
		if len(res.Pages) != 1 || !strings.Contains(res.Pages[0].Text, "First chapter text") {
			t.Fatalf("unexpected pages: len=%d", len(res.Pages))
		}
	})

	t.Run("repeated_same_chapter_deduplicated", func(t *testing.T) {
		var spine strings.Builder
		for range 50_000 {
			spine.WriteString(`<itemref idref="ch1"/>`)
		}
		manifest := `<item id="ch1" href="ch1.xhtml"/>`
		raw := buildHostileEPUB(t, manifest, spine.String(), map[string]string{
			"OEBPS/ch1.xhtml": `<html><body><p>Unique chapter body</p></body></html>`,
		})

		start := time.Now()
		res, err := Extract(context.Background(), "hostile-dup-spine.epub", raw)
		elapsed := time.Since(start)
		if err != nil {
			t.Fatalf("Extract failed: %v", err)
		}
		if elapsed > 10*time.Second {
			t.Fatalf("Extract took %v, want < 10s", elapsed)
		}
		if len(res.Pages) != 1 {
			t.Fatalf("expected deduplicated 1 page, got %d", len(res.Pages))
		}
	})

	t.Run("opf_manifest_and_spine_capped", func(t *testing.T) {
		var opf strings.Builder
		opf.WriteString(`<?xml version="1.0" encoding="UTF-8"?><package><manifest>`)
		for i := range maxEPUBManifestItems + 500 {
			fmt.Fprintf(&opf, `<item id="i%d" href="c%d.xhtml"/>`, i, i)
		}
		opf.WriteString(`</manifest><spine>`)
		for range maxEPUBSpineItems + 5000 {
			opf.WriteString(`<itemref idref="i0"/>`)
		}
		opf.WriteString(`</spine></package>`)

		pkg, err := parseEPUBOPF([]byte(opf.String()))
		if err != nil {
			t.Fatalf("parseEPUBOPF failed: %v", err)
		}
		if len(pkg.manifest) != maxEPUBManifestItems {
			t.Fatalf("manifest len = %d, want %d", len(pkg.manifest), maxEPUBManifestItems)
		}
		if len(pkg.spine) != maxEPUBSpineItems {
			t.Fatalf("spine len = %d, want %d", len(pkg.spine), maxEPUBSpineItems)
		}
	})
}

func TestSafeArchiveCapsZeroByteRepeatedReads(t *testing.T) {
	raw := buildStoredZipParts(t, map[string]string{"empty.xml": ""})
	a, err := OpenSafeZip(raw)
	if err != nil {
		t.Fatalf("OpenSafeZip failed: %v", err)
	}
	for i := range maxPartReads {
		got, rerr := a.ReadPart("empty.xml")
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
	if _, err := a.ReadPart("empty.xml"); !errors.Is(err, ErrZipBomb) {
		t.Fatalf("read beyond maxPartReads err = %v, want ErrZipBomb", err)
	}
}

func TestExtractEPUBHonorsCanceledContext(t *testing.T) {
	raw := buildHostileEPUB(
		t,
		`<item id="ch1" href="ch1.xhtml"/>`,
		`<itemref idref="ch1"/>`,
		map[string]string{"OEBPS/ch1.xhtml": `<html><body><p>Hello</p></body></html>`},
	)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := Extract(ctx, "canceled.epub", raw); !errors.Is(err, context.Canceled) {
		t.Fatalf("Extract with canceled ctx err = %v, want context.Canceled", err)
	}
}
