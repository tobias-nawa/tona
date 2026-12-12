// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package websearch

import (
	"bytes"
	"net/url"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

func TestBuildPageNormalizesNonUTF8HTMLWithoutQuadraticTrim(t *testing.T) {
	body := bytes.Repeat([]byte("a"), 70<<10)
	body[100] = 0xFC
	body[32768] = 0xFF
	var raw bytes.Buffer
	raw.WriteString("<html><head><title>Legacy Page</title></head><body><p>")
	raw.Write(body)
	raw.WriteString("</p></body></html>")

	u, err := url.Parse("https://example.org/legacy.html")
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	page := buildPage(u, "text/html", raw.Bytes())
	elapsed := time.Since(start)

	if page.IsBinary {
		t.Fatalf("expected non-UTF-8 HTML to decode as text, got IsBinary=true")
	}
	if !utf8.ValidString(page.Text) {
		t.Fatalf("page.Text is not valid UTF-8")
	}
	if !strings.HasSuffix(page.Text, "\n[cut]") {
		t.Fatalf("expected truncated HTML suffix, got tail %q", page.Text[max(0, len(page.Text)-16):])
	}
	trimmed := strings.TrimSuffix(page.Text, "\n[cut]")
	if len(trimmed) < maxExtractedText-4 || len(trimmed) > maxExtractedText {
		t.Fatalf("trimmed length = %d, want near %d", len(trimmed), maxExtractedText)
	}
	if !strings.ContainsRune(trimmed, '\u00fc') || !strings.ContainsRune(trimmed, '\u00ff') {
		t.Fatalf("expected Win-1252 bytes decoded as valid runes")
	}
	if elapsed > 2*time.Second {
		t.Fatalf("buildPage took %v on 70 KiB non-UTF-8 HTML, expected linear time", elapsed)
	}
}

func TestClipUTF8LinearAndRuneAligned(t *testing.T) {
	const limit = 64 << 10
	buf := bytes.Repeat([]byte("x"), 70<<10)
	buf[100] = 0xFC
	buf[32768] = 0xFF
	// Place a 4-byte rune straddling limit after the two invalid bytes expand by +2 bytes each.
	copy(buf[limit-6:], "😀")

	start := time.Now()
	out := clipUTF8(string(buf), limit)
	elapsed := time.Since(start)

	if !utf8.ValidString(out) {
		t.Fatalf("clipUTF8 returned invalid UTF-8")
	}
	if !strings.HasSuffix(out, "\n[cut]") {
		t.Fatalf("expected cut suffix on clipped output")
	}
	trimmed := strings.TrimSuffix(out, "\n[cut]")
	if len(trimmed) < limit-4 || len(trimmed) > limit {
		t.Fatalf("trimmed length = %d, want in [%d, %d]", len(trimmed), limit-4, limit)
	}
	if elapsed > time.Second {
		t.Fatalf("clipUTF8 took %v, expected linear time", elapsed)
	}

	// Short invalid string that expands past maxBytes after ToValidUTF8 must still clip cleanly.
	short := "a\xFFb"
	got := clipUTF8(short, 3)
	if !utf8.ValidString(got) || got != "a\n[cut]" {
		t.Fatalf("clipUTF8(short, 3) = %q, want %q", got, "a\n[cut]")
	}
}
