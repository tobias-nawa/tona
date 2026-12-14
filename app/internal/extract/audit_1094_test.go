// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"context"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestExtractCapsFormFeedPageAmplification(t *testing.T) {
	t.Run("txt_8mib_form_feeds", func(t *testing.T) {
		data := bytes.Repeat([]byte{'\f'}, 8<<20)
		runtime.GC()
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		start := time.Now()
		res, err := Extract(context.Background(), "hostile.txt", data)
		took := time.Since(start)
		runtime.ReadMemStats(&after)

		if err != nil {
			t.Fatalf("Extract hostile.txt: %v", err)
		}
		if len(res.Pages) != 1 || res.Pages[0].Text != "" {
			t.Fatalf("got %d pages (first=%q), want 1 empty page", len(res.Pages), res.Pages[0].Text)
		}
		if took > 5*time.Second {
			t.Fatalf("hostile.txt form-feed scan took %v, want < 5s", took)
		}
		if alloc := after.TotalAlloc - before.TotalAlloc; alloc > 32<<20 {
			t.Fatalf("hostile.txt allocated %d bytes, want < 32 MiB", alloc)
		}
	})

	t.Run("txt_excess_nonempty_pages_folded", func(t *testing.T) {
		data := bytes.Repeat([]byte("a\f"), 25_000)
		start := time.Now()
		res, err := Extract(context.Background(), "pages.txt", data)
		took := time.Since(start)

		if err != nil {
			t.Fatalf("Extract pages.txt: %v", err)
		}
		if len(res.Pages) != maxExtractedPages {
			t.Fatalf("got %d pages, want %d", len(res.Pages), maxExtractedPages)
		}
		if res.Pages[len(res.Pages)-1].N != maxExtractedPages {
			t.Fatalf("last page N = %d, want %d", res.Pages[len(res.Pages)-1].N, maxExtractedPages)
		}
		if !strings.Contains(res.Pages[len(res.Pages)-1].Text, "a\na") {
			t.Fatal("expected excess pages to be folded into final page")
		}
		if took > 5*time.Second {
			t.Fatalf("pages.txt took %v, want < 5s", took)
		}
	})
}

func TestExtractCapsRTFAndWordAmplification(t *testing.T) {
	t.Run("txt_8mib_short_words", func(t *testing.T) {
		data := bytes.Repeat([]byte("a "), 4<<20)
		start := time.Now()
		res, err := Extract(context.Background(), "words.txt", data)
		took := time.Since(start)

		if err != nil {
			t.Fatalf("Extract words.txt: %v", err)
		}
		if len(res.Pages) != 1 {
			t.Fatalf("got %d pages, want 1", len(res.Pages))
		}
		if took > 5*time.Second {
			t.Fatalf("words.txt took %v, want < 5s", took)
		}
	})

	t.Run("rtf_form_feed_pages_capped", func(t *testing.T) {
		var buf bytes.Buffer
		buf.WriteString(`{\rtf1\ansi a`)
		for range 25_000 {
			buf.WriteString(`\page a`)
		}
		buf.WriteByte('}')

		start := time.Now()
		res, err := Extract(context.Background(), "hostile.rtf", buf.Bytes())
		took := time.Since(start)

		if err != nil {
			t.Fatalf("Extract hostile.rtf: %v", err)
		}
		if len(res.Pages) > maxExtractedPages {
			t.Fatalf("got %d RTF pages, want <= %d", len(res.Pages), maxExtractedPages)
		}
		if len(res.Pages) != maxExtractedPages {
			t.Fatalf("got %d RTF pages, want %d", len(res.Pages), maxExtractedPages)
		}
		if took > 5*time.Second {
			t.Fatalf("hostile.rtf took %v, want < 5s", took)
		}
	})
}

func TestExtractCapsStructuredNewlineAmplification(t *testing.T) {
	data := bytes.Repeat([]byte{'\n'}, 4<<20)
	for _, name := range []string{"hostile.yaml", "hostile.jsonl", "hostile.ics"} {
		t.Run(name, func(t *testing.T) {
			runtime.GC()
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			start := time.Now()
			res, err := Extract(context.Background(), name, data)
			took := time.Since(start)
			runtime.ReadMemStats(&after)

			if err != nil {
				t.Fatalf("Extract %s: %v", name, err)
			}
			if len(res.Pages) != 1 {
				t.Fatalf("%s: got %d pages, want 1", name, len(res.Pages))
			}
			if took > 5*time.Second {
				t.Fatalf("%s took %v, want < 5s", name, took)
			}
			if alloc := after.TotalAlloc - before.TotalAlloc; alloc > 32<<20 {
				t.Fatalf("%s allocated %d bytes, want < 32 MiB", name, alloc)
			}
		})
	}
}
