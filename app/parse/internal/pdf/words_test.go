// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package pdf

import (
	"encoding/json"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

func feedString(wb *wordBuilder, s string) {
	x := 10.0
	for _, r := range s {
		wb.add(charBox{ch: r, left: x, right: x + 5, bottom: 100, top: 112})
		x += 6
		if wb.done() {
			break
		}
	}
}

func TestWordBuilderCapsSingleWordAtUTF8Boundary(t *testing.T) {
	t.Run("ascii_long_word_and_following_word", func(t *testing.T) {
		wb := newWordBuilder(800, doc.MaxWords, doc.MaxWordBytes)
		feedString(&wb, strings.Repeat("A", doc.MaxWordTextBytes*4)+" next")
		got := wb.finish(false)
		if !got.pageTruncated || got.budgetHit {
			t.Fatalf("pageTruncated=%v budgetHit=%v, want true false", got.pageTruncated, got.budgetHit)
		}
		if len(got.words) != 2 {
			t.Fatalf("words = %d, want 2", len(got.words))
		}
		if len(got.words[0].Text) != doc.MaxWordTextBytes || got.words[1].Text != "next" {
			t.Fatalf("got lens (%d, %q), want (%d, %q)", len(got.words[0].Text), got.words[1].Text, doc.MaxWordTextBytes, "next")
		}
	})

	t.Run("multibyte_cjk_and_emoji_stay_valid_utf8", func(t *testing.T) {
		for _, r := range []rune{'世', '😀'} {
			wb := newWordBuilder(800, doc.MaxWords, doc.MaxWordBytes)
			// Append an ASCII tail after the overflow to verify no trailing bytes leak past the clip.
			feedString(&wb, strings.Repeat(string(r), doc.MaxWordTextBytes)+"Z")
			got := wb.finish(false)
			if !got.pageTruncated || len(got.words) != 1 {
				t.Fatalf("rune %U: pageTruncated=%v words=%d", r, got.pageTruncated, len(got.words))
			}
			txt := got.words[0].Text
			if !utf8.ValidString(txt) || len(txt) > doc.MaxWordTextBytes {
				t.Fatalf("rune %U: invalid or oversized word len=%d", r, len(txt))
			}
			if strings.ContainsRune(txt, 'Z') {
				t.Fatalf("rune %U: trailing ASCII leaked into clipped word", r)
			}
			wantLen := (doc.MaxWordTextBytes / utf8.RuneLen(r)) * utf8.RuneLen(r)
			if len(txt) != wantLen {
				t.Fatalf("rune %U: len=%d, want %d", r, len(txt), wantLen)
			}
		}
	})

	t.Run("invalid_surrogate_rune_replaced_cleanly", func(t *testing.T) {
		wb := newWordBuilder(800, doc.MaxWords, doc.MaxWordBytes)
		wb.add(charBox{ch: 0xD800, left: 0, right: 5, bottom: 10, top: 20})
		got := wb.finish(false)
		if len(got.words) != 1 || !utf8.ValidString(got.words[0].Text) {
			t.Fatalf("unexpected words for invalid rune: %+v", got.words)
		}
	})
}

func TestWordBuilderCapsPageWordBytes(t *testing.T) {
	wb := newWordBuilder(800, doc.MaxWords, doc.MaxWordBytes)
	// 120-byte words separated by spaces exceed MaxPageWordBytes (32 KiB) cleanly.
	chunk := strings.Repeat("x", 120) + " "
	for i := 0; i < (doc.MaxPageWordBytes/120)+20; i++ {
		feedString(&wb, chunk)
		if wb.done() {
			break
		}
	}
	got := wb.finish(false)
	if !got.pageTruncated || got.budgetHit {
		t.Fatalf("pageTruncated=%v budgetHit=%v, want true false", got.pageTruncated, got.budgetHit)
	}
	totalText := 0
	for _, w := range got.words {
		totalText += len(w.Text)
	}
	if totalText > doc.MaxPageWordBytes {
		t.Fatalf("page word text bytes = %d, want <= %d", totalText, doc.MaxPageWordBytes)
	}
	if totalText < doc.MaxPageWordBytes-120 {
		t.Fatalf("page word text bytes = %d, unexpectedly small vs cap %d", totalText, doc.MaxPageWordBytes)
	}
}

func TestWordBuilderHonorsWordAndJSONByteBudgets(t *testing.T) {
	t.Run("json_escape_amplification_capped", func(t *testing.T) {
		const byteCap = 4096
		wb := newWordBuilder(800, doc.MaxWords, byteCap)
		// Each '<' expands 6x to \u003c in encoding/json; budget must cap serialized bytes.
		word := strings.Repeat("<", 100) + " "
		for i := 0; i < 50; i++ {
			feedString(&wb, word)
			if wb.done() {
				break
			}
		}
		got := wb.finish(false)
		if !got.budgetHit {
			t.Fatal("expected budgetHit=true under JSON escape amplification")
		}
		if got.jsonBytes > byteCap {
			t.Fatalf("estimated jsonBytes = %d, want <= %d", got.jsonBytes, byteCap)
		}
		raw, err := json.Marshal(got.words)
		if err != nil {
			t.Fatal(err)
		}
		if len(raw) > byteCap+2 { // +2 for surrounding '[' and ']'
			t.Fatalf("marshaled JSON = %d bytes, want <= %d", len(raw), byteCap+2)
		}
	})

	t.Run("word_count_cap", func(t *testing.T) {
		wb := newWordBuilder(800, 3, doc.MaxWordBytes)
		feedString(&wb, "one two three four five")
		got := wb.finish(false)
		if !got.budgetHit || len(got.words) != 3 {
			t.Fatalf("budgetHit=%v words=%d, want true 3", got.budgetHit, len(got.words))
		}
	})
}

func TestWordStateSkipsExtractorAfterBudgetExhausted(t *testing.T) {
	t.Run("skips_after_budget_hit", func(t *testing.T) {
		budget := &doc.Budget{}
		res := &doc.Result{Kind: "pdf"}
		state := &wordState{budget: budget, res: res}

		// Fill almost the entire word byte budget before running pages.
		if err := budget.Words(10, doc.MaxWordBytes-120); err != nil {
			t.Fatal(err)
		}
		calls := 0
		for i := range 25 {
			words := state.extractWith(func(maxWords, maxWordBytes int) wordPageResult {
				calls++
				wb := newWordBuilder(800, maxWords, maxWordBytes)
				feedString(&wb, "alpha beta gamma delta")
				return wb.finish(false)
			})
			if i == 0 && len(words) == 0 {
				t.Fatal("page 1: expected prefix words fitting remaining budget")
			}
			if i > 0 && words != nil {
				t.Fatalf("page %d: expected nil words after budget exhaustion, got %d", i+1, len(words))
			}
		}
		if calls != 1 {
			t.Fatalf("extractor calls = %d, want 1", calls)
		}
		if !res.Truncated {
			t.Fatal("expected res.Truncated=true after word budget exhaustion")
		}
	})

	t.Run("skips_after_word_count_exhausted", func(t *testing.T) {
		budget := &doc.Budget{}
		res := &doc.Result{Kind: "pdf"}
		state := &wordState{budget: budget, res: res}

		if err := budget.Words(doc.MaxWords, 1000); err != nil {
			t.Fatal(err)
		}
		calls := 0
		for range 10 {
			if words := state.extractWith(func(int, int) wordPageResult {
				calls++
				return wordPageResult{}
			}); words != nil {
				t.Fatalf("expected nil words when count budget exhausted, got %d", len(words))
			}
		}
		if calls != 0 {
			t.Fatalf("extractor calls = %d, want 0", calls)
		}
		if !res.Truncated {
			t.Fatal("expected res.Truncated=true when word count budget is exhausted")
		}
	})
}
