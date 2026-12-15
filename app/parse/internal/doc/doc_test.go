// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package doc

import (
	"encoding/json"
	"errors"
	"testing"
)

func TestBudgetImagesRemaining(t *testing.T) {
	b := &Budget{}
	if got := b.ImagesRemaining(); got != MaxImageBytes {
		t.Fatalf("initial ImagesRemaining = %d, want %d", got, MaxImageBytes)
	}
	if err := b.Image(MaxPageImageBytes + 1); !errors.Is(err, ErrBudget) {
		t.Fatalf("oversized single page err = %v, want ErrBudget", err)
	}
	if got := b.ImagesRemaining(); got != MaxImageBytes {
		t.Fatalf("ImagesRemaining after rejected page = %d, want %d", got, MaxImageBytes)
	}

	const step = 1 << 20
	if err := b.Image(step); err != nil {
		t.Fatalf("first Image charge failed: %v", err)
	}
	if got := b.ImagesRemaining(); got != MaxImageBytes-step {
		t.Fatalf("ImagesRemaining = %d, want %d", got, MaxImageBytes-step)
	}

	for b.ImagesRemaining() >= step {
		if err := b.Image(step); err != nil {
			t.Fatalf("Image charge failed with %d remaining: %v", b.ImagesRemaining(), err)
		}
	}
	if got := b.ImagesRemaining(); got != 0 {
		t.Fatalf("exhausted ImagesRemaining = %d, want 0", got)
	}
	if err := b.Image(1); !errors.Is(err, ErrBudget) {
		t.Fatalf("Image after exhaustion err = %v, want ErrBudget", err)
	}
}

func TestBudgetWordsAndWordBytes(t *testing.T) {
	b := &Budget{}
	if got := b.WordsRemaining(); got != MaxWords {
		t.Fatalf("initial WordsRemaining = %d, want %d", got, MaxWords)
	}
	if got := b.WordBytesRemaining(); got != MaxWordBytes {
		t.Fatalf("initial WordBytesRemaining = %d, want %d", got, MaxWordBytes)
	}
	if err := b.Words(-1, 10); !errors.Is(err, ErrBudget) {
		t.Fatalf("negative count err = %v, want ErrBudget", err)
	}
	if err := b.Words(1, -1); !errors.Is(err, ErrBudget) {
		t.Fatalf("negative bytes err = %v, want ErrBudget", err)
	}
	if err := b.Words(1, MaxWordBytes+1); !errors.Is(err, ErrBudget) {
		t.Fatalf("oversized bytes err = %v, want ErrBudget", err)
	}
	if b.WordsRemaining() != MaxWords || b.WordBytesRemaining() != MaxWordBytes {
		t.Fatalf("rejected charges mutated budget: words=%d bytes=%d", b.WordsRemaining(), b.WordBytesRemaining())
	}

	if err := b.Words(100, MaxWordBytes-100); err != nil {
		t.Fatalf("valid Words charge failed: %v", err)
	}
	if got := b.WordsRemaining(); got != MaxWords-100 {
		t.Fatalf("WordsRemaining = %d, want %d", got, MaxWords-100)
	}
	if got := b.WordBytesRemaining(); got != 100 {
		t.Fatalf("WordBytesRemaining = %d, want 100", got)
	}
	if err := b.Words(1, 101); !errors.Is(err, ErrBudget) {
		t.Fatalf("over-byte charge err = %v, want ErrBudget", err)
	}
	if err := b.Words(1, 100); err != nil {
		t.Fatalf("exact remaining byte charge failed: %v", err)
	}
	if got := b.WordBytesRemaining(); got != 0 {
		t.Fatalf("WordBytesRemaining = %d, want 0", got)
	}
}

func TestWordJSONBytesUpperBoundsMarshal(t *testing.T) {
	cases := []Word{
		{Text: "a", X: 0, Y: 0, W: 0, H: 0},
		{Text: "hello", X: 72.15, Y: 700.25, W: 24.5, H: 12},
		{Text: `<script>&"\/`, X: -12.34, Y: 99999999.12, W: 0.01, H: 12.5},
		{Text: "line\n\t\r\x01sep\u2028\u2029", X: 1e-7, Y: 1e22, W: 1.5, H: 2.5},
		{Text: "世界😀café", X: 10, Y: 20, W: 30, H: 40},
		{Text: string([]byte{0xff, 0xfe}), X: 1, Y: 2, W: 3, H: 4},
	}
	for i, w := range cases {
		raw, err := json.Marshal(w)
		if err != nil {
			t.Fatalf("case %d Marshal failed: %v", i, err)
		}
		want := len(raw) + 1 // trailing comma in JSON array
		got := WordJSONBytes(w)
		if got < want {
			t.Errorf("case %d (%q): WordJSONBytes = %d < actual %d (%s)", i, w.Text, got, want, string(raw))
		}
		if got > want+8 {
			t.Errorf("case %d (%q): WordJSONBytes = %d is unexpectedly loose vs actual %d", i, w.Text, got, want)
		}
	}
	if got := WordJSONBytes(cases[0]); got != MinWordJSONBytes {
		t.Fatalf("minimum WordJSONBytes = %d, want MinWordJSONBytes (%d)", got, MinWordJSONBytes)
	}
}
