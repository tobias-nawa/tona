// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package doc

import (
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
