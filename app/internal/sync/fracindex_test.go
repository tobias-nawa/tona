// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package sync

import (
	"slices"
	"strings"
	"testing"
)

func TestValid(t *testing.T) {
	valid := []string{"1", "V", "z", "01", "0V", "a0b", "zzV", "0001"}
	for _, k := range valid {
		if !Valid(k) {
			t.Errorf("Valid(%q) = false, want true", k)
		}
	}
	invalid := []string{"", "0", "V0", "00", "a-b", "a b", "a_b", "V!", strings.Repeat("V", maxKeyLen+1)}
	for _, k := range invalid {
		if Valid(k) {
			t.Errorf("Valid(%q) = true, want false", k)
		}
	}
}

func TestBetweenBasicAndEdgeCases(t *testing.T) {
	if got := Between("", ""); got != "V" {
		t.Fatalf("Between('', '') = %q, want 'V'", got)
	}
	pairs := [][2]string{
		{"", "V"},
		{"", "1"},
		{"", "01"},
		{"V", ""},
		{"y", ""},
		{"z", ""},
		{"zz", ""},
		{"a", "c"},
		{"a", "b"},
		{"a", "aV"},
		{"a", "a1"},
		{"a", "a001"},
		{"az", "b"},
		{"a0z", "a1"},
		{"a0z", "a101"},
		{"a01", "a02"},
		{"1", "2"},
	}
	for _, p := range pairs {
		mid := Between(p[0], p[1])
		if !Valid(mid) {
			t.Fatalf("Between(%q, %q) = %q is invalid", p[0], p[1], mid)
		}
		if p[0] != "" && !(p[0] < mid) {
			t.Fatalf("expected %q < %q (Between(%q, %q))", p[0], mid, p[0], p[1])
		}
		if p[1] != "" && !(mid < p[1]) {
			t.Fatalf("expected %q < %q (Between(%q, %q))", mid, p[1], p[0], p[1])
		}
		// Must be deterministic across repeated calls.
		if mid2 := Between(p[0], p[1]); mid2 != mid {
			t.Fatalf("non-deterministic Between(%q, %q): %q vs %q", p[0], p[1], mid, mid2)
		}
	}
	for _, bad := range [][2]string{{"b", "a"}, {"V", "V"}, {"V0", "k"}, {"a", "b0"}, {"!", "z"}} {
		if got := Between(bad[0], bad[1]); got != "" {
			t.Fatalf("Between(%q, %q) = %q, want empty", bad[0], bad[1], got)
		}
	}
}

func TestBetweenMaxKeyLenCap(t *testing.T) {
	maxZ := strings.Repeat("z", maxKeyLen)
	if got := Between(maxZ, ""); got != "" {
		t.Fatalf("Between('z'*4096, '') = len(%d), want empty", len(got))
	}
	minKey := strings.Repeat("0", maxKeyLen-1) + "1"
	if got := Between("", minKey); got != "" {
		t.Fatalf("Between('', '0'*4095+'1') = len(%d), want empty", len(got))
	}
	adjLo := strings.Repeat("a", maxKeyLen-1) + "1"
	adjHi := strings.Repeat("a", maxKeyLen-1) + "2"
	if got := Between(adjLo, adjHi); got != "" {
		t.Fatalf("Between(adjacent 4096-byte keys) = len(%d), want empty", len(got))
	}

	// Keys one byte below maxKeyLen still produce a valid 4096-byte midpoint.
	nearMaxZ := strings.Repeat("z", maxKeyLen-1)
	if got := Between(nearMaxZ, ""); !Valid(got) || len(got) != maxKeyLen || !(nearMaxZ < got) {
		t.Fatalf("Between('z'*4095, '') invalid: len=%d valid=%v", len(got), Valid(got))
	}

	// Invariant check: every non-empty result is strictly Valid and within maxKeyLen.
	edgePairs := [][2]string{
		{maxZ, ""},
		{"", minKey},
		{adjLo, adjHi},
		{nearMaxZ, ""},
		{nearMaxZ, maxZ},
		{"", strings.Repeat("0", maxKeyLen-2) + "1"},
	}
	for _, p := range edgePairs {
		res := Between(p[0], p[1])
		if res != "" {
			if !Valid(res) || len(res) > maxKeyLen {
				t.Fatalf("Between produced invalid key len=%d", len(res))
			}
			if p[0] != "" && !(p[0] < res) {
				t.Fatalf("ordering violated: prev >= res")
			}
			if p[1] != "" && !(res < p[1]) {
				t.Fatalf("ordering violated: res >= next")
			}
		}
	}
}

func TestBetween1000SequentialHeadTailMiddle(t *testing.T) {
	const count = 1000

	t.Run("head", func(t *testing.T) {
		keys := make([]string, 0, count)
		cur := Between("", "")
		keys = append(keys, cur)
		for i := 1; i < count; i++ {
			next := Between("", cur)
			if !Valid(next) || !(next < cur) {
				t.Fatalf("head step %d: Between('', %q) = %q", i, cur, next)
			}
			keys = append(keys, next)
			cur = next
		}
		slices.Reverse(keys)
		assertStrictlySortedUnique(t, keys)
	})

	t.Run("tail", func(t *testing.T) {
		keys := make([]string, 0, count)
		cur := Between("", "")
		keys = append(keys, cur)
		for i := 1; i < count; i++ {
			next := Between(cur, "")
			if !Valid(next) || !(cur < next) {
				t.Fatalf("tail step %d: Between(%q, '') = %q", i, cur, next)
			}
			keys = append(keys, next)
			cur = next
		}
		assertStrictlySortedUnique(t, keys)
	})

	t.Run("middle", func(t *testing.T) {
		left, right := Between("", ""), ""
		right = Between(left, "")
		keys := []string{left, right}
		for i := 0; i < count; i++ {
			mid := Between(left, right)
			if !Valid(mid) || !(left < mid) || !(mid < right) {
				t.Fatalf("middle step %d: Between(%q, %q) = %q", i, left, right, mid)
			}
			keys = append(keys, mid)
			if i%2 == 0 {
				right = mid
			} else {
				left = mid
			}
		}
		slices.Sort(keys)
		assertStrictlySortedUnique(t, keys)
	})
}

func TestInitial(t *testing.T) {
	for _, n := range []int{0, 1, 2, 3, 10, 61, 62, 200, 1000} {
		keys := Initial(n)
		if len(keys) != n {
			t.Fatalf("Initial(%d) returned %d keys", n, len(keys))
		}
		assertStrictlySortedUnique(t, keys)
	}
	if len(Initial(-5)) != 0 {
		t.Fatal("Initial(-5) must return empty slice")
	}
}

func assertStrictlySortedUnique(t *testing.T, keys []string) {
	t.Helper()
	seen := make(map[string]bool, len(keys))
	for i, k := range keys {
		if !Valid(k) {
			t.Fatalf("key[%d] = %q is invalid", i, k)
		}
		if seen[k] {
			t.Fatalf("duplicate key %q at index %d", k, i)
		}
		seen[k] = true
		if i > 0 && !(keys[i-1] < k) {
			t.Fatalf("ordering broken at %d: %q >= %q", i, keys[i-1], k)
		}
	}
}
