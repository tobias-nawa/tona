// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package sync

import (
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

func TestCompareTSAndNormalizeTS(t *testing.T) {
	if CompareTS("2026-12-09T14:15:00Z", "2026-12-09T14:15:00.5Z") >= 0 {
		t.Fatal("expected fractional second timestamp to sort after whole second")
	}
	if CompareTS("2026-12-09T15:15:00+01:00", "2026-12-09T14:15:00Z") != 0 {
		t.Fatal("expected equivalent UTC and +01:00 instants to compare equal")
	}
	if CompareTS("2026-12-09T14:15:00.100Z-0001-a", "2026-12-09T14:15:00.100Z-0002-a") >= 0 {
		t.Fatal("expected HLC counter suffix to break equal-instant ties")
	}
	if CompareTS("", "2026-12-09T14:15:00Z") >= 0 {
		t.Fatal("expected empty timestamp to sort before non-empty")
	}

	now := time.Date(2026, 12, 9, 14, 20, 0, 0, time.UTC)
	norm, ok := NormalizeTS("", now)
	if !ok || norm != "2026-12-09T14:20:00.000000000Z" {
		t.Fatalf("NormalizeTS empty = (%q, %v)", norm, ok)
	}
	if _, ok := NormalizeTS("not-a-timestamp", now); ok {
		t.Fatal("expected invalid timestamp to be rejected")
	}
}

func TestConflictCopyName(t *testing.T) {
	at := time.Date(2026, 12, 9, 14, 20, 35, 0, time.UTC)
	got := ConflictCopyName("Plan", at, 1, 80)
	if got != "Plan (Offline conflict 2026-12-09 1420)" {
		t.Fatalf("ConflictCopyName = %q", got)
	}
	got2 := ConflictCopyName("Plan", at, 2, 80)
	if got2 != "Plan (Offline conflict 2026-12-09 1420 2)" {
		t.Fatalf("ConflictCopyName attempt 2 = %q", got2)
	}
	longBase := strings.Repeat("a", 75)
	trimmed := ConflictCopyName(longBase, at, 1, 80)
	if utf8.RuneCountInString(trimmed) > 80 {
		t.Fatalf("ConflictCopyName exceeded maxRunes: %d (%q)", utf8.RuneCountInString(trimmed), trimmed)
	}
}

func TestNormalizeTSBounds(t *testing.T) {
	now := time.Date(2026, 12, 10, 10, 0, 0, 0, time.UTC)
	for _, bad := range []string{
		"2026-12-10T10:00:00Z-" + strings.Repeat("a", 64),
		"2026-12-10T10:00:00Z-with space",
		"2026-12-10T10:00:00Z-" + strings.Repeat("a", MaxHLCSuffixLen+1),
	} {
		if _, ok := NormalizeTS(bad, now); ok {
			t.Errorf("NormalizeTS(%q) accepted", bad)
		}
	}
	got, ok := NormalizeTS("2999-01-01T00:00:00Z-ab", now)
	if !ok || !strings.HasPrefix(got, "2026-12-10T10:00:00.000000000Z-ab") {
		t.Fatalf("far future = (%q, %v), want clamp to now keeping suffix", got, ok)
	}
	near := now.Add(MaxClockSkew - time.Second).Format(time.RFC3339Nano)
	if got, ok := NormalizeTS(near, now); !ok || got == now.Format(FixedNanoLayout) {
		t.Fatalf("near-future must pass unchanged, got (%q, %v)", got, ok)
	}
	if _, ok := NormalizeTS("2999-01-01T00:00:00Z", time.Time{}); !ok {
		t.Fatal("zero now must not clamp or reject")
	}
}

func FuzzNormalizeTS(f *testing.F) {
	for _, s := range []string{"", "2026-12-10T10:00:00Z", "2026-12-10T10:00:00.000000000Z-a", "2999-01-01T00:00:00Z-x", "garbage"} {
		f.Add(s)
	}
	now := time.Date(2026, 12, 10, 10, 0, 0, 0, time.UTC)
	f.Fuzz(func(t *testing.T, raw string) {
		got, ok := NormalizeTS(raw, now)
		if !ok {
			return
		}
		if len(got) > MaxClientTSLen+len(FixedNanoLayout) {
			t.Fatalf("normalized %q too long", got)
		}
		parsed, suffix, pok := ParseTS(got)
		if !pok {
			t.Fatalf("normalized %q does not parse", got)
		}
		if parsed.After(now.Add(MaxClockSkew)) {
			t.Fatalf("normalized %q beyond skew bound", got)
		}
		if suffix != "" && !validHLCSuffix(suffix) {
			t.Fatalf("bad suffix in %q", got)
		}
	})
}
