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
