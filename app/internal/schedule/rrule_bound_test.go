// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"testing"
	"time"
)

// occurrences walks NextAfter from DTSTART until it reports the end or limit is reached.
func occurrences(t *testing.T, raw string, start time.Time, limit int) []time.Time {
	t.Helper()
	r, err := ParseRule(raw)
	if err != nil {
		t.Fatalf("ParseRule(%q): %v", raw, err)
	}
	var out []time.Time
	after := start.Add(-time.Minute)
	for len(out) < limit {
		next, ok := NextAfter(r, start, after)
		if !ok {
			break
		}
		out = append(out, next)
		after = next
	}
	return out
}

func TestNextAfterYearlyCountPastTwelveYears(t *testing.T) {
	start := time.Date(2026, 3, 10, 9, 0, 0, 0, time.UTC)
	got := occurrences(t, "FREQ=YEARLY;COUNT=20", start, 25)
	if len(got) != 20 {
		t.Fatalf("got %d occurrences, want 20", len(got))
	}
	if want := start.AddDate(19, 0, 0); !got[19].Equal(want) {
		t.Fatalf("occurrence 20 = %v, want %v", got[19], want)
	}
}

func TestNextAfterMonthlyCount240(t *testing.T) {
	start := time.Date(2026, 1, 15, 8, 0, 0, 0, time.UTC)
	r, err := ParseRule("FREQ=MONTHLY;COUNT=240")
	if err != nil {
		t.Fatal(err)
	}
	last := start.AddDate(0, 239, 0)
	got, ok := NextAfter(r, start, last.Add(-time.Minute))
	if !ok || !got.Equal(last) {
		t.Fatalf("occurrence 240 = (%v, %v), want %v", got, ok, last)
	}
	if extra, ok := NextAfter(r, start, last); ok {
		t.Fatalf("expected end after COUNT=240, got %v", extra)
	}
}

func TestNextAfterLeapDayCount(t *testing.T) {
	start := time.Date(2028, 2, 29, 7, 0, 0, 0, time.UTC)
	got := occurrences(t, "FREQ=YEARLY;COUNT=5", start, 10)
	if len(got) != 5 || !got[4].Equal(time.Date(2044, 2, 29, 7, 0, 0, 0, time.UTC)) {
		t.Fatalf("leap-day occurrences = %v, want 5 ending 2044-02-29", got)
	}
}

func TestNextAfterYearlyIntervalPastTwelveYears(t *testing.T) {
	start := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	got := occurrences(t, "FREQ=YEARLY;INTERVAL=15", start, 3)
	want := []time.Time{start, start.AddDate(15, 0, 0), start.AddDate(30, 0, 0)}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if !got[i].Equal(want[i]) {
			t.Fatalf("occurrence %d = %v, want %v", i+1, got[i], want[i])
		}
	}
}

func TestNextAfterImpossibleRuleEndsFast(t *testing.T) {
	start := time.Date(2026, 1, 1, 9, 0, 0, 0, time.UTC)
	for _, raw := range []string{
		"FREQ=YEARLY;BYMONTH=2;BYMONTHDAY=30",
		"FREQ=YEARLY;BYMONTH=2;BYMONTHDAY=30;COUNT=100000",
		"FREQ=MONTHLY;INTERVAL=1000;BYMONTH=2;BYMONTHDAY=30;COUNT=100000",
	} {
		r, err := ParseRule(raw)
		if err != nil {
			t.Fatalf("ParseRule(%q): %v", raw, err)
		}
		t0 := time.Now()
		if got, ok := NextAfter(r, start, start); ok {
			t.Fatalf("NextAfter(%q) = %v, want no occurrence", raw, got)
		}
		if took := time.Since(t0); took > time.Second {
			t.Fatalf("NextAfter(%q) took %v", raw, took)
		}
	}
}
