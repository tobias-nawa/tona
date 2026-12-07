// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"testing"
	"time"
)

func TestParseAndNextRule(t *testing.T) {
	loc := time.UTC
	start := time.Date(2026, 12, 2, 9, 0, 0, 0, loc) // Wed 2 Dec 2026

	cases := []struct {
		raw      string
		wantStr  string
		after    time.Time
		wantNext time.Time
		wantWord string
	}{
		{
			raw:      "FREQ=DAILY",
			wantStr:  "FREQ=DAILY",
			after:    start,
			wantNext: time.Date(2026, 12, 3, 9, 0, 0, 0, loc),
			wantWord: "9:00, daily",
		},
		{
			raw:      "RRULE:FREQ=WEEKLY;BYDAY=FR",
			wantStr:  "FREQ=WEEKLY;BYDAY=FR",
			after:    start,
			wantNext: time.Date(2026, 12, 4, 9, 0, 0, 0, loc),
			wantWord: "9:00, weekly",
		},
		{
			raw:      "FREQ=MONTHLY;BYDAY=1MO",
			wantStr:  "FREQ=MONTHLY;BYDAY=1MO",
			after:    start,
			wantNext: time.Date(2026, 12, 7, 9, 0, 0, 0, loc), // first Monday of Dec 2026
			wantWord: "9:00, first Monday each month",
		},
		{
			raw:      "FREQ=MONTHLY;BYDAY=1MO",
			wantStr:  "FREQ=MONTHLY;BYDAY=1MO",
			after:    time.Date(2026, 12, 7, 9, 0, 0, 0, loc),
			wantNext: time.Date(2027, 1, 4, 9, 0, 0, 0, loc), // first Monday of Jan 2027
			wantWord: "9:00, first Monday each month",
		},
		{
			raw:      "FREQ=MONTHLY;BYDAY=-1FR",
			wantStr:  "FREQ=MONTHLY;BYDAY=-1FR",
			after:    start,
			wantNext: time.Date(2026, 12, 25, 9, 0, 0, 0, loc), // last Friday of Dec 2026
			wantWord: "9:00, last Friday each month",
		},
		{
			raw:      "FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR",
			wantStr:  "FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR",
			after:    time.Date(2026, 12, 4, 9, 0, 0, 0, loc), // Fri
			wantNext: time.Date(2026, 12, 7, 9, 0, 0, 0, loc), // Mon
			wantWord: "9:00, weekdays",
		},
		{
			raw:      "FREQ=MONTHLY;BYMONTHDAY=15",
			wantStr:  "FREQ=MONTHLY;BYMONTHDAY=15",
			after:    start,
			wantNext: time.Date(2026, 12, 15, 9, 0, 0, 0, loc),
			wantWord: "9:00, monthly",
		},
	}

	for _, tc := range cases {
		r, err := ParseRule(tc.raw)
		if err != nil {
			t.Fatalf("ParseRule(%q): %v", tc.raw, err)
		}
		if got := r.String(); got != tc.wantStr {
			t.Errorf("ParseRule(%q).String() = %q, want %q", tc.raw, got, tc.wantStr)
		}
		got, ok := NextAfter(r, start, tc.after)
		if !ok || !got.Equal(tc.wantNext) {
			t.Errorf("NextAfter(%q) = (%v, %v), want %v", tc.raw, got, ok, tc.wantNext)
		}
		if w := FormatRule(r, got); w != tc.wantWord {
			t.Errorf("FormatRule(%q) = %q, want %q", tc.raw, w, tc.wantWord)
		}
	}
}

func TestParseRuleRejectsInvalid(t *testing.T) {
	for _, bad := range []string{"", "FREQ=HOURLY", "BYDAY=MO", "FREQ=DAILY;INTERVAL=0", "FREQ=DAILY;UNKNOWN=1", "FREQ=MONTHLY;BYDAY=9MO"} {
		if _, err := ParseRule(bad); err == nil {
			t.Errorf("ParseRule(%q) succeeded, want error", bad)
		}
	}
}

func TestRuleCountAndUntil(t *testing.T) {
	start := time.Date(2026, 12, 1, 8, 0, 0, 0, time.UTC)
	r, err := ParseRule("FREQ=DAILY;COUNT=2")
	if err != nil {
		t.Fatal(err)
	}
	first, ok := NextAfter(r, start, start.Add(-time.Minute))
	if !ok || !first.Equal(start) {
		t.Fatalf("first = %v, %v", first, ok)
	}
	second, ok := NextAfter(r, start, first)
	if !ok || !second.Equal(start.AddDate(0, 0, 1)) {
		t.Fatalf("second = %v, %v", second, ok)
	}
	if third, ok := NextAfter(r, start, second); ok {
		t.Fatalf("expected stop after COUNT=2, got %v", third)
	}
}

func TestParseWhenPlainWords(t *testing.T) {
	now := time.Date(2026, 12, 2, 10, 0, 0, 0, time.UTC) // Wed 2 Dec 2026 10:00

	cases := []struct {
		in        string
		wantRRule string
		wantDue   time.Time
	}{
		{"every first Monday 9:00", "FREQ=MONTHLY;BYDAY=1MO", time.Date(2026, 12, 7, 9, 0, 0, 0, time.UTC)},
		{"every Friday 8:00", "FREQ=WEEKLY;BYDAY=FR", time.Date(2026, 12, 4, 8, 0, 0, 0, time.UTC)},
		{"every last Friday 16:30", "FREQ=MONTHLY;BYDAY=-1FR", time.Date(2026, 12, 25, 16, 30, 0, 0, time.UTC)},
		{"weekdays 8:30", "FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR", time.Date(2026, 12, 3, 8, 30, 0, 0, time.UTC)},
		{"daily 7:00", "FREQ=DAILY", time.Date(2026, 12, 3, 7, 0, 0, 0, time.UTC)},
		{"monthly on the 15th 8:00", "FREQ=MONTHLY;BYMONTHDAY=15", time.Date(2026, 12, 15, 8, 0, 0, 0, time.UTC)},
		{"tomorrow 9:00", "", time.Date(2026, 12, 3, 9, 0, 0, 0, time.UTC)},
		{"15 Dec 8:00", "", time.Date(2026, 12, 15, 8, 0, 0, 0, time.UTC)},
		{"2026-12-22 9:00", "", time.Date(2026, 12, 22, 9, 0, 0, 0, time.UTC)},
		{"in 30 minutes", "", time.Date(2026, 12, 2, 10, 30, 0, 0, time.UTC)},
		{"2:30 pm", "", time.Date(2026, 12, 2, 14, 30, 0, 0, time.UTC)},
	}

	for _, tc := range cases {
		got, err := ParseWhen(tc.in, now)
		if err != nil {
			t.Fatalf("ParseWhen(%q): %v", tc.in, err)
		}
		if got.RRule != tc.wantRRule {
			t.Errorf("ParseWhen(%q).RRule = %q, want %q", tc.in, got.RRule, tc.wantRRule)
		}
		if !got.DueAt.Equal(tc.wantDue) {
			t.Errorf("ParseWhen(%q).DueAt = %v, want %v", tc.in, got.DueAt, tc.wantDue)
		}
		if got.Summary == "" || got.NextLabel == "" {
			t.Errorf("ParseWhen(%q) missing summary/next: %+v", tc.in, got)
		}
	}

	if _, err := ParseWhen("gibberish words", now); err == nil {
		t.Error("expected error for gibberish")
	}
}
