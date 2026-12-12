// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

func TestComputeAOTaxDeadlinePost2025AndShifts(t *testing.T) {
	// 2025-03-10 (Mon) + 4 days (AO 122 Abs. 2) = 2025-03-14 (Fri) + 1 month = 2025-04-14 (Mon).
	c1, ok := ComputeDeadline("Tax", "2025-03-10", "Einspruch innerhalb eines Monats nach Bekanntgabe.")
	if !ok || c1.Date != "2025-04-14" || !strings.Contains(c1.Calculation, "AO 122") {
		t.Fatalf("basic 2025 tax deadline wrong: ok=%v calc=%+v", ok, c1)
	}

	// 2025-04-02 (Wed) + 4 days = 2025-04-06 (Sun) -> 2025-04-07 (Mon, AO 108 Abs. 3) + 1 month = 2025-05-07 (Wed).
	c2, ok := ComputeDeadline("Tax", "2025-04-02", "Objection within one month after notification.")
	if !ok || c2.Date != "2025-05-07" || !strings.Contains(c2.Calculation, "AO 108") {
		t.Fatalf("weekend shift tax deadline wrong: ok=%v calc=%+v", ok, c2)
	}

	// 2025-04-14 (Mon) + 4 days = 2025-04-18 (Good Friday) -> shifted past Sat/Sun/Easter Monday to 2025-04-22 (Tue)
	// + 1 month = 2025-05-22 (Thu).
	c3, ok := ComputeDeadline("Tax", "2025-04-14", "innerhalb eines Monats nach Bekanntgabe")
	if !ok || c3.Date != "2025-05-22" {
		t.Fatalf("Easter holiday shift tax deadline wrong: ok=%v calc=%+v", ok, c3)
	}

	// Pre-2025 letter uses 3-day fiction: 2024-06-03 (Mon) + 3d = 2024-06-06 + 1m = 2024-07-06 (Sat) -> 2024-07-08 (Mon).
	c4, ok := ComputeDeadline("Tax", "2024-06-03", "innerhalb eines Monats nach Bekanntgabe")
	if !ok || c4.Date != "2024-07-08" || !strings.Contains(c4.Calculation, "+ 3 days") {
		t.Fatalf("pre-2025 3-day tax deadline wrong: ok=%v calc=%+v", ok, c4)
	}
}

func TestComputeRelativeAndExplicitDeadlines(t *testing.T) {
	c1, ok := ComputeDeadline("Invoice", "2025-03-10", "Zahlbar innerhalb von 14 Tagen ohne Abzug.")
	if !ok || c1.Date != "2025-03-24" || c1.Rule != "relative_days" {
		t.Fatalf("relative days failed: ok=%v %+v", ok, c1)
	}
	c2, ok := ComputeDeadline("Letter", "2025-03-10", "Please reply within 2 weeks.")
	if !ok || c2.Date != "2025-03-24" || c2.Rule != "relative_weeks" {
		t.Fatalf("relative weeks failed: ok=%v %+v", ok, c2)
	}
	c3, ok := ComputeDeadline("Invoice", "2025-03-10", "Bitte zahlen bis zum 31.03.2025.")
	if !ok || c3.Date != "2025-03-31" || c3.Rule != "explicit_date" {
		t.Fatalf("explicit date failed: ok=%v %+v", ok, c3)
	}
}

func TestDeadlinesListStatusAndICSExport(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	now := time.Date(2025, 3, 20, 10, 0, 0, 0, time.UTC)

	for _, tc := range [][2]string{
		{"soon.txt", "Invoice\nFrom: PowerCo\nDate: 2025-03-10\nTotal: 90.00 EUR\nZahlbar innerhalb von 14 Tagen\n"},
		{"overdue.txt", "Invoice\nFrom: WaterCo\nDate: 2025-03-01\nTotal: 45.00 EUR\nDue by: 2025-03-15\n"},
		{"tax.txt", "Tax Assessment\nFrom: Finanzamt\nDate: 2025-03-10\nEinspruch innerhalb eines Monats nach Bekanntgabe.\n"},
	} {
		if _, err := st.Ingest(ctx, tc[0], []byte(tc[1]), nil); err != nil {
			t.Fatal(err)
		}
	}
	items, err := st.Deadlines(now)
	if err != nil || len(items) != 3 {
		t.Fatalf("expected 3 deadlines, got %d (%v)", len(items), err)
	}
	if items[0].Date != "2025-03-15" || items[0].Status != DeadlineOverdue || items[0].DaysLeft != -5 {
		t.Fatalf("first deadline should be overdue: %+v", items[0])
	}
	if items[1].Date != "2025-03-24" || items[1].Status != DeadlineSoon || items[1].DaysLeft != 4 {
		t.Fatalf("second deadline should be soon: %+v", items[1])
	}
	if items[2].Date != "2025-04-14" || items[2].Status != DeadlineUpcoming || !strings.Contains(items[2].Calculation, "AO 122") {
		t.Fatalf("third deadline should be upcoming AO tax: %+v", items[2])
	}
	assertICSExport(t, items, now)
}

func assertICSExport(t *testing.T, items []DeadlineItem, now time.Time) {
	t.Helper()
	ics := RenderDeadlinesICS(items, now)
	for _, want := range []string{
		"BEGIN:VCALENDAR\r\n",
		"VERSION:2.0\r\n",
		"DTSTART;VALUE=DATE:20250414\r\n",
		"DTEND;VALUE=DATE:20250415\r\n",
		"BEGIN:VALARM\r\n",
		"TRIGGER:-P7D\r\n",
		"TRIGGER:-P1D\r\n",
		"END:VCALENDAR\r\n",
	} {
		if !strings.Contains(ics, want) {
			t.Errorf("ICS missing %q:\n%s", want, ics)
		}
	}
}

func TestRetentionPolicyAndPastRetentionFilter(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()

	oldInv, err := st.Ingest(ctx, "old-inv.txt", []byte("Invoice\nFrom: OldCo\nDate: 2015-05-10\nTotal: 50.00 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if oldInv.RetainUntil != "2023-12-31" || !oldInv.PastRetention {
		t.Fatalf("expected 2015 invoice retain_until 2023-12-31 past retention: %+v", oldInv)
	}
	if _, err := st.Ingest(ctx, "new-inv.txt", []byte("Invoice\nFrom: NewCo\nDate: 2025-05-10\nTotal: 50.00 EUR\n"), nil); err != nil {
		t.Fatal(err)
	}

	now := time.Date(2026, 1, 15, 0, 0, 0, 0, time.UTC)
	past, counts, err := st.List(Filter{View: "past_retention", Now: now})
	if err != nil || len(past) != 1 || past[0].ID != oldInv.ID || counts.PastRetention != 1 || counts.All != 2 {
		t.Fatalf("past_retention view wrong: len=%d counts=%+v err=%v", len(past), counts, err)
	}
	// Verify user can customize retention years (e.g. Invoice -> 15 years makes 2015 not yet past retention).
	if _, err := st.UpdateRetentionPolicies([]RetentionPolicy{{DocType: "Invoice", Years: 15}}); err != nil {
		t.Fatal(err)
	}
	past2, _, err := st.List(Filter{View: "past_retention", Now: now})
	if err != nil || len(past2) != 0 {
		t.Fatalf("expected 0 past_retention after raising Invoice to 15 years, got %d (%v)", len(past2), err)
	}
}

type fakeDeadlineSink struct {
	synced map[string]time.Time
}

func (f *fakeDeadlineSink) SyncDocumentDeadline(docID, _, _ string, due time.Time) error {
	f.synced[docID] = due
	return nil
}

func TestDeadlineSinkSyncsOnIngest(t *testing.T) {
	st := mustOpen(t)
	sink := &fakeDeadlineSink{synced: map[string]time.Time{}}
	st.DeadlinesSink = sink
	doc, err := st.Ingest(context.Background(), "tax.txt", []byte("Tax Notice\nFrom: Finanzamt\nDate: 2025-03-10\nWithin one month after notification.\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if due, ok := sink.synced[doc.ID]; !ok || due.Format("2006-01-02") != "2025-04-14" {
		t.Fatalf("expected deadline sink sync to 2025-04-14, got ok=%v due=%v", ok, due)
	}
}

func TestWriteICSLineAndRenderInvalidUTF8(t *testing.T) {
	badRun := strings.Repeat("\x80", 100)
	for _, tc := range []struct {
		name string
		line string
	}{
		{"raw_continuation_run", badRun},
		{"summary_prefix_run", "SUMMARY:" + badRun},
		{"folded_mixed_invalid", "SUMMARY:" + strings.Repeat("a\x80", 60)},
	} {
		var sb strings.Builder
		writeICSLine(&sb, tc.line)
		out := sb.String()
		if !utf8.ValidString(out) {
			t.Fatalf("%s: output is not valid UTF-8: %q", tc.name, out)
		}
		if !strings.HasSuffix(out, "\r\n") {
			t.Fatalf("%s: output missing CRLF suffix: %q", tc.name, out)
		}
	}

	now := time.Date(2025, 3, 20, 10, 0, 0, 0, time.UTC)
	ics := RenderDeadlinesICS([]DeadlineItem{{
		DocID:   "doc-bad-utf8",
		Title:   badRun,
		Sender:  "PowerCo",
		DocType: "Invoice",
		Date:    "2025-04-14",
	}}, now)
	if !utf8.ValidString(ics) {
		t.Fatalf("RenderDeadlinesICS produced invalid UTF-8")
	}
	if !strings.HasSuffix(ics, "\r\n") || !strings.Contains(ics, "END:VCALENDAR\r\n") {
		t.Fatalf("RenderDeadlinesICS missing expected CRLF termination:\n%s", ics)
	}
}

func TestValidateUploadInputAndIngestInvalidUTF8(t *testing.T) {
	rawName := strings.Repeat("\x80", 80) + ".txt"
	body := []byte("Invoice\nFrom: PowerCo\nDate: 2025-03-10\nDue by: 2025-03-25\n")

	cleanName, err := validateUploadInput(rawName, body)
	if err != nil {
		t.Fatalf("validateUploadInput failed: %v", err)
	}
	if !utf8.ValidString(cleanName) || strings.Contains(cleanName, "\x80") {
		t.Fatalf("expected valid sanitized UTF-8 filename, got %q", cleanName)
	}
	if !strings.HasSuffix(cleanName, ".txt") {
		t.Fatalf("expected .txt suffix preserved, got %q", cleanName)
	}

	st := mustOpen(t)
	doc, err := st.Ingest(context.Background(), rawName, body, nil)
	if err != nil {
		t.Fatalf("Ingest failed: %v", err)
	}
	if !utf8.ValidString(doc.OrigName) || !utf8.ValidString(doc.Title) {
		t.Fatalf("ingested metadata contains invalid UTF-8: orig=%q title=%q", doc.OrigName, doc.Title)
	}

	now := time.Date(2025, 3, 20, 10, 0, 0, 0, time.UTC)
	items, err := st.Deadlines(now)
	if err != nil || len(items) != 1 {
		t.Fatalf("expected 1 deadline, got %d (%v)", len(items), err)
	}
	ics := RenderDeadlinesICS(items, now)
	if !utf8.ValidString(ics) || !strings.HasSuffix(ics, "\r\n") {
		t.Fatalf("ICS export invalid after invalid-UTF-8 upload")
	}
}
