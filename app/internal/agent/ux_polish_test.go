// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func TestInlineCreateAndUpdateChart(t *testing.T) {
	dir := t.TempDir()
	st, err := canvas.Open(filepath.Join(dir, "canvas"), func(string, string) bool { return false })
	if err != nil {
		t.Fatal(err)
	}
	chatID := strings.Repeat("ab", 16)
	c := &Canvas{Store: st, Chat: chatID}

	res := c.Call("create_chart", `{
		"title": "5-Day Forecast - Berlin",
		"kind": "line",
		"unit": "°C",
		"categories": ["Mon", "Tue", "Wed", "Thu", "Fri"],
		"series": [
			{"name": "High", "values": [17, 19, 21, 18, 16]},
			{"name": "Low", "values": [9, 10, 12, 11, 8]}
		]
	}`)
	if res.Failed || !res.Changed {
		t.Fatalf("create_chart inline failed: %+v", res)
	}
	if !strings.Contains(res.Text, "Source: inline data") {
		t.Errorf("unexpected report: %s", res.Text)
	}
	blocks, err := st.List(chatID)
	if err != nil || len(blocks) != 1 || blocks[0].Content.Chart == nil {
		t.Fatalf("expected 1 chart block, got %+v (%v)", blocks, err)
	}
	blkID := blocks[0].ID

	// Follow-up update_chart without re-sending categories/series switches kind and creates v2.
	upd := c.Call("update_chart", `{"id":"`+blkID+`","kind":"bar","unit":"°F"}`)
	if upd.Failed || !upd.Changed {
		t.Fatalf("update_chart inline failed: %+v", upd)
	}
	got, err := st.Get(chatID, blkID)
	if err != nil {
		t.Fatal(err)
	}
	if got.Rev != 2 || got.Content.Chart.Spec.Kind != "bar" || got.Content.Chart.Spec.Unit != "°F" {
		t.Errorf("unexpected updated chart: rev=%d spec=%+v", got.Rev, got.Content.Chart.Spec)
	}
}

func TestInlineCreateChartErrors(t *testing.T) {
	st, err := canvas.Open(filepath.Join(t.TempDir(), "canvas"), func(string, string) bool { return false })
	if err != nil {
		t.Fatal(err)
	}
	c := &Canvas{Store: st, Chat: strings.Repeat("cd", 16)}
	bad := c.Call("create_chart", `{"title":"Bad","kind":"bar","categories":["A","B"],"series":[{"name":"X","values":[1]}]}`)
	if !bad.Failed {
		t.Errorf("expected mismatch error, got %+v", bad)
	}
	empty := c.Call("create_chart", `{"title":"Empty","kind":"bar"}`)
	if !empty.Failed {
		t.Errorf("expected missing source/inline error, got %+v", empty)
	}
}

func TestChatSystemPromptAndNotesPrompt(t *testing.T) {
	fixed := time.Date(2026, 12, 8, 16, 45, 59, 0, time.UTC)
	got := chatSystemAt(fixed)
	for _, want := range []string{
		"Current date: 2026-12-08 (UTC).",
		"If you do not know or a tool returns no matching data, say so clearly instead of guessing.",
		"inline categories and series",
		"cannot open archives directly",
		"document library",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("ChatSystem missing %q in:\n%s", want, got)
		}
	}
	// KV-cache safety: time of day (hours/minutes/seconds) must never appear in the system prompt.
	if strings.Contains(got, "16:45") || strings.Contains(got, ":59") {
		t.Errorf("ChatSystem leaked time-of-day into prompt: %s", got)
	}

	notesSys := system("Projects/Plan")
	for _, want := range []string{
		"Answer in the user's language.",
		"If you do not know, say so clearly instead of guessing.",
	} {
		if !strings.Contains(notesSys, want) {
			t.Errorf("notes system() missing %q in:\n%s", want, notesSys)
		}
	}
}

func TestListSourcesLabelsArchive(t *testing.T) {
	dir := t.TempDir()
	srcStore, err := sources.Open(filepath.Join(dir, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := srcStore.Add("tax-backup.zip", sources.Uploaded, "Uploaded", strings.NewReader("PK\x03\x04dummy")); err != nil {
		t.Fatal(err)
	}
	c := &Canvas{Sources: srcStore}
	res := c.Call("list_sources", `{}`)
	if res.Failed || !strings.Contains(res.Text, "tax-backup.zip | archive") {
		t.Errorf("list_sources output = %q (failed=%v)", res.Text, res.Failed)
	}
}
