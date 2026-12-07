// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"path/filepath"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/schedule"
)

// seedSchedule fills the Scheduled list with upcoming entries matching the design draft (none overdue at startup).
func seedSchedule(dir string) (*schedule.Store, error) {
	s, err := schedule.Open(filepath.Join(dir, "scheduled.db"))
	if err != nil {
		return nil, err
	}
	base := time.Now().Add(48 * time.Hour).Truncate(time.Hour)
	weekly, err := s.Create(schedule.CreateInput{
		Title: "Weekly deadlines", Details: "Coder small · reads Documents, writes the note Home",
		Kind: schedule.KindAgent, Creator: schedule.CreatorAgent,
		Model: "Coder small", Prompt: "Check upcoming deadlines and update Home.",
		Permissions: schedule.Permissions{ReadDocuments: true, WriteNotes: true}, ExpectedDurationSec: 45,
		RRule: "FREQ=WEEKLY;BYDAY=FR", DTStart: base, DueAt: base,
	})
	if err != nil {
		return nil, err
	}
	if _, err := s.RecordRun(weekly.ID, schedule.RunResult{
		At: time.Now().Add(-7 * 24 * time.Hour), Model: "Coder small", Summary: "3 deadlines found, 41 s, model unloaded after",
		DurationMS: 41000, ResultRef: "Home.md", Status: "ok",
		UndoSnapshotJSON: `{"notes":[{"path":"Home","existed_before":true,"previous_text":"# Home\n\nStart here. See [Garden](Home/Garden.md).\n"}]}`,
	}); err != nil {
		return nil, err
	}
	if _, err := s.UpsertDocumentDeadline(schedule.DocumentDeadline{
		SourceRef: "doc:electricity-dec-2025:debit",
		Title:     "Electricity direct debit 87.40 EUR",
		Details:   "From the document Electricity bill December 2025",
		DueAt:     base.Add(5 * 24 * time.Hour),
	}); err != nil {
		return nil, err
	}
	for _, in := range []schedule.CreateInput{
		{Title: "Tax objection: decide", Details: "deadline 2 Jan 2027", DueAt: base.Add(10 * 24 * time.Hour)},
		{Title: "Send invoices", RRule: "FREQ=MONTHLY;BYDAY=1MO", DTStart: base.Add(14 * 24 * time.Hour), DueAt: base.Add(14 * 24 * time.Hour)},
		{Title: "AWS bill: add to costs", Details: "waits for the invoice in Documents, then updates the chart",
			Kind: schedule.KindAgent, Creator: schedule.CreatorAgent,
			RRule: "FREQ=MONTHLY;BYMONTHDAY=1", DTStart: base.Add(20 * 24 * time.Hour), DueAt: base.Add(20 * 24 * time.Hour)},
	} {
		if _, err := s.Create(in); err != nil {
			return nil, err
		}
	}
	return s, nil
}

type schedChatReq struct {
	Messages []struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	} `json:"messages"`
}

// handleScheduleChat serves deterministic schedule tool flows and scheduled agent job runs in uifixture.
func handleScheduleChat(w http.ResponseWriter, r *http.Request) bool {
	if r.URL.Path != "/v1/chat/completions" {
		return false
	}
	raw, err := io.ReadAll(io.LimitReader(r.Body, 128<<10))
	if err != nil {
		return false
	}
	r.Body = io.NopCloser(strings.NewReader(string(raw)))
	var req schedChatReq
	if json.Unmarshal(raw, &req) != nil {
		return false
	}
	var sysMsg, lastUser, lastTool string
	toolCount := 0
	for _, m := range req.Messages {
		switch m.Role {
		case "system":
			sysMsg = m.Content
		case "user":
			lastUser = m.Content
			lastTool = ""
			toolCount = 0
		case "tool":
			lastTool = m.Content
			toolCount++
		}
	}
	if strings.Contains(sysMsg, "running a scheduled background job") {
		return serveScheduledJobRun(w, toolCount)
	}
	low := strings.ToLower(lastUser)
	switch {
	case strings.Contains(low, "remind me"):
		return serveOneOffReminderFlow(w, toolCount)
	case strings.Contains(low, "weekly job"):
		return serveWeeklyAgentJobFlow(w, toolCount, lastTool)
	default:
		return false
	}
}

func serveOneOffReminderFlow(w http.ResponseWriter, toolCount int) bool {
	if toolCount == 0 {
		writeSchedToolSSE(w, "call_sch_1", "schedule",
			`{"action":"add","title":"Call dentist","when":"tomorrow 9:00","kind":"reminder","for_whom":"user"}`)
		return true
	}
	writeSchedTextSSE(w, "Reminder set: Call dentist tomorrow at 9:00.")
	return true
}

func serveWeeklyAgentJobFlow(w http.ResponseWriter, toolCount int, lastTool string) bool {
	if toolCount == 0 {
		writeSchedToolSSE(w, "call_sch_2", "schedule",
			`{"action":"add","title":"Weekly invoice audit","when":"every Friday 8:00","kind":"agent","for_whom":"agent","model":"Coder small","expected_duration_sec":45,"permissions":{"read_documents":true,"write_notes":true},"prompt":"Review unpaid invoices and update Home."}`)
		return true
	}
	if strings.Contains(strings.ToLower(lastTool), "declined") {
		writeSchedTextSSE(w, "Understood, nothing was scheduled.")
		return true
	}
	writeSchedTextSSE(w, "Scheduled Weekly invoice audit every Friday at 8:00.")
	return true
}

func serveScheduledJobRun(w http.ResponseWriter, toolCount int) bool {
	if toolCount == 0 {
		writeSchedToolSSE(w, "call_job_1", "append_to_page",
			`{"path":"Home","text":"\n- Audited invoices: 2 unpaid deadlines found."}`)
		return true
	}
	writeSchedTextSSE(w, "Audited 2 unpaid deadlines and updated Home.")
	return true
}

func writeSchedToolSSE(w http.ResponseWriter, id, name, args string) {
	w.Header().Set("Content-Type", "text/event-stream")
	payload, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{
			"delta": map[string]any{
				"role": "assistant",
				"tool_calls": []map[string]any{{
					"index":    0,
					"id":       id,
					"type":     "function",
					"function": map[string]string{"name": name, "arguments": args},
				}},
			},
		}},
	})
	_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", payload)
}

func writeSchedTextSSE(w http.ResponseWriter, text string) {
	w.Header().Set("Content-Type", "text/event-stream")
	payload, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{
			"delta": map[string]any{"role": "assistant", "content": text},
		}},
	})
	_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", payload)
}
