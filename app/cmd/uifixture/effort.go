// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// handleEffortChat echoes the received reasoning_effort on "effort check" prompts for UI tests.
func handleEffortChat(w http.ResponseWriter, r *http.Request) bool {
	if r.URL.Path != "/v1/chat/completions" {
		return false
	}
	raw, err := io.ReadAll(io.LimitReader(r.Body, 128<<10))
	if err != nil {
		return false
	}
	r.Body = io.NopCloser(strings.NewReader(string(raw)))
	var req struct {
		ReasoningEffort string `json:"reasoning_effort"`
		Messages        []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
	}
	if json.Unmarshal(raw, &req) != nil {
		return false
	}
	var lastUser string
	for _, m := range req.Messages {
		if m.Role == "user" {
			lastUser = m.Content
		}
	}
	if !strings.Contains(strings.ToLower(lastUser), "effort check") {
		return false
	}
	effort := req.ReasoningEffort
	if effort == "" {
		effort = "unset"
	}
	w.Header().Set("Content-Type", "text/event-stream")
	if effort != "none" && effort != "unset" {
		_, _ = fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Thinking at %s effort.\"}}]}\n\n", effort)
	}
	_, _ = fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"Effort received: %s.\"}}]}\n\ndata: [DONE]\n\n", effort)
	return true
}
