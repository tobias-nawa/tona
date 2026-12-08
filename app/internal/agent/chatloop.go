// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

// ChatRunner answers a chat message with the canvas, document query, web search, and schedule functions: the same loop
// and limits as the notes chat (at most MaxSteps requests and MaxCalls calls, results cut), with the function calls
// kept for this request only. What is stored is the answer, one line per call, and citable web sources.
type ChatRunner struct {
	Engine            *engine.Client
	Canvas            *canvas.Store
	Sources           *sources.Store
	Documents         *documents.Store       // optional: exposes query_documents (#281)
	DocSearch         documents.TextSearcher // optional: full-text document search for query_documents
	Web               *websearch.Service     // optional: exposes web_search and web_fetch with approval (#106)
	Schedule          *schedule.Store        // optional: exposes schedule tool (#292)
	ScheduleApprovals *schedule.Approvals    // optional: "Schedule these?" approval broker (#292)
}

// Run asks the engine with the history and runs the calls it makes. It returns an error only before anything was
// sent to the browser (the engine did not answer); later failures are "error" events and a Stopped answer.
func (r *ChatRunner) Run(ctx context.Context, chat string, history []engine.Message, emit Emit) (chats.Message, error) {
	tools := &Canvas{
		Store: r.Canvas, Sources: r.Sources, Documents: r.Documents, DocSearch: r.DocSearch,
		Web: r.Web, Schedule: r.Schedule, ScheduleApprovals: r.ScheduleApprovals, Chat: chat,
	}
	convo := append([]engine.Message{{Role: "system", Content: ChatSystem()}}, history...)
	var text, reasoning strings.Builder
	var ran []chats.Ran
	var webSources []chats.WebSource
	var citations []chats.Citation
	answer := chats.Message{Role: "assistant"}
	calls := 0
	for step := 0; step < MaxSteps; step++ {
		stream, err := r.Engine.ChatTools(ctx, convo, tools.Tools())
		if err != nil {
			if step == 0 {
				return answer, err
			}
			emit("error", map[string]string{"error": "engine_error", "message": "The engine did not answer: " + err.Error()})
			answer.Stopped = true
			break
		}
		msg, err := collect(ctx, stream, emit)
		stream.Close()
		text.WriteString(msg.Content)
		reasoning.WriteString(msg.Reasoning)
		answer.Stopped = msg.Stopped
		if err != nil && !errors.Is(err, context.Canceled) {
			emit("error", map[string]string{"error": "engine_error", "message": "The engine stopped: " + err.Error()})
		}
		if err != nil || len(msg.Calls) == 0 || msg.Stopped {
			break
		}
		convo = append(convo, engine.Message{Role: "assistant", Content: msg.Content, ToolCalls: msg.Calls})
		for _, c := range msg.Calls {
			calls++
			res := runChatTool(ctx, tools, c, calls, emit)
			convo = append(convo, engine.Message{Role: "tool", Content: res.Text, ToolCallID: c.ID})
			ran = append(ran, chats.Ran{Text: res.Summary, Failed: res.Failed, AutoApproved: res.AutoApproved})
			webSources = appendUniqueSources(webSources, res.Sources)
			citations = appendUniqueCitations(citations, res.Citations, maxDocCitations)
		}
		if step == MaxSteps-1 {
			answer.Stopped = true
			text.WriteString(fmt.Sprintf("\n\nI stopped after %d steps.", MaxSteps))
		}
	}
	answer.Content, answer.Reasoning, answer.Ran, answer.Sources, answer.Citations =
		text.String(), reasoning.String(), ran, webSources, citations
	if len(answer.Content) > chats.MaxContent {
		answer.Content = answer.Content[:chats.MaxContent]
		answer.Stopped = true
	}
	return answer, nil
}

func runChatTool(ctx context.Context, tools *Canvas, c engine.ToolCall, calls int, emit Emit) Result {
	res := Result{Text: "Too many function calls in this request.", Summary: "Stopped: too many calls", Failed: true}
	if calls <= MaxCalls {
		res = tools.CallWithContext(ctx, c.Function.Name, c.Function.Arguments, emit)
	}
	if len(res.Text) > maxResult {
		res.Text = res.Text[:maxResult] + "\n[cut]"
	}
	payload := map[string]any{"summary": res.Summary, "failed": res.Failed, "changed": res.Changed}
	if res.AutoApproved {
		payload["auto_approved"] = true
	}
	if len(res.Sources) > 0 {
		payload["sources"] = res.Sources
	}
	if len(res.Citations) > 0 {
		payload["citations"] = res.Citations
	}
	if res.ScheduleChanged {
		payload["schedule_changed"] = true
	}
	emit("tool", payload)
	return res
}

func appendUniqueSources(dst, add []chats.WebSource) []chats.WebSource {
	if len(add) == 0 {
		return dst
	}
	seen := make(map[string]bool, len(dst))
	for _, s := range dst {
		seen[s.URL] = true
	}
	for _, s := range add {
		if s.URL != "" && !seen[s.URL] {
			seen[s.URL] = true
			dst = append(dst, s)
		}
	}
	return dst
}

func appendUniqueCitations(dst, add []chats.Citation, limit int) []chats.Citation {
	if len(add) == 0 || (limit > 0 && len(dst) >= limit) {
		return dst
	}
	seen := make(map[string]bool, len(dst))
	for _, c := range dst {
		seen[citationKey(c)] = true
	}
	for _, c := range add {
		if c.Kind == "" || c.ID == "" {
			continue
		}
		k := citationKey(c)
		if seen[k] {
			continue
		}
		seen[k] = true
		dst = append(dst, c)
		if limit > 0 && len(dst) >= limit {
			break
		}
	}
	return dst
}

func citationKey(c chats.Citation) string {
	return c.Kind + "\x00" + c.ID + "\x00" + strconv.Itoa(c.Page)
}
