// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

// ChatRunner answers a chat message with the canvas and document query functions: the same loop and limits as the
// notes chat (at most MaxSteps requests and MaxCalls calls, results cut), with the function calls kept for this
// request only. What is stored is the answer and one line per call.
type ChatRunner struct {
	Engine    *engine.Client
	Canvas    *canvas.Store
	Sources   *sources.Store
	Documents *documents.Store       // optional: exposes query_documents (#281)
	DocSearch documents.TextSearcher // optional: full-text document search for query_documents
}

// Run asks the engine with the history and runs the calls it makes. It returns an error only before anything was
// sent to the browser (the engine did not answer); later failures are "error" events and a Stopped answer.
func (r *ChatRunner) Run(ctx context.Context, chat string, history []engine.Message, emit Emit) (chats.Message, error) {
	tools := &Canvas{Store: r.Canvas, Sources: r.Sources, Documents: r.Documents, DocSearch: r.DocSearch, Chat: chat}
	convo := append([]engine.Message{{Role: "system", Content: ChatSystem()}}, history...)
	var text, reasoning strings.Builder
	var ran []chats.Ran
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
			res := Result{Text: "Too many function calls in this request.", Summary: "Stopped: too many calls", Failed: true}
			if calls <= MaxCalls {
				res = tools.Call(c.Function.Name, c.Function.Arguments)
			}
			if len(res.Text) > maxResult {
				res.Text = res.Text[:maxResult] + "\n[cut]"
			}
			convo = append(convo, engine.Message{Role: "tool", Content: res.Text, ToolCallID: c.ID})
			ran = append(ran, chats.Ran{Text: res.Summary, Failed: res.Failed})
			emit("tool", map[string]any{"summary": res.Summary, "failed": res.Failed, "changed": res.Changed})
		}
		if step == MaxSteps-1 {
			answer.Stopped = true
			text.WriteString(fmt.Sprintf("\n\nI stopped after %d steps.", MaxSteps))
		}
	}
	answer.Content, answer.Reasoning, answer.Ran = text.String(), reasoning.String(), ran
	if len(answer.Content) > chats.MaxContent {
		answer.Content = answer.Content[:chats.MaxContent]
		answer.Stopped = true
	}
	return answer, nil
}
