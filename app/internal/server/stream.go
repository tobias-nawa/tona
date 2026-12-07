// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/engine"
)

// sendMessage stores the user's message, asks the engine and streams the answer to the browser as server-sent events:
// `start` (the chat's meta), `delta` ({text, reasoning}), then `done` (the stored answer) or `error` ({error, message}).
func (s *api) sendMessage(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Content     string          `json:"content"`
		Attachments []rawAttachment `json:"attachments,omitempty"`
	}
	if !readJSONMax(w, r, &body, maxMessageBody) {
		return
	}
	att, err := validateAttachments(body.Attachments)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_attachment", err.Error())
		return
	}
	if strings.TrimSpace(body.Content) == "" && len(att.meta) == 0 {
		writeError(w, http.StatusBadRequest, "empty", "Write a message first.")
		return
	}
	stored := body.Content
	if strings.TrimSpace(stored) == "" && len(att.meta) > 0 {
		stored = att.meta[0].Name
	}
	c, err := s.cfg.Chats.Append(r.PathValue("id"), chats.Message{
		Role: "user", Content: stored, Attachments: att.meta, Time: now(),
	})
	if err != nil {
		storeError(w, err)
		return
	}
	stream, err := s.cfg.Engine.Chat(r.Context(), composeEngineHistory(c, att))
	if err != nil {
		if errors.Is(err, engine.ErrContextTooLong) {
			_ = s.cfg.Chats.DropLast(c.ID, "user")
			w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
			w.WriteHeader(http.StatusOK)
			out := &sse{w: w, rc: http.NewResponseController(w), ok: true}
			out.send("context_too_long", map[string]string{
				"error":   "context_too_long",
				"message": err.Error(),
			})
			return
		}
		if errors.Is(err, engine.ErrNotRunning) {
			if m, ok := s.missingModel(r.Context(), ""); ok {
				writeJSON(w, http.StatusServiceUnavailable, map[string]any{
					"error":   "model_missing",
					"message": "No model is installed yet. Download the recommended model to answer.",
					"model":   m,
				})
				return
			}
		}
		engineError(w, err)
		return
	}
	defer stream.Close()
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	out := &sse{w: w, rc: http.NewResponseController(w), ok: true}
	out.send("start", c.Meta)
	answer := relay(r.Context(), stream, out)
	if answer.Content == "" && answer.Reasoning == "" {
		return
	}
	// Stored even when the browser went away: the user sees the part that was written when they come back
	if _, err := s.cfg.Chats.Append(c.ID, answer); err != nil {
		log.Printf("chat store: %v", err)
		out.send("error", map[string]string{"error": "store", "message": "tona-app could not save the answer."})
		return
	}
	out.send("done", answer)
}

// relay copies the deltas to the browser until the engine ends, fails, or the answer reaches the size limit.
func relay(ctx context.Context, stream *engine.Stream, out *sse) chats.Message {
	var text, reasoning strings.Builder
	msg := chats.Message{Role: "assistant"}
	for {
		d, err := stream.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			msg.Stopped = true
			// A closed browser tab or the stop button cancels the context; that is no engine failure
			if ctx.Err() == nil {
				log.Printf("engine stream: %v", err)
				out.send("error", map[string]string{"error": "engine_error", "message": "The engine stopped: " + err.Error()})
			}
			break
		}
		if text.Len()+reasoning.Len()+len(d.Text)+len(d.Reasoning) > chats.MaxContent {
			msg.Stopped = true
			out.send("error", map[string]string{"error": "too_large", "message": "The answer reached the size limit."})
			break
		}
		text.WriteString(d.Text)
		reasoning.WriteString(d.Reasoning)
		out.send("delta", map[string]string{"text": d.Text, "reasoning": d.Reasoning})
	}
	msg.Content, msg.Reasoning, msg.Time = text.String(), reasoning.String(), now()
	return msg
}

// history builds the active LLM prompt window starting from the latest compact summary (if any) plus later turns.
func history(c chats.Chat) []engine.Message {
	win := chats.ActiveWindow(c)
	out := make([]engine.Message, 0, len(win.Messages)+1)
	if win.Summary != "" {
		out = append(out, engine.Message{
			Role:    "system",
			Content: "Summary of earlier conversation:\n" + win.Summary,
		})
	}
	for _, m := range win.Messages {
		if m.Content == "" {
			continue
		}
		out = append(out, engine.Message{Role: m.Role, Content: m.Content})
	}
	return out
}

func engineError(w http.ResponseWriter, err error) {
	var he *engine.HTTPError
	switch {
	case errors.Is(err, engine.ErrNotRunning):
		writeError(w, http.StatusServiceUnavailable, "engine_down",
			"The Tona engine is not running. Start it with: tona start")
	case errors.As(err, &he) && he.Loading():
		writeError(w, http.StatusServiceUnavailable, "engine_loading",
			"The engine is still loading its model. Send again in a minute.")
	case errors.As(err, &he) && he.Status == http.StatusUnauthorized:
		writeError(w, http.StatusBadGateway, "engine_key",
			"The engine refused the key. Check the key file (tona-app --help, --engine-key-file).")
	default:
		log.Printf("engine: %v", err)
		writeError(w, http.StatusBadGateway, "engine_error", "The engine did not answer: "+err.Error())
	}
}

// sse writes events and flushes each one. ok turns false once the browser is gone; later events are dropped.
type sse struct {
	w  io.Writer
	rc *http.ResponseController
	ok bool
}

func (e *sse) send(event string, v any) {
	if !e.ok {
		return
	}
	data, err := json.Marshal(v) // one line: JSON escapes every newline
	if err == nil {
		_, err = fmt.Fprintf(e.w, "event: %s\ndata: %s\n\n", event, data)
	}
	if err == nil {
		err = e.rc.Flush()
	}
	e.ok = err == nil
}

func now() time.Time { return time.Now().UTC() }
