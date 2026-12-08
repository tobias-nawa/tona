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
	"github.com/tobias-nawa/tona/app/internal/sources"
)

type sendMessageReq struct {
	content string
	att     validatedAttachments
	force   bool
	effort  string
}

func (s *api) decodeSendMessage(w http.ResponseWriter, r *http.Request) (sendMessageReq, bool) {
	var body struct {
		Content         string          `json:"content"`
		Attachments     []rawAttachment `json:"attachments,omitempty"`
		Force           bool            `json:"force,omitempty"`
		ReasoningEffort string          `json:"reasoning_effort,omitempty"`
	}
	if !readJSONMax(w, r, &body, maxMessageBody) {
		return sendMessageReq{}, false
	}
	effort, err := engine.ParseReasoningEffort(body.ReasoningEffort)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_effort", "Thinking effort must be off, low, medium, or high.")
		return sendMessageReq{}, false
	}
	att, err := validateAttachments(body.Attachments, s.cfg.Sources, r.PathValue("id"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_attachment", err.Error())
		return sendMessageReq{}, false
	}
	if strings.TrimSpace(body.Content) == "" && len(att.meta) == 0 {
		writeError(w, http.StatusBadRequest, "empty", "Write a message first.")
		return sendMessageReq{}, false
	}
	return sendMessageReq{content: body.Content, att: att, force: body.Force, effort: effort}, true
}

// sendMessage stores the user's message, asks the engine and streams the answer to the browser as server-sent events:
// `start` (the chat's meta), `delta` ({text, reasoning}), then `done` (the stored answer) or `error` ({error, message}).
func (s *api) sendMessage(w http.ResponseWriter, r *http.Request) {
	req, ok := s.decodeSendMessage(w, r)
	if !ok {
		return
	}
	stored := req.content
	if strings.TrimSpace(stored) == "" && len(req.att.meta) > 0 {
		stored = req.att.meta[0].Name
	}
	c, err := s.cfg.Chats.Append(r.PathValue("id"), chats.Message{
		Role: "user", Content: stored, Attachments: req.att.meta, Time: now(),
	})
	if err != nil {
		storeError(w, err)
		return
	}
	s.recordAttachmentSources(c.ID, c.Title, req.att.meta)
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	out := &sse{w: w, rc: http.NewResponseController(w), ok: true}
	started := false
	emit := func(event string, v any) {
		if !started {
			started = true
			w.WriteHeader(http.StatusOK)
			out.send("start", c.Meta)
		}
		out.send(event, v)
	}
	if s.cfg.ForegroundBusy != nil {
		s.cfg.ForegroundBusy.Add(1)
		defer s.cfg.ForegroundBusy.Add(-1)
	}
	msgs := composeEngineHistory(c, req.att)
	reqCtx := engine.WithForceContext(r.Context(), req.force)
	reqCtx = engine.WithReasoningEffortContext(reqCtx, req.effort)
	var answer chats.Message
	if s.cfg.ChatAgent != nil {
		answer, err = s.cfg.ChatAgent.Run(reqCtx, c.ID, msgs, emit)
	} else {
		answer, err = s.streamPlain(reqCtx, msgs, emit)
	}
	if err != nil {
		s.handleSendError(w, r, c, out, err)
		return
	}
	answer.Time = now()
	if answer.Content == "" && answer.Reasoning == "" && len(answer.Ran) == 0 && len(answer.Citations) == 0 {
		if !started {
			w.WriteHeader(http.StatusOK)
		}
		return
	}
	// Stored even when the browser went away: the user sees the part that was written when they come back
	if _, err := s.cfg.Chats.Append(c.ID, answer); err != nil {
		log.Printf("chat store: %v", err)
		emit("error", map[string]string{"error": "store", "message": "tona-app could not save the answer."})
		return
	}
	emit("done", answer)
}

func (s *api) recordAttachmentSources(chatID, title string, atts []chats.Attachment) {
	if s.cfg.Sources == nil {
		return
	}
	for _, att := range atts {
		if att.SourceID == "" {
			continue
		}
		if src, err := s.cfg.Sources.Get(att.SourceID); err == nil && !src.VisibleTo(chatID) {
			continue
		}
		_ = s.cfg.Sources.RecordUse(att.SourceID, sources.Use{Kind: "chat", Ref: chatID, Title: title})
		if att.Scope == chats.ScopeLocal {
			_, _ = s.cfg.Sources.SetScope(att.SourceID, sources.ScopeLocal, chatID)
		}
	}
}

func (s *api) streamPlain(ctx context.Context, msgs []engine.Message, emit func(string, any)) (chats.Message, error) {
	stream, err := s.cfg.Engine.Chat(ctx, msgs)
	if err != nil {
		return chats.Message{}, err
	}
	defer stream.Close()
	var text, reasoning strings.Builder
	var stopped bool
	for {
		d, err := stream.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			stopped = true
			if !errors.Is(err, context.Canceled) {
				emit("error", map[string]string{"error": "engine_error", "message": "The engine stopped: " + err.Error()})
			}
			break
		}
		if d.Text != "" || d.Reasoning != "" {
			text.WriteString(d.Text)
			reasoning.WriteString(d.Reasoning)
			emit("delta", map[string]string{"text": d.Text, "reasoning": d.Reasoning})
		}
	}
	return chats.Message{Role: "assistant", Content: text.String(), Reasoning: reasoning.String(), Stopped: stopped}, nil
}

func (s *api) handleSendError(w http.ResponseWriter, r *http.Request, c chats.Chat, out *sse, err error) {
	if errors.Is(err, engine.ErrContextTooLong) {
		_ = s.cfg.Chats.DropLast(c.ID, "user")
		lookback := s.cfg.Engine.StatusInfo(r.Context()).LookbackEnabled
		w.WriteHeader(http.StatusOK)
		out.send("context_too_long", map[string]any{
			"error":            "context_too_long",
			"message":          err.Error(),
			"lookback_enabled": lookback,
		})
		return
	}
	w.Header().Del("Content-Type")
	var ce *engine.CodingActiveError
	if errors.As(err, &ce) {
		_ = s.cfg.Chats.DropLast(c.ID, "user")
		resp := map[string]any{
			"error":         "coding_active",
			"message":       "Coding agent is active. Answering here unloads the coding model.",
			"coding_active": true,
		}
		if ce.Model != "" {
			resp["coding_model"] = ce.Model
		}
		if ce.Project != "" {
			resp["coding_project"] = ce.Project
		}
		writeJSON(w, http.StatusConflict, resp)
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
