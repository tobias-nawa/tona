// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"errors"
	"io"
	"log"
	"net/http"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/httpx"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

type sendMessageReq struct {
	content string
	att     validatedAttachments
	force   bool
	effort  string
	scope   string
}

func (s *api) decodeSendMessage(w http.ResponseWriter, r *http.Request) (sendMessageReq, bool) {
	var body struct {
		Content         string          `json:"content"`
		Attachments     []rawAttachment `json:"attachments,omitempty"`
		Force           bool            `json:"force,omitempty"`
		ReasoningEffort string          `json:"reasoning_effort,omitempty"`
		Scope           string          `json:"scope,omitempty"`
	}
	if !readJSONMax(w, r, &body, maxMessageBody) {
		return sendMessageReq{}, false
	}
	effort, err := engine.ParseReasoningEffort(body.ReasoningEffort)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_effort", "Thinking effort must be off, low, medium, or high.")
		return sendMessageReq{}, false
	}
	scope, err := chats.NormalizeScope(body.Scope)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_scope", "Scope must be shared or local.")
		return sendMessageReq{}, false
	}
	paired := isPairedDeviceRequest(r)
	if paired && scope == chats.ScopeLocal {
		writeError(w, http.StatusForbidden, "desktop_only", "Local messages can only be sent from the host desktop.")
		return sendMessageReq{}, false
	}
	scopeOwner := r.PathValue("id")
	if paired {
		scopeOwner = ""
	}
	att, err := validateAttachments(body.Attachments, s.cfg.Sources, scopeOwner, scope)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_attachment", err.Error())
		return sendMessageReq{}, false
	}
	if paired && hasLocalAttachment(att.meta) {
		writeError(w, http.StatusForbidden, "desktop_only", "Local attachments can only be sent from the host desktop.")
		return sendMessageReq{}, false
	}
	if strings.TrimSpace(body.Content) == "" && len(att.meta) == 0 {
		writeError(w, http.StatusBadRequest, "empty", "Write a message first.")
		return sendMessageReq{}, false
	}
	return sendMessageReq{content: body.Content, att: att, force: body.Force, effort: effort, scope: scope}, true
}

func (s *api) prepareChatPrompt(r *http.Request, c chats.Chat, req sendMessageReq, turnLocal, paired bool) (context.Context, string, []engine.Message, bool) {
	historyChat := c
	agentScope := c.ID
	if paired {
		historyChat = s.filterChatForPairedDevice(c)
		historyChat.ID = ""
	}
	msgs := composeEngineHistory(historyChat, req.att, s.cfg.Sources)
	chatLocal := chatContainsLocal(c, s.cfg.Sources)
	sessionLocal := turnLocal || chatLocal
	promptLocal := turnLocal || (!paired && chatLocal)
	reqCtx := engine.WithForceContext(r.Context(), req.force)
	reqCtx = engine.WithReasoningEffortContext(reqCtx, req.effort)
	reqCtx = engine.WithScopedSessionID(reqCtx, engine.ChatSessionName(c.ID), sessionLocal)
	reqCtx = engine.WithChatID(reqCtx, c.ID)
	reqCtx = websearch.WithLocalScope(reqCtx, promptLocal)
	if paired {
		reqCtx = agent.WithPairedDevice(reqCtx)
	}
	return reqCtx, agentScope, msgs, promptLocal
}

// sendMessage stores the user's message, asks the engine and streams the answer to the browser as server-sent events:
// `start` (the chat's meta), `delta` ({text, reasoning}), then `done` (the stored answer) or `error` ({error, message}).
func (s *api) sendMessage(w http.ResponseWriter, r *http.Request) {
	req, ok := s.decodeSendMessage(w, r)
	if !ok {
		return
	}
	chatID := r.PathValue("id")
	paired := isPairedDeviceRequest(r)
	if s.rejectAllLocalChatForPaired(w, r, chatID) {
		return
	}
	if !paired && !s.cfg.Chats.Has(chatID) {
		storeError(w, chats.ErrNotFound)
		return
	}
	persistImageAttachments(chatID, &req.att, s.cfg.Sources)
	stored, msgScope := storedUserContent(req.content, req.att.meta, req.scope)
	c, err := s.cfg.Chats.Append(chatID, chats.Message{
		Role: "user", Content: stored, Attachments: req.att.meta, Scope: msgScope, Time: now(),
	})
	if err != nil {
		storeError(w, err)
		return
	}
	turnLocal := isLocalTurn(req.scope, msgScope, req.att.meta)
	s.recordAttachmentSources(c, req.att.meta, turnLocal)
	httpx.SetSSEHeaders(w)
	out := httpx.NewSSE(w)
	startMeta := c.Meta
	if paired {
		startMeta.Title = syncChatTitle(c)
	}
	started := false
	userTurn := storedTurn{Meta: startMeta, UserIndex: len(c.Messages) - 1, UserTime: c.Messages[len(c.Messages)-1].Time}
	emit := func(event string, v any) {
		if !started {
			started = true
			w.WriteHeader(http.StatusOK)
			out.Send("start", userTurn)
		}
		out.Send(event, v)
	}
	if s.cfg.ForegroundBusy != nil {
		s.cfg.ForegroundBusy.Add(1)
		defer s.cfg.ForegroundBusy.Add(-1)
	}
	reqCtx, agentScope, msgs, promptLocal := s.prepareChatPrompt(r, c, req, turnLocal, paired)
	var answer chats.Message
	if s.cfg.ChatAgent != nil {
		answer, err = s.cfg.ChatAgent.Run(reqCtx, agentScope, msgs, emit)
	} else {
		answer, err = s.streamPlain(reqCtx, msgs, emit)
	}
	if err != nil {
		s.handleSendError(w, r, c, out, err)
		return
	}
	answer.Time = now()
	s.addContextWindow(r, &answer)
	if promptLocal || answer.IsLocal() {
		answer.Scope = chats.ScopeLocal
	}
	if isEmptyAnswer(answer) {
		if !started {
			w.WriteHeader(http.StatusOK)
		}
		return
	}
	// Stored even when the browser went away: the user sees the part that was written when they come back
	saved, err := s.cfg.Chats.Append(c.ID, answer)
	if err != nil {
		log.Printf("chat store: %v", err)
		emit("error", map[string]string{"error": "store", "message": "tona-app could not save the answer."})
		return
	}
	emit("done", doneEvent{Message: answer, Index: len(saved.Messages) - 1})
}

// storedTurn is the `start` event: the chat meta plus where the user's message was stored, so the browser can pin
// scope changes to that message even if the chat grows or is compacted meanwhile.
type storedTurn struct {
	chats.Meta
	UserIndex int       `json:"user_index"`
	UserTime  time.Time `json:"user_time"`
}

// doneEvent is the stored answer plus its zero-based index in the chat at the time it was saved.
type doneEvent struct {
	chats.Message
	Index int `json:"index"`
}

func isEmptyAnswer(m chats.Message) bool {
	return m.Content == "" && m.Reasoning == "" && len(m.Ran) == 0 && len(m.Citations) == 0
}

func hasLocalAttachment(atts []chats.Attachment) bool {
	for _, att := range atts {
		if att.Scope == chats.ScopeLocal {
			return true
		}
	}
	return false
}

func isLocalTurn(reqScope, msgScope string, atts []chats.Attachment) bool {
	return reqScope == chats.ScopeLocal || msgScope == chats.ScopeLocal || hasLocalAttachment(atts)
}

func chatContainsLocal(c chats.Chat, srcStore *sources.Store) bool {
	if c.HasLocalContent() {
		return true
	}
	if srcStore == nil {
		return false
	}
	for _, m := range c.Messages {
		for _, att := range m.Attachments {
			if att.SourceID == "" {
				continue
			}
			if src, err := srcStore.Get(att.SourceID); err == nil && src.IsLocal() {
				return true
			}
		}
	}
	return false
}

func storedUserContent(content string, atts []chats.Attachment, reqScope string) (stored, scope string) {
	if strings.TrimSpace(content) != "" || len(atts) == 0 {
		if reqScope == chats.ScopeLocal {
			return content, chats.ScopeLocal
		}
		return content, ""
	}
	if reqScope == chats.ScopeLocal {
		return atts[0].Name, chats.ScopeLocal
	}
	for _, att := range atts {
		if att.Scope != chats.ScopeLocal {
			return att.Name, ""
		}
	}
	return atts[0].Name, chats.ScopeLocal
}

func attachmentUseChatTitle(c chats.Chat) string {
	if chats.IsAllLocal(c) {
		return "Chat"
	}
	return syncChatTitle(c)
}

func (s *api) recordAttachmentSources(c chats.Chat, atts []chats.Attachment, localTurn bool) {
	if s.cfg.Sources == nil {
		return
	}
	if s.cfg.Chats != nil {
		if fresh, err := s.cfg.Chats.Get(c.ID); err == nil {
			c = fresh
		}
	}
	localCtx := chats.IsAllLocal(c) || localTurn
	title := attachmentUseChatTitle(c)
	for _, att := range atts {
		s.recordOneAttachmentSource(c.ID, title, att, localCtx)
	}
}

func (s *api) recordOneAttachmentSource(chatID, title string, att chats.Attachment, localCtx bool) {
	if att.SourceID == "" {
		return
	}
	src, err := s.cfg.Sources.Get(att.SourceID)
	if err != nil || !src.VisibleTo(chatID) {
		return
	}
	if att.Scope == chats.ScopeLocal {
		updated, setErr := s.cfg.Sources.SetScope(att.SourceID, sources.ScopeLocal, chatID)
		if setErr != nil {
			return
		}
		src = updated
		if src.IsLocal() && s.cfg.Knowledge != nil {
			_ = s.cfg.Knowledge.PurgeSourceItem(att.SourceID)
		}
	}
	if localCtx && !src.IsLocal() {
		return
	}
	_ = s.cfg.Sources.RecordUse(att.SourceID, sources.Use{Kind: "chat", Ref: chatID, Title: title})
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
				log.Printf("engine stream: %v", err)
				emit("error", map[string]string{"error": "engine_error", "message": "The engine stopped."})
			}
			break
		}
		if engine.ThinkingOff(ctx) {
			d.Reasoning = ""
		}
		if d.Text != "" || d.Reasoning != "" {
			text.WriteString(d.Text)
			reasoning.WriteString(d.Reasoning)
			emit("delta", map[string]string{"text": d.Text, "reasoning": d.Reasoning})
		}
	}
	answer := chats.Message{Role: "assistant", Content: text.String(), Reasoning: reasoning.String(), Stopped: stopped}
	if !stopped {
		answer.Ended = stream.Ended()
		if u := stream.Usage(); u != nil {
			answer.Usage = &chats.Usage{Prompt: u.Prompt, Completion: u.Completion, PerSecond: u.PerSecond}
		}
	}
	chats.ClipMessageToBudget(&answer, chats.MaxContent)
	return answer, nil
}

func (s *api) handleSendError(w http.ResponseWriter, r *http.Request, c chats.Chat, out *httpx.SSE, err error) {
	if errors.Is(err, engine.ErrContextTooLong) {
		_ = s.cfg.Chats.DropLast(c.ID, "user")
		lookback := s.cfg.Engine.StatusInfo(r.Context()).LookbackEnabled
		w.WriteHeader(http.StatusOK)
		out.Send("context_too_long", map[string]any{
			"error":            "context_too_long",
			"message":          err.Error(),
			"lookback_enabled": lookback,
		})
		return
	}
	w.Header().Del("Content-Type")
	var he *engine.HTTPError
	if errors.Is(err, engine.ErrNotRunning) || (errors.As(err, &he) && he.Loading()) {
		// Nothing reached the model: the browser puts the text back into the input, so a stored copy would turn the
		// send after Start into a duplicate.
		_ = s.cfg.Chats.DropLast(c.ID, "user")
	}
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

func engineError(w http.ResponseWriter, err error) {
	var he *engine.HTTPError
	switch {
	case errors.Is(err, engine.ErrNotRunning):
		writeError(w, http.StatusServiceUnavailable, "engine_down",
			"The Tona engine is not running. Start it with: tona start")
	case errors.Is(err, engine.ErrBusy):
		writeError(w, http.StatusServiceUnavailable, "engine_busy",
			"The engine accepts connections but does not answer yet: it is busy or loading. Send again in a minute.")
	case errors.As(err, &he) && he.Loading():
		writeError(w, http.StatusServiceUnavailable, "engine_loading",
			"The engine is still loading its model. Send again in a minute.")
	case errors.As(err, &he) && he.NoVision():
		writeError(w, http.StatusBadRequest, "no_vision", "This model cannot read images.")
	case errors.As(err, &he) && he.Status == http.StatusUnauthorized:
		writeError(w, http.StatusBadGateway, "engine_key",
			"The engine refused the key. Check the key file (tona-app --help, --engine-key-file).")
	default:
		log.Printf("engine: %v", err)
		writeError(w, http.StatusBadGateway, "engine_error", "The engine did not answer.")
	}
}

func now() time.Time { return time.Now().UTC() }

// addContextWindow adds the size of the model's context window to the numbers shown under the answer.
func (s *api) addContextWindow(r *http.Request, answer *chats.Message) {
	if answer.Usage != nil {
		answer.Usage.Ctx = s.cfg.Engine.StatusInfo(r.Context()).Context
	}
}
