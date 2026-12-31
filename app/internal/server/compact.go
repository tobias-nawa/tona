// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/engine"
)

const (
	compactSystemPrompt = "Summarize this conversation concisely so we can continue without losing decisions, " +
		"code details, file paths, or constraints. Output plain Markdown bullet points only."
	compactKeepRecent = 2
	maxCompactInput   = 48 << 10 // cap transcript sent to summarizer so compaction fits smaller n_ctx models
	maxCompactSummary = 16 << 10
)

// compactChat summarizes earlier messages in the active window using the local engine and persists a compact boundary.
// When tona-server reports lookback.enabled == true on /status, engine-side Lookback owns compaction end-to-end and
// client-side auto-compaction is skipped to prevent double-compaction.
func (s *api) compactChat(w http.ResponseWriter, r *http.Request) {
	c, err := s.cfg.Chats.Get(r.PathValue("id"))
	if err != nil {
		storeError(w, err)
		return
	}
	paired := isPairedDeviceRequest(r)
	chatLocal := chatContainsLocal(c, s.cfg.Sources)
	if paired {
		if chats.IsAllLocal(c) {
			storeError(w, chats.ErrNotFound)
			return
		}
		if chatLocal {
			writeError(w, http.StatusForbidden, "desktop_only", "Chats containing local messages can only be compacted on the host desktop.")
			return
		}
	}
	win := chats.ActiveWindow(c)
	if len(win.Messages) < 2 {
		writeError(w, http.StatusBadRequest, "nothing_to_compact", "Not enough messages to compact yet.")
		return
	}
	if s.cfg.Engine.StatusInfo(r.Context()).LookbackEnabled {
		respChat := c
		if paired {
			respChat = s.filterChatForPairedDevice(c)
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"chat":            respChat,
			"summary":         "",
			"compacted_count": 0,
			"skipped":         true,
			"managed_by":      "engine",
		})
		return
	}
	cut := len(c.Messages)
	toCompact := win.Messages
	if len(win.Messages) > compactKeepRecent+2 {
		cut = len(c.Messages) - compactKeepRecent
		toCompact = win.Messages[:len(win.Messages)-compactKeepRecent]
	}
	compactCtx := engine.WithChatID(engine.WithScopedSessionID(r.Context(), engine.ChatSessionName(c.ID), chatLocal), c.ID)
	summary, err := s.summarizeTurns(compactCtx, win.Summary, toCompact)
	if err != nil {
		engineError(w, err)
		return
	}
	updated, err := s.cfg.Chats.InsertCompact(c.ID, cut, summary, len(toCompact))
	if err != nil {
		storeError(w, err)
		return
	}
	if paired {
		updated = s.filterChatForPairedDevice(updated)
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"chat":            updated,
		"summary":         summary,
		"compacted_count": len(toCompact),
	})
}

func (s *api) summarizeTurns(ctx context.Context, prior string, turns []chats.Message) (string, error) {
	var transcript strings.Builder
	if prior != "" {
		transcript.WriteString("Earlier summary:\n")
		transcript.WriteString(prior)
		transcript.WriteString("\n\n")
	}
	transcript.WriteString("Conversation to summarize:\n")
	for _, m := range turns {
		if strings.TrimSpace(m.Content) == "" {
			continue
		}
		line := fmt.Sprintf("%s: %s\n\n", m.Role, strings.TrimSpace(m.Content))
		if transcript.Len()+len(line) > maxCompactInput {
			rem := maxCompactInput - transcript.Len()
			if rem > 32 {
				clipped, _ := chats.ClipUTF8(line, rem)
				transcript.WriteString(clipped)
			}
			break
		}
		transcript.WriteString(line)
	}
	stream, err := s.cfg.Engine.Chat(ctx, []engine.Message{
		{Role: "system", Content: compactSystemPrompt},
		{Role: "user", Content: transcript.String()},
	})
	if err != nil {
		return "", err
	}
	defer stream.Close()
	var out strings.Builder
	for {
		d, err := stream.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return "", err
		}
		if out.Len()+len(d.Text) > maxCompactSummary {
			break
		}
		out.WriteString(d.Text)
	}
	text := strings.TrimSpace(out.String())
	if text == "" {
		return "", errors.New("engine returned an empty summary")
	}
	return text, nil
}
