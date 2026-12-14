// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"log"
	"net/http"
	"strings"
	"sync"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/httpx"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

// maxNoteChat caps a request to the notes chat: one message of the size of a chat message.
const maxNoteChat = 64<<10 + 4<<10

var noteChatResetMu sync.Mutex

// noteChatRoutes registers the chat about the notes. The model's functions run here, in the program, against the
// notes store; the browser only sends the message and the answers to questions.
func (s *api) noteChatRoutes(r RouteRegistrar) {
	r.Handle("GET /api/notes/chat", s.noteChatGet)
	r.HandleStream("POST /api/notes/chat", s.noteChatSend)
	r.Handle("POST /api/notes/chat/answer", s.noteChatAnswer)
	r.Handle("POST /api/notes/chat/reset", s.noteChatReset)
	r.Handle("POST /api/notes/undo-task", s.noteUndoTask)
}

func (s *api) noteChatGet(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"messages": s.cfg.Agent.Views(r.URL.Query().Get("page"))})
}

func (s *api) noteChatSend(w http.ResponseWriter, r *http.Request) {
	var body struct{ Page, Content string }
	if !readJSONMax(w, r, &body, maxNoteChat) {
		return
	}
	if strings.TrimSpace(body.Content) == "" || len(body.Content) > 64<<10 {
		writeError(w, http.StatusBadRequest, "empty", "Write a message of up to 64 KiB.")
		return
	}
	httpx.SetSSEHeaders(w)
	out := httpx.NewSSE(w)
	started := false
	emit := func(event string, v any) {
		if !started {
			started = true
			w.WriteHeader(http.StatusOK)
		}
		out.Send(event, v)
	}
	err := s.cfg.Agent.Run(r.Context(), body.Page, body.Content, emit)
	switch {
	case err == nil:
	case errors.Is(err, agent.ErrBusy):
		writeError(w, http.StatusConflict, "busy", "The notes chat is still answering.")
	case started:
		out.Send("error", map[string]string{"error": "store", "message": "tona-app could not save the conversation."})
	default:
		w.Header().Del("Content-Type")
		engineError(w, err)
	}
}

func (s *api) noteChatAnswer(w http.ResponseWriter, r *http.Request) {
	var body struct {
		ID    string
		Allow bool
	}
	if !readJSONMax(w, r, &body, 4<<10) {
		return
	}
	if !s.cfg.Agent.Confirms.Resolve(body.ID, body.Allow) {
		writeError(w, http.StatusNotFound, "not_found", "This question is not open any more.")
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *api) noteChatReset(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Page string `json:"page"`
	}
	if !readJSONMax(w, r, &body, 4<<10) {
		return
	}
	page := body.Page
	if strings.TrimSpace(page) == "" {
		page = r.URL.Query().Get("page")
	}
	if err := s.resetNoteChatScope(page); err != nil {
		log.Printf("notes chat: %v", err)
		writeError(w, http.StatusInternalServerError, "store", "tona-app could not save the conversation.")
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *api) resetNoteChatScope(page string) error {
	noteChatResetMu.Lock()
	defer noteChatResetMu.Unlock()
	curPage := normalizeNotePage(page)
	isLocalPage := curPage != "" && s.cfg.Notes != nil && s.cfg.Notes.IsLocal(curPage)
	msgs := s.cfg.Agent.History.Messages()
	kept := make([]agent.Msg, 0, len(msgs))
	for start := 0; start < len(msgs); {
		end := start + 1
		for end < len(msgs) && msgs[end].Role != "user" {
			end++
		}
		turn := msgs[start:end]
		if !s.shouldClearNoteTurn(turn, curPage, isLocalPage) {
			kept = append(kept, turn...)
		}
		start = end
	}
	if len(kept) == len(msgs) {
		return nil
	}
	if err := s.cfg.Agent.History.Reset(); err != nil {
		return err
	}
	if len(kept) == 0 {
		return nil
	}
	return s.cfg.Agent.History.Add(kept...)
}

func (s *api) shouldClearNoteTurn(turn []agent.Msg, curPage string, isLocalPage bool) bool {
	if isLocalPage {
		return !s.noteTurnVisible(turn, "") && s.noteTurnVisible(turn, curPage)
	}
	return s.noteTurnVisible(turn, curPage)
}

func (s *api) noteTurnVisible(turn []agent.Msg, curPage string) bool {
	for _, m := range turn {
		if m.Scope == notes.ScopeLocal && (curPage == "" || normalizeNotePage(m.Page) != curPage) {
			return false
		}
		if s.isNotePageRestricted(m.Page, curPage) {
			return false
		}
		for _, p := range m.Pages {
			if s.isNotePageRestricted(p, curPage) {
				return false
			}
		}
	}
	return true
}

func (s *api) isNotePageRestricted(p, curPage string) bool {
	norm := normalizeNotePage(p)
	if norm == "" || s.cfg.Notes == nil {
		return false
	}
	return s.cfg.Notes.IsLocal(norm) && norm != curPage
}

func normalizeNotePage(p string) string {
	clean := strings.TrimSuffix(strings.TrimSpace(p), ".md")
	segs, err := notes.ParsePath(clean)
	if err != nil {
		return ""
	}
	return strings.Join(segs, "/")
}

func (s *api) noteUndoTask(w http.ResponseWriter, r *http.Request) {
	var body struct{ Task string }
	if !readJSONMax(w, r, &body, 4<<10) {
		return
	}
	n, err := s.cfg.Notes.UndoTask(body.Task)
	reply(w, http.StatusOK, map[string]int{"undone": n}, err)
}
