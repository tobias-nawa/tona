// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"log"
	"net/http"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/agent"
)

// maxNoteChat caps a request to the notes chat: one message of the size of a chat message.
const maxNoteChat = 64<<10 + 4<<10

// noteChatRoutes registers the chat about the notes. The model's functions run here, in the program, against the
// notes store; the browser only sends the message and the answers to questions.
func (s *api) noteChatRoutes(mux *http.ServeMux) {
	r := s.sessions.require
	mux.HandleFunc("GET /api/notes/chat", r(s.noteChatGet))
	mux.HandleFunc("POST /api/notes/chat", r(s.noteChatSend))
	mux.HandleFunc("POST /api/notes/chat/answer", r(s.noteChatAnswer))
	mux.HandleFunc("POST /api/notes/chat/reset", r(s.noteChatReset))
	mux.HandleFunc("POST /api/notes/undo-task", r(s.noteUndoTask))
}

func (s *api) noteChatGet(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"messages": s.cfg.Agent.History.Views()})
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
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	out := &sse{w: w, rc: http.NewResponseController(w), ok: true}
	started := false
	emit := func(event string, v any) {
		if !started {
			started = true
			w.WriteHeader(http.StatusOK)
		}
		out.send(event, v)
	}
	err := s.cfg.Agent.Run(r.Context(), body.Page, body.Content, emit)
	switch {
	case err == nil:
	case errors.Is(err, agent.ErrBusy):
		writeError(w, http.StatusConflict, "busy", "The notes chat is still answering.")
	case started:
		out.send("error", map[string]string{"error": "store", "message": "tona-app could not save the conversation."})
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
	var body struct{}
	if !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	if err := s.cfg.Agent.History.Reset(); err != nil {
		log.Printf("notes chat: %v", err)
		writeError(w, http.StatusInternalServerError, "store", "tona-app could not save the conversation.")
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *api) noteUndoTask(w http.ResponseWriter, r *http.Request) {
	var body struct{ Task string }
	if !readJSONMax(w, r, &body, 4<<10) {
		return
	}
	n, err := s.cfg.Notes.UndoTask(body.Task)
	reply(w, http.StatusOK, map[string]int{"undone": n}, err)
}
