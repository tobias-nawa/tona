package server

import (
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
		Content string `json:"content"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	if strings.TrimSpace(body.Content) == "" {
		writeError(w, http.StatusBadRequest, "empty", "Write a message first.")
		return
	}
	c, err := s.cfg.Chats.Append(r.PathValue("id"), chats.Message{Role: "user", Content: body.Content, Time: now()})
	if err != nil {
		storeError(w, err)
		return
	}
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
	answer, err := s.cfg.ChatAgent.Run(r.Context(), c.ID, history(c), emit)
	if err != nil {
		w.Header().Del("Content-Type")
		engineError(w, err)
		return
	}
	answer.Time = now()
	if answer.Content == "" && answer.Reasoning == "" && len(answer.Ran) == 0 {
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

// history is the conversation in the engine's format. Reasoning stays out: the chat templates drop it from earlier
// turns anyway.
func history(c chats.Chat) []engine.Message {
	out := make([]engine.Message, 0, len(c.Messages))
	for _, m := range c.Messages {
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
