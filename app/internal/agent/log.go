// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package agent lets the chat work on the notes: the model asks for functions, tona-app runs them against the notes
// store (never the browser), and every change of one request is one task that one click takes back.
package agent

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/engine"
)

// Limits of the stored conversation.
const (
	maxMessages = 200
	maxLogBytes = 4 << 20
	maxContent  = 64 << 10 // bytes of one message
)

// Msg is one entry of the notes conversation: a user turn, an answer, an answer that calls functions, or the result
// of one call. Summary is what the page shows for a call; Content is what the model reads.
type Msg struct {
	Role      string            `json:"role"`
	Content   string            `json:"content"`
	Reasoning string            `json:"reasoning,omitempty"`
	Calls     []engine.ToolCall `json:"calls,omitempty"`
	CallID    string            `json:"call_id,omitempty"`
	Summary   string            `json:"summary,omitempty"`
	Task      string            `json:"task,omitempty"`
	Changed   bool              `json:"changed,omitempty"` // a call that changed pages
	Failed    bool              `json:"failed,omitempty"`
	Stopped   bool              `json:"stopped,omitempty"`
	Ended     string            `json:"ended,omitempty"` // engine.EndedLength or engine.EndedLoop
	Usage     *engine.Usage     `json:"-"`               // of the engine step that wrote this message; not stored
	Page      string            `json:"page,omitempty"`
	Scope     string            `json:"scope,omitempty"`
	Pages     []string          `json:"pages,omitempty"`
	Time      time.Time         `json:"time"`
}

// History is the one conversation about the notes, kept in a file next to the notes (mode 0600).
type History struct {
	mu   sync.Mutex
	path string
	msgs []Msg
}

// OpenHistory reads the conversation file; a missing file is an empty conversation.
func OpenHistory(path string) (*History, error) {
	h := &History{path: path}
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return h, nil
	}
	if err != nil {
		return nil, err
	}
	if len(data) > maxLogBytes || json.Unmarshal(data, &h.msgs) != nil {
		h.msgs = nil // a damaged file starts a new conversation; the file is replaced at the next message
	}
	return h, nil
}

// Messages returns a copy of the conversation.
func (h *History) Messages() []Msg {
	h.mu.Lock()
	defer h.mu.Unlock()
	return append([]Msg(nil), h.msgs...)
}

// Add appends messages and saves the file. The oldest messages go first when the limits are reached; the
// conversation always starts with a user message.
func (h *History) Add(msgs ...Msg) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	next := make([]Msg, len(h.msgs), len(h.msgs)+len(msgs))
	copy(next, h.msgs)
	for _, m := range msgs {
		if len(m.Content) > maxContent {
			m.Content, _ = chats.ClipUTF8(m.Content, maxContent)
		}
		next = append(next, m)
	}
	for len(next) > maxMessages || (len(next) > 0 && next[0].Role != "user") {
		next = next[1:]
	}
	saved, err := h.saveMsgs(next)
	if err != nil {
		return err
	}
	h.msgs = saved
	return nil
}

// DropLast removes the newest message, for a request that never reached the model.
func (h *History) DropLast() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	next := append([]Msg(nil), h.msgs...)
	if len(next) > 0 {
		next = next[:len(next)-1]
	}
	saved, err := h.saveMsgs(next)
	if err != nil {
		return err
	}
	h.msgs = saved
	return nil
}

// Reset starts a new conversation.
func (h *History) Reset() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	saved, err := h.saveMsgs(nil)
	if err != nil {
		return err
	}
	h.msgs = saved
	return nil
}

// Replace atomically filters or replaces the conversation under h.mu and persists once via saveMsgs.
func (h *History) Replace(fn func([]Msg) []Msg) error {
	if fn == nil {
		return nil
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	cur := append([]Msg(nil), h.msgs...)
	next := fn(cur)
	if len(next) == 0 {
		if len(h.msgs) == 0 {
			return nil
		}
		saved, err := h.saveMsgs(nil)
		if err != nil {
			return err
		}
		h.msgs = saved
		return nil
	}
	trimmed := make([]Msg, len(next))
	copy(trimmed, next)
	for i := range trimmed {
		if len(trimmed[i].Content) > maxContent {
			trimmed[i].Content, _ = chats.ClipUTF8(trimmed[i].Content, maxContent)
		}
	}
	for len(trimmed) > maxMessages || (len(trimmed) > 0 && trimmed[0].Role != "user") {
		trimmed = trimmed[1:]
	}
	saved, err := h.saveMsgs(trimmed)
	if err != nil {
		return err
	}
	h.msgs = saved
	return nil
}

func (h *History) saveMsgs(msgs []Msg) ([]Msg, error) {
	data, err := json.Marshal(msgs)
	if err != nil {
		return nil, err
	}
	for len(data) > maxLogBytes && len(msgs) > 1 {
		msgs = msgs[1:]
		if data, err = json.Marshal(msgs); err != nil {
			return nil, err
		}
	}
	tmp, err := os.CreateTemp(filepath.Dir(h.path), ".tmp-chat-*") // mode 0600
	if err != nil {
		return nil, err
	}
	defer os.Remove(tmp.Name())
	_, werr := tmp.Write(data)
	if werr == nil {
		werr = tmp.Sync()
	}
	if cerr := tmp.Close(); werr == nil {
		werr = cerr
	}
	if werr != nil {
		return nil, werr
	}
	if err := os.Rename(tmp.Name(), h.path); err != nil {
		return nil, err
	}
	return msgs, nil
}

// View is a message as the page shows it: no function arguments, no results for the model.
type View struct {
	Role      string    `json:"role"`
	Content   string    `json:"content,omitempty"`
	Reasoning string    `json:"reasoning,omitempty"`
	Summary   string    `json:"summary,omitempty"`
	Task      string    `json:"task,omitempty"`
	Changed   bool      `json:"changed,omitempty"`
	Failed    bool      `json:"failed,omitempty"`
	Stopped   bool      `json:"stopped,omitempty"`
	Time      time.Time `json:"time"`
}

// Views returns the conversation for the page.
func (h *History) Views() []View {
	return viewsFromMessages(h.Messages())
}

func viewsFromMessages(msgs []Msg) []View {
	out := make([]View, 0, len(msgs))
	for _, m := range msgs {
		v := View{Role: m.Role, Content: m.Content, Reasoning: m.Reasoning, Summary: m.Summary, Task: m.Task,
			Changed: m.Changed, Failed: m.Failed, Stopped: m.Stopped, Time: m.Time}
		if m.Role == "tool" {
			v.Content = ""
		}
		if m.Role == "assistant" && m.Content == "" && m.Reasoning == "" {
			continue // an answer that only called functions: the calls show as lines
		}
		out = append(out, v)
	}
	return out
}
