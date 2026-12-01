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
	for _, m := range msgs {
		if len(m.Content) > maxContent {
			m.Content = m.Content[:maxContent]
		}
		h.msgs = append(h.msgs, m)
	}
	for len(h.msgs) > maxMessages || (len(h.msgs) > 0 && h.msgs[0].Role != "user") {
		h.msgs = h.msgs[1:]
	}
	return h.save()
}

// DropLast removes the newest message, for a request that never reached the model.
func (h *History) DropLast() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.msgs) > 0 {
		h.msgs = h.msgs[:len(h.msgs)-1]
	}
	return h.save()
}

// Reset starts a new conversation.
func (h *History) Reset() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.msgs = nil
	return h.save()
}

func (h *History) save() error {
	data, err := json.Marshal(h.msgs)
	if err != nil {
		return err
	}
	for len(data) > maxLogBytes && len(h.msgs) > 1 {
		h.msgs = h.msgs[1:]
		if data, err = json.Marshal(h.msgs); err != nil {
			return err
		}
	}
	tmp, err := os.CreateTemp(filepath.Dir(h.path), ".tmp-chat-*") // mode 0600
	if err != nil {
		return err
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
		return werr
	}
	return os.Rename(tmp.Name(), h.path)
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
	msgs := h.Messages()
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
