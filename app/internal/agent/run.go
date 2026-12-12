// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

// ErrBusy is returned while another request of the notes chat is still running.
var ErrBusy = errors.New("the notes chat is busy")

// Emit sends an event to the browser: "delta", "tool", "confirm", "done" or "error".
type Emit func(event string, v any)

// Runner runs the notes chat: one request at a time.
type Runner struct {
	Engine   *engine.Client
	Notes    *notes.Store
	Sources  *sources.Store
	Find     Finder // see Env
	History  *History
	Confirms *Confirms
	busy     sync.Mutex
	Wait     time.Duration // how long a question waits; confirmWait when zero
}

func newID() (string, error) {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(b[:]), nil
}

func notesSessionID(page string) string {
	clean := strings.TrimSpace(page)
	if clean == "" {
		return "tona-notes-workspace"
	}
	sum := sha256.Sum256([]byte(clean))
	return "tona-notes-" + hex.EncodeToString(sum[:8])
}

// Run answers one user message. It returns an error only before anything was sent to the browser: the engine did not
// answer. Later failures are events. page is the open page ("" for none).
func (r *Runner) Run(ctx context.Context, page, text string, emit Emit) error {
	if !r.busy.TryLock() {
		return ErrBusy
	}
	defer r.busy.Unlock()
	if _, err := notes.ParsePath(page); err != nil {
		page = ""
	}
	ctx = engine.WithSessionID(ctx, notesSessionID(page))
	task, err := newID()
	if err != nil {
		return err
	}
	user := Msg{Role: "user", Content: text, Time: time.Now().UTC()}
	if err := r.History.Add(user); err != nil {
		return err
	}
	env := &Env{Notes: r.Notes, Sources: r.Sources, Find: r.Find, Actor: notes.Actor{By: "model", Task: task, Label: label(text)}, OpenPage: page}
	env.Ask = func(q string) bool {
		wait := r.Wait
		if wait == 0 {
			wait = confirmWait
		}
		return r.Confirms.Ask(ctx, func(id string) { emit("confirm", map[string]string{"id": id, "text": q}) }, wait)
	}
	return r.loop(ctx, env, page, task, emit)
}

// label is what a task is called on the page: the start of the request, on one line.
func label(text string) string {
	s := strings.Join(strings.Fields(text), " ")
	if utf8.RuneCountInString(s) > 60 {
		s = string([]rune(s)[:60]) + "..."
	}
	return s
}

func (r *Runner) loop(ctx context.Context, env *Env, page, task string, emit Emit) error {
	reg := env.Registry()
	specs := reg.Specs()
	calls := 0
	for step := 0; step < MaxSteps; step++ {
		stream, err := r.Engine.ChatTools(ctx, r.messages(page), specs)
		if err != nil {
			if step == 0 {
				_ = r.History.DropLast() // the request never reached the model: no unanswered turn stays
				return err
			}
			emit("error", map[string]string{"error": "engine_error", "message": "The engine did not answer: " + err.Error()})
			return nil
		}
		msg, err := collect(ctx, stream, emit)
		stream.Close()
		msg.Task = task
		if err != nil || len(msg.Calls) == 0 {
			return r.finish(msg, env, task, emit, err)
		}
		if err := r.History.Add(msg); err != nil {
			return err
		}
		for _, c := range msg.Calls {
			calls++
			if err := r.runCall(ctx, reg, task, c, calls, emit); err != nil {
				return err
			}
		}
	}
	stop := Msg{Role: "assistant", Content: fmt.Sprintf("I stopped after %d steps.", MaxSteps), Task: task, Time: time.Now().UTC(), Stopped: true}
	return r.finish(stop, env, task, emit, nil)
}

// collect reads one answer: it relays the text to the browser and returns the message with its function calls.
func collect(ctx context.Context, s *engine.Stream, emit Emit) (Msg, error) {
	var text, reasoning strings.Builder
	msg := Msg{Role: "assistant"}
	var err error
	for {
		var d engine.Delta
		d, err = s.Next()
		if err != nil {
			break
		}
		if text.Len()+reasoning.Len() > maxContent {
			msg.Stopped = true
			break
		}
		text.WriteString(d.Text)
		reasoning.WriteString(d.Reasoning)
		emit("delta", map[string]string{"text": d.Text, "reasoning": d.Reasoning})
	}
	msg.Content, msg.Reasoning, msg.Time = text.String(), reasoning.String(), time.Now().UTC()
	if errors.Is(err, io.EOF) {
		err = nil
	}
	if err != nil {
		msg.Stopped = true
	} else if !msg.Stopped {
		msg.Calls = s.Calls()
	}
	if err != nil && ctx.Err() != nil {
		err = ctx.Err()
	}
	return msg, err
}

func (r *Runner) finish(msg Msg, env *Env, task string, emit Emit, err error) error {
	changes := r.Notes.TaskEntries(task)
	msg.Changed = changes > 0
	if msg.Content != "" || msg.Reasoning != "" || len(msg.Calls) > 0 {
		if e := r.History.Add(msg); e != nil {
			return e
		}
	}
	if err != nil && !errors.Is(err, context.Canceled) {
		emit("error", map[string]string{"error": "engine_error", "message": "The engine stopped: " + err.Error()})
	}
	emit("done", map[string]any{"task": task, "changes": changes, "stopped": msg.Stopped})
	return nil
}

// runCall runs one function call, stores its result and tells the browser.
func (r *Runner) runCall(ctx context.Context, reg *ToolRegistry, task string, c engine.ToolCall, n int, emit Emit) error {
	res := Result{Text: "Too many function calls in this task.", Summary: "Stopped: too many calls", Failed: true}
	if n <= MaxCalls {
		res = reg.Run(ctx, c.Function.Name, json.RawMessage(c.Function.Arguments), emit)
	}
	text := res.Text
	if clipped, cut := chats.ClipUTF8(text, maxResult); cut {
		text = clipped + "\n[cut]"
	}
	m := Msg{Role: "tool", Content: text, CallID: c.ID, Summary: res.Summary, Task: task, Changed: res.Changed, Failed: res.Failed, Time: time.Now().UTC()}
	if err := r.History.Add(m); err != nil {
		return err
	}
	emit("tool", map[string]any{"name": c.Function.Name, "summary": res.Summary, "failed": res.Failed, "changed": res.Changed})
	return nil
}

// messages is the conversation for the engine: the instruction, then the stored turns. A result whose call is gone
// from the start of the stored list is dropped (History.Add keeps the list starting with a user turn).
func (r *Runner) messages(page string) []engine.Message {
	out := []engine.Message{{Role: "system", Content: system(page)}}
	for _, m := range r.History.Messages() {
		switch m.Role {
		case "tool":
			out = append(out, engine.Message{Role: "tool", Content: m.Content, ToolCallID: m.CallID})
		default:
			out = append(out, engine.Message{Role: m.Role, Content: m.Content, ToolCalls: m.Calls})
		}
	}
	return out
}
