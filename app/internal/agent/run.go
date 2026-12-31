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
	"log"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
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

// NotesSessionID returns the Lookback session ID for a normalized note page path.
func NotesSessionID(page string) string {
	clean := strings.TrimSpace(page)
	if clean == "" {
		return "tona-notes-workspace"
	}
	sum := sha256.Sum256([]byte(clean))
	return "tona-notes-" + hex.EncodeToString(sum[:8])
}

type turnMeta struct {
	task  string
	page  string
	scope string
	pages []string
}

func normalizeNotePage(p string) string {
	segs, err := notes.ParsePath(cleanPath(p))
	if err != nil {
		return ""
	}
	return strings.Join(segs, "/")
}

func (m *turnMeta) addPages(ns *notes.Store, raw []string) []string {
	var added []string
	for _, p := range raw {
		norm := normalizeNotePage(p)
		if norm == "" {
			continue
		}
		if !slices.Contains(added, norm) {
			added = append(added, norm)
		}
		if !slices.Contains(m.pages, norm) {
			m.pages = append(m.pages, norm)
		}
		if ns != nil && ns.IsLocal(norm) {
			m.scope = notes.ScopeLocal
		}
	}
	return added
}

func (m *turnMeta) stamp(msg *Msg, pages []string) {
	msg.Task = m.task
	msg.Page = m.page
	msg.Scope = m.scope
	if len(pages) > 0 {
		msg.Pages = slices.Clone(pages)
	}
}

// Run answers one user message. It returns an error only before anything was sent to the browser: the engine did not
// answer. Later failures are events. page is the open page ("" for none).
func (r *Runner) Run(ctx context.Context, page, text string, emit Emit) error {
	if !r.busy.TryLock() {
		return ErrBusy
	}
	defer r.busy.Unlock()
	page = normalizeNotePage(page)
	task, err := newID()
	if err != nil {
		return err
	}
	meta := &turnMeta{task: task, page: page}
	if (page != "" && r.Notes != nil && r.Notes.IsLocal(page)) || r.hasLocalVisibleHistory(page) {
		meta.scope = notes.ScopeLocal
	}
	ctx = engine.WithScopedSessionID(ctx, NotesSessionID(page), meta.scope == notes.ScopeLocal)
	if meta.scope == notes.ScopeLocal {
		ctx = websearch.WithLocalScope(ctx, true)
	}
	user := Msg{Role: "user", Content: text, Time: time.Now().UTC()}
	meta.stamp(&user, nil)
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
	return r.loop(ctx, env, meta, emit)
}

func (r *Runner) hasLocalVisibleHistory(page string) bool {
	if r.History == nil {
		return false
	}
	for _, m := range r.visibleMessages(page) {
		if m.Scope == notes.ScopeLocal {
			return true
		}
	}
	return false
}

// label is what a task is called on the page: the start of the request, on one line.
func label(text string) string {
	s := strings.Join(strings.Fields(text), " ")
	if utf8.RuneCountInString(s) > 60 {
		s = string([]rune(s)[:60]) + "..."
	}
	return s
}

func (r *Runner) loop(ctx context.Context, env *Env, meta *turnMeta, emit Emit) error {
	reg := env.Registry()
	specs := reg.Specs()
	calls := 0
	for step := 0; step < MaxSteps; step++ {
		if meta.scope == notes.ScopeLocal || (env.OpenPage != "" && env.Notes != nil && env.Notes.IsLocal(env.OpenPage)) {
			meta.scope = notes.ScopeLocal
			ctx = engine.WithoutSessionID(ctx)
			ctx = websearch.WithLocalScope(ctx, true)
		}
		stream, err := r.Engine.ChatTools(ctx, r.messages(meta.page), specs)
		if err != nil {
			if step == 0 {
				_ = r.History.DropLast() // the request never reached the model: no unanswered turn stays
				return err
			}
			log.Printf("engine did not answer: %v", err)
			emit("error", map[string]string{"error": "engine_error", "message": "The engine did not answer."})
			return nil
		}
		msg, err := collect(ctx, stream, emit)
		stream.Close()
		meta.stamp(&msg, meta.pages)
		if err != nil || len(msg.Calls) == 0 {
			return r.finish(msg, meta, emit, err)
		}
		if err := r.History.Add(msg); err != nil {
			return err
		}
		for _, c := range msg.Calls {
			calls++
			if err := r.runCall(ctx, reg, meta, c, calls, emit); err != nil {
				return err
			}
			if meta.scope == notes.ScopeLocal {
				ctx = engine.WithoutSessionID(ctx)
				ctx = websearch.WithLocalScope(ctx, true)
			}
		}
	}
	stop := Msg{Role: "assistant", Content: fmt.Sprintf("I stopped after %d steps.", MaxSteps), Time: time.Now().UTC(), Stopped: true}
	meta.stamp(&stop, meta.pages)
	return r.finish(stop, meta, emit, nil)
}

// collect reads one answer: it relays the text to the browser and returns the message with its function calls.
func collect(ctx context.Context, s *engine.Stream, emit Emit) (Msg, error) {
	var text, reasoning strings.Builder
	msg := Msg{Role: "assistant"}
	off := engine.ThinkingOff(ctx)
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
		if off {
			d.Reasoning = ""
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
		msg.Ended = s.Ended()
		msg.Usage = s.Usage()
	}
	if err != nil && ctx.Err() != nil {
		err = ctx.Err()
	}
	return msg, err
}

func (r *Runner) finish(msg Msg, meta *turnMeta, emit Emit, err error) error {
	changes := r.Notes.TaskEntries(meta.task)
	msg.Changed = changes > 0
	meta.stamp(&msg, meta.pages)
	if msg.Content != "" || msg.Reasoning != "" || len(msg.Calls) > 0 {
		if e := r.History.Add(msg); e != nil {
			return e
		}
	}
	if err != nil && !errors.Is(err, context.Canceled) {
		log.Printf("engine stopped: %v", err)
		emit("error", map[string]string{"error": "engine_error", "message": "The engine stopped."})
	}
	emit("done", map[string]any{"task": meta.task, "changes": changes, "stopped": msg.Stopped})
	return nil
}

// runCall runs one function call, stores its result and tells the browser.
func (r *Runner) runCall(ctx context.Context, reg *ToolRegistry, meta *turnMeta, c engine.ToolCall, n int, emit Emit) error {
	res := Result{Text: "Too many function calls in this task.", Summary: "Stopped: too many calls", Failed: true}
	if n <= MaxCalls {
		res = reg.Run(ctx, c.Function.Name, json.RawMessage(c.Function.Arguments), emit)
	}
	text := res.Text
	if clipped, cut := chats.ClipUTF8(text, maxResult); cut {
		text = clipped + "\n[cut]"
	}
	rawPages := append([]string(nil), res.Pages...)
	for _, cit := range res.Citations {
		if cit.Kind == "note" && cit.ID != "" {
			rawPages = append(rawPages, cit.ID)
		}
	}
	callPages := meta.addPages(r.Notes, rawPages)
	if res.Local {
		meta.scope = notes.ScopeLocal
	}
	m := Msg{Role: "tool", Content: text, CallID: c.ID, Summary: res.Summary, Changed: res.Changed, Failed: res.Failed, Time: time.Now().UTC()}
	meta.stamp(&m, callPages)
	if err := r.History.Add(m); err != nil {
		return err
	}
	emit("tool", map[string]any{"name": c.Function.Name, "summary": res.Summary, "failed": res.Failed, "changed": res.Changed})
	return nil
}

// ResetScope atomically filters the notes conversation when no turn is running.
// Returns ErrBusy while Run holds r.busy so resets cannot race with an active turn.
func (r *Runner) ResetScope(filter func([]Msg) []Msg) error {
	if r == nil || r.History == nil {
		return nil
	}
	if !r.busy.TryLock() {
		return ErrBusy
	}
	defer r.busy.Unlock()
	return r.History.Replace(filter)
}

// Views returns the notes conversation visible while viewing page ("" for no open page).
func (r *Runner) Views(page string) []View {
	if r == nil || r.History == nil {
		return nil
	}
	return viewsFromMessages(r.visibleMessages(page))
}

// messages is the conversation for the engine: the static instruction, then the stored turns visible to page, with the
// currently open page attached transiently to the latest user message so the KV-cache prefix stays stable across pages.
func (r *Runner) messages(page string) []engine.Message {
	out := []engine.Message{{Role: "system", Content: system("")}}
	for _, m := range r.visibleMessages(page) {
		switch m.Role {
		case "tool":
			out = append(out, engine.Message{Role: "tool", Content: m.Content, ToolCallID: m.CallID})
		default:
			out = append(out, engine.Message{Role: m.Role, Content: m.Content, ToolCalls: m.Calls})
		}
	}
	if idx, _ := lastUserMessageWithIndex(out); idx >= 0 {
		out[idx].Content += openPageContext(page)
	}
	return out
}

func (r *Runner) visibleMessages(page string) []Msg {
	curPage := normalizeNotePage(page)
	msgs := r.History.Messages()
	out := make([]Msg, 0, len(msgs))
	for start := 0; start < len(msgs); {
		end := start + 1
		for end < len(msgs) && msgs[end].Role != "user" {
			end++
		}
		turn := msgs[start:end]
		if r.turnVisible(turn, curPage) {
			out = append(out, turn...)
		}
		start = end
	}
	return out
}

func (r *Runner) turnVisible(turn []Msg, curPage string) bool {
	for _, m := range turn {
		if m.Scope == notes.ScopeLocal && (curPage == "" || normalizeNotePage(m.Page) != curPage) {
			return false
		}
		if r.isPageRestricted(m.Page, curPage) {
			return false
		}
		for _, p := range m.Pages {
			if r.isPageRestricted(p, curPage) {
				return false
			}
		}
	}
	return true
}

func (r *Runner) isPageRestricted(p, curPage string) bool {
	norm := normalizeNotePage(p)
	if norm == "" || r.Notes == nil {
		return false
	}
	return r.Notes.IsLocal(norm) && norm != curPage
}
