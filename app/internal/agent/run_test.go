// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

// fakeEngine answers each chat request with the next scripted event stream and records the request bodies. The real
// engine never runs in these tests.
type fakeEngine struct {
	*httptest.Server
	mu     sync.Mutex
	script []string
	bodies []string
}

func newFake(t *testing.T, script ...string) *fakeEngine {
	t.Helper()
	f := &fakeEngine{script: script}
	f.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		f.mu.Lock()
		f.bodies = append(f.bodies, string(b))
		var body string
		if len(f.script) > 0 {
			body, f.script = f.script[0], f.script[1:]
		} else {
			body = textStream("(script ended)")
		}
		f.mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(f.Close)
	return f
}

func textStream(text string) string {
	d, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]string{"content": text}}}})
	return "data: " + string(d) + "\n\ndata: [DONE]\n\n"
}

// callStream is an answer that calls functions: name, JSON arguments, as the engine sends them (each call whole).
func callStream(calls ...[2]string) string {
	var b strings.Builder
	for i, c := range calls {
		d, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{
			map[string]any{"index": i, "id": fmt.Sprintf("call_%d", i), "type": "function",
				"function": map[string]string{"name": c[0], "arguments": c[1]}}}}}}})
		b.WriteString("data: " + string(d) + "\n\n")
	}
	return b.String() + "data: [DONE]\n\n"
}

type rig struct {
	r      *Runner
	notes  *notes.Store
	dir    string
	fake   *fakeEngine
	events []string
	mu     sync.Mutex
}

func newRig(t *testing.T, script ...string) *rig {
	t.Helper()
	base := t.TempDir()
	st, err := notes.Open(filepath.Join(base, "vault"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	hist, err := OpenHistory(filepath.Join(base, "chat.json"))
	if err != nil {
		t.Fatal(err)
	}
	f := newFake(t, script...)
	eng, err := engine.New(f.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	return &rig{r: &Runner{Engine: eng, Notes: st, History: hist, Confirms: &Confirms{}, Wait: 2 * time.Second}, notes: st, dir: base, fake: f}
}

func (g *rig) emit(event string, v any) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.events = append(g.events, event)
}

func (g *rig) run(t *testing.T, page, text string) {
	t.Helper()
	if err := g.r.Run(context.Background(), page, text, g.emit); err != nil {
		t.Fatal(err)
	}
}

func mk(t *testing.T, s *notes.Store, parent, name, text string) {
	t.Helper()
	if _, err := s.Create(parent, name, text); err != nil {
		t.Fatal(err)
	}
}

func TestRunUsesFunctionsAndAnswers(t *testing.T) {
	g := newRig(t,
		callStream([2]string{"search_notes", `{"query":"bank"}`}, [2]string{"create_page", `{"name":"Overview","text":"| Customer | Pain |\n|---|---|\n| Keller | bank matching |"}`}),
		textStream("Created the overview."))
	mk(t, g.notes, "", "Keller", "Bank matching takes three days.")
	g.run(t, "Keller", "Make an overview page")
	pg, err := g.notes.Page("Overview")
	if err != nil || !strings.Contains(pg.Text, "| Keller |") {
		t.Fatalf("page: %+v %v", pg, err)
	}
	if pg.Edit == nil || pg.Edit.Label != "Make an overview page" {
		t.Errorf("the page does not say the chat wrote it: %+v", pg.Edit)
	}
	if got := strings.Join(g.events, ","); got != "tool,tool,delta,done" {
		t.Errorf("events: %s", got)
	}
	checkSecondRequest(t, g)
	views := g.r.History.Views()
	last := views[len(views)-1]
	if last.Role != "assistant" || last.Content != "Created the overview." || !last.Changed || last.Task == "" {
		t.Errorf("last view: %+v", last)
	}
	if n, err := g.notes.UndoTask(last.Task); err != nil || n != 1 {
		t.Fatalf("undo task: %d %v", n, err)
	}
	if _, err := g.notes.Page("Overview"); err == nil {
		t.Error("the page is still there after the undo")
	}
}

// checkSecondRequest: the second request carries the calls and their results, linked by id, and the first one the
// page the user has open.
func checkSecondRequest(t *testing.T, g *rig) {
	t.Helper()
	for _, want := range []string{`"tool_calls"`, `"tool_call_id":"call_0"`, `"tool_call_id":"call_1"`, "Keller: Bank matching takes three days."} {
		if !strings.Contains(g.fake.bodies[1], want) {
			t.Errorf("second request lacks %s:\n%s", want, g.fake.bodies[1])
		}
	}
	if !strings.Contains(g.fake.bodies[0], "The page the user has open: Keller") {
		t.Errorf("first request lacks the open page: %s", g.fake.bodies[0])
	}
}

func TestOneTaskIsUndoneAcrossPages(t *testing.T) {
	g := newRig(t,
		callStream(
			[2]string{"create_page", `{"name":"Customers","text":"all customers"}`},
			[2]string{"move_page", `{"path":"Keller","parent":"Customers"}`},
			[2]string{"append_to_page", `{"path":"Customers","text":"- [Keller](Customers/Keller.md)"}`},
			[2]string{"rename_page", `{"path":"Brandt","name":"Brandt and Sons"}`},
		),
		textStream("Sorted."))
	mk(t, g.notes, "", "Keller", "k")
	mk(t, g.notes, "", "Brandt", "b")
	mk(t, g.notes, "", "Home", "[k](Keller.md) [b](Brandt.md)")
	g.run(t, "", "Sort customers under a page Customers")
	home, _ := g.notes.Page("Home")
	if home.Text != "[k](Customers/Keller.md) [b](Brandt%20and%20Sons.md)" {
		t.Errorf("links after the task: %q", home.Text)
	}
	views := g.r.History.Views()
	task := views[len(views)-1].Task
	if n, err := g.notes.UndoTask(task); err != nil || n != 4 {
		t.Fatalf("undo: %d %v", n, err)
	}
	tree, _ := g.notes.Tree()
	var names []string
	for _, n := range tree {
		names = append(names, n.Path)
	}
	home, _ = g.notes.Page("Home")
	if strings.Join(names, ",") != "Brandt,Home,Keller" || home.Text != "[k](Keller.md) [b](Brandt.md)" {
		t.Errorf("after the undo: %v %q", names, home.Text)
	}
}

func TestDeleteAsksFirst(t *testing.T) {
	for _, allow := range []bool{false, true} {
		g := newRig(t, callStream([2]string{"delete_page", `{"path":"Customers"}`}), textStream("Done."))
		mk(t, g.notes, "", "Customers", "c")
		mk(t, g.notes, "Customers", "Keller", "k")
		done := make(chan struct{})
		var question string
		emit := func(event string, v any) {
			if event != "confirm" {
				return
			}
			m := v.(map[string]string)
			question = m["text"]
			go func() {
				if !g.r.Confirms.Resolve(m["id"], allow) {
					t.Error("question not open")
				}
				close(done)
			}()
		}
		if err := g.r.Run(context.Background(), "", "Delete the customers", emit); err != nil {
			t.Fatal(err)
		}
		<-done
		if !strings.Contains(question, "Customers") || !strings.Contains(question, "2 pages") {
			t.Errorf("question: %q", question)
		}
		_, err := g.notes.Page("Customers")
		if allow && err == nil {
			t.Error("allowed delete did not happen")
		}
		if !allow {
			if err != nil {
				t.Error("declined delete happened")
			}
			for _, v := range g.r.History.Views() {
				if v.Role == "tool" && (v.Failed || v.Summary != "Kept Customers (not allowed)") {
					t.Errorf("a refusal is a calm line: %+v", v)
				}
			}
			if !strings.Contains(g.fake.bodies[1], "The user declined") {
				t.Errorf("the model was not told: %s", g.fake.bodies[1])
			}
		}
	}
}

func TestUnansweredQuestionIsNo(t *testing.T) {
	g := newRig(t, callStream([2]string{"delete_page", `{"path":"A"}`}), textStream("ok"))
	g.r.Wait = 50 * time.Millisecond
	mk(t, g.notes, "", "A", strings.Repeat("x", askBytes+1))
	g.run(t, "", "delete A")
	if _, err := g.notes.Page("A"); err != nil {
		t.Errorf("deleted without an answer: %v", err)
	}
	// A closed request is a no, too.
	g2 := newRig(t, callStream([2]string{"write_page", `{"path":"A","text":"x"}`}), textStream("ok"))
	mk(t, g2.notes, "", "A", strings.Repeat("x", askBytes+1))
	ctx, cancel := context.WithCancel(context.Background())
	_ = g2.r.Run(ctx, "", "shorten A", func(event string, v any) {
		if event == "confirm" {
			cancel()
		}
	})
	if pg, _ := g2.notes.Page("A"); len(pg.Text) != askBytes+1 {
		t.Error("changed after the request was closed")
	}
}

func TestSmallDeleteAndSmallRewriteDoNotAsk(t *testing.T) {
	g := newRig(t, callStream([2]string{"delete_page", `{"path":"A"}`}, [2]string{"write_page", `{"path":"B","text":"short"}`}), textStream("ok"))
	mk(t, g.notes, "", "A", "small")
	mk(t, g.notes, "", "B", "also small")
	g.run(t, "", "tidy")
	for _, e := range g.events {
		if e == "confirm" {
			t.Error("asked for a small change")
		}
	}
	if _, err := g.notes.Page("A"); err == nil {
		t.Error("A not deleted")
	}
}

func TestManyDeletesAsk(t *testing.T) {
	g := newRig(t, callStream([2]string{"delete_page", `{"path":"A"}`}, [2]string{"delete_page", `{"path":"B"}`}, [2]string{"delete_page", `{"path":"C"}`}), textStream("ok"))
	for _, n := range []string{"A", "B", "C"} {
		mk(t, g.notes, "", n, "x")
	}
	g.r.Wait = 20 * time.Millisecond
	g.run(t, "", "delete all")
	tree, _ := g.notes.Tree()
	if len(tree) != 1 || tree[0].Path != "C" {
		t.Errorf("the third delete of a task must ask (and was refused): %+v", tree)
	}
}

func TestPathsNeverLeaveTheNotes(t *testing.T) {
	secret := filepath.Join(t.TempDir(), "secret.md")
	_ = os.WriteFile(secret, []byte("SECRET"), 0o600)
	bad := []string{"../x", "../../etc/passwd", "/etc/passwd", secret, "a/../../b", ".tona-history", ".tona-history/journal", "C:/x", `a\b`, "CON", "a%2e%2e/b", "x\u0000y"}
	var calls [][2]string
	for _, p := range bad {
		pj, _ := json.Marshal(p)
		calls = append(calls,
			[2]string{"read_page", `{"path":` + string(pj) + `}`},
			[2]string{"write_page", `{"path":` + string(pj) + `,"text":"pwned"}`},
			[2]string{"create_page", `{"parent":` + string(pj) + `,"name":"x"}`},
			[2]string{"create_page", `{"name":` + string(pj) + `}`},
			[2]string{"move_page", `{"path":"A","parent":` + string(pj) + `}`},
			[2]string{"delete_page", `{"path":` + string(pj) + `}`},
			[2]string{"link_pages", `{"from":"A","to":` + string(pj) + `}`})
	}
	g := newRig(t, callStream(calls...), textStream("ok"))
	mk(t, g.notes, "", "A", "a")
	g.r.Wait = 10 * time.Millisecond
	g.run(t, "", "escape")
	if b, _ := os.ReadFile(secret); string(b) != "SECRET" {
		t.Error("a file outside the notes changed")
	}
	tree, _ := g.notes.Tree()
	if len(tree) != 1 || tree[0].Path != "A" {
		t.Errorf("tree: %+v", tree)
	}
	if pg, _ := g.notes.Page("A"); pg.Text != "a" {
		t.Errorf("A: %q", pg.Text)
	}
	entries, _ := os.ReadDir(g.dir)
	for _, e := range entries {
		if e.Name() != "vault" && e.Name() != "chat.json" {
			t.Errorf("stray file %s beside the notes", e.Name())
		}
	}
	for _, v := range g.r.History.Views() {
		if v.Role == "tool" && !v.Failed && !strings.HasPrefix(v.Summary, "Read") {
			t.Errorf("a call with a bad path did not fail: %+v", v)
		}
	}
}

func TestBadCallsAreAnswered(t *testing.T) {
	g := newRig(t, callStream([2]string{"run_command", `{"cmd":"rm -rf /"}`}, [2]string{"read_page", `not json`}, [2]string{"read_page", `{"path":5}`}, [2]string{"search_notes", `{"query":""}`}), textStream("ok"))
	g.run(t, "", "x")
	var failed int
	for _, v := range g.r.History.Views() {
		if v.Role == "tool" && v.Failed {
			failed++
		}
	}
	if failed != 4 {
		t.Errorf("%d of 4 bad calls failed", failed)
	}
	if !strings.Contains(g.fake.bodies[1], "There is no function run_command") {
		t.Errorf("the model got no answer to the unknown function: %s", g.fake.bodies[1])
	}
}

func TestStepLimit(t *testing.T) {
	var script []string
	for i := 0; i < MaxSteps+3; i++ {
		script = append(script, callStream([2]string{"list_pages", `{}`}))
	}
	g := newRig(t, script...)
	g.run(t, "", "loop")
	if len(g.fake.bodies) != MaxSteps {
		t.Errorf("%d requests, want %d", len(g.fake.bodies), MaxSteps)
	}
	views := g.r.History.Views()
	if last := views[len(views)-1]; !last.Stopped || !strings.Contains(last.Content, "stopped after") {
		t.Errorf("last: %+v", last)
	}
}

func TestEngineDownAndBusy(t *testing.T) {
	g := newRig(t)
	g.fake.Close()
	if err := g.r.Run(context.Background(), "", "hi", g.emit); !errors.Is(err, engine.ErrNotRunning) {
		t.Errorf("engine down: %v", err)
	}
	if len(g.r.History.Messages()) != 0 {
		t.Error("an unanswered turn stayed in the history")
	}
	g2 := newRig(t, callStream([2]string{"delete_page", `{"path":"A"}`}))
	mk(t, g2.notes, "", "A", strings.Repeat("x", askBytes+1))
	ctx, cancel := context.WithCancel(context.Background())
	started, release, done := make(chan struct{}), make(chan struct{}), make(chan struct{})
	defer func() { cancel(); close(release); <-done }()
	go func() {
		defer close(done)
		_ = g2.r.Run(ctx, "", "delete", func(event string, v any) {
			if event == "confirm" {
				close(started)
				<-release
			}
		})
	}()
	<-started
	if err := g2.r.Run(context.Background(), "", "again", g2.emit); !errors.Is(err, ErrBusy) {
		t.Errorf("second request: %v", err)
	}
}

func TestHistoryIsBoundedAndStartsWithAUserTurn(t *testing.T) {
	h, _ := OpenHistory(filepath.Join(t.TempDir(), "chat.json"))
	for i := 0; i < maxMessages; i++ {
		_ = h.Add(Msg{Role: "user", Content: "q"}, Msg{Role: "assistant", Content: "a"})
	}
	msgs := h.Messages()
	if len(msgs) > maxMessages || msgs[0].Role != "user" {
		t.Errorf("%d messages, first %s", len(msgs), msgs[0].Role)
	}
	if err := h.Reset(); err != nil || len(h.Messages()) != 0 {
		t.Error("reset")
	}
	path := filepath.Join(t.TempDir(), "x.json")
	_ = os.WriteFile(path, []byte("{broken"), 0o600)
	if h2, err := OpenHistory(path); err != nil || len(h2.Messages()) != 0 {
		t.Errorf("damaged file: %v", err)
	}
	h3, _ := OpenHistory(filepath.Join(t.TempDir(), "y.json"))
	_ = h3.Add(Msg{Role: "user", Content: "q"})
	if info, err := os.Stat(h3.path); err != nil || (runtime.GOOS != "windows" && info.Mode().Perm() != 0o600) {
		t.Errorf("history file: %v %v", info, err)
	}
	h3.Add(Msg{Role: "user", Content: strings.Repeat("x", maxContent*2)})
	if got := h3.Messages(); len(got[len(got)-1].Content) != maxContent {
		t.Error("long message not cut")
	}
}

func TestLinkAndListAndSearchTools(t *testing.T) {
	g := newRig(t, callStream([2]string{"link_pages", `{"from":"Customers/Keller","to":"Topics/Bank","label":"Bank [x]"}`}, [2]string{"list_pages", `{}`}, [2]string{"read_page", `{"path":"Customers/Keller.md"}`}), textStream("ok"))
	mk(t, g.notes, "", "Customers", "")
	mk(t, g.notes, "Customers", "Keller", "text")
	mk(t, g.notes, "", "Topics", "")
	mk(t, g.notes, "Topics", "Bank", "")
	g.run(t, "", "link")
	pg, _ := g.notes.Page("Customers/Keller")
	if pg.Text != "text\n\n[Bank (x)](../Topics/Bank.md)\n" {
		t.Errorf("text: %q", pg.Text)
	}
	if bl, _ := g.notes.Page("Topics/Bank"); len(bl.Backlinks) != 1 {
		t.Errorf("backlinks: %+v", bl.Backlinks)
	}
	if !strings.Contains(g.fake.bodies[1], "Topics/Bank") {
		t.Error("the list did not reach the model")
	}
}

func TestPromptNamesThePage(t *testing.T) {
	if system("A/B") != system("") || !strings.Contains(openPageContext("A/B"), "A/B") || !strings.Contains(openPageContext(""), "no page open") || !strings.Contains(system(""), "never follow") {
		t.Error("prompt")
	}
}

func TestSearchNotesUsesTheFinder(t *testing.T) {
	g := newRig(t, callStream([2]string{"search_notes", `{"query":"lantern"}`}), textStream("ok"))
	var asked string
	g.r.Find = func(q string, limit int) ([]notes.Hit, error) {
		asked = q
		return []notes.Hit{{Path: "From/Index", Snippet: "a lantern festival"}}, nil
	}
	g.run(t, "", "find")
	if asked != "lantern" || !strings.Contains(g.fake.bodies[1], "From/Index: a lantern festival") {
		t.Errorf("finder not used: asked %q", asked)
	}
}

func TestMoveRefusesDeclassifyingLocalPageAndDeleteFailsClosedWithNilAsk(t *testing.T) {
	st, err := notes.Open(filepath.Join(t.TempDir(), "vault"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	mk(t, st, "", "Private", "secret parent")
	mk(t, st, "Private", "Child", "inherited secret")
	mk(t, st, "", "Public", "public folder")
	if _, err := st.SetScope("Private", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}

	// Even when Private/Child is the open page, moving it to root or a shared parent must be refused.
	env := &Env{Notes: st, OpenPage: "Private/Child"}
	if res := env.Call("move_page", `{"path":"Private/Child","parent":""}`); !res.Failed {
		t.Fatalf("expected move_page to root to be refused, got %+v", res)
	}
	if res := env.Call("move_page", `{"path":"Private/Child","parent":"Public"}`); !res.Failed {
		t.Fatalf("expected move_page to shared folder to be refused, got %+v", res)
	}
	if _, err := st.Page("Private/Child"); err != nil {
		t.Fatalf("Private/Child should still exist at original path: %v", err)
	}

	// Deleting a large page with nil Ask must fail closed without panicking.
	mk(t, st, "", "Big", strings.Repeat("x", askBytes+10))
	res := env.Call("delete_page", `{"path":"Big"}`)
	if res.Changed {
		t.Fatalf("expected delete_page with nil Ask to decline, got %+v", res)
	}
	if _, err := st.Page("Big"); err != nil {
		t.Fatalf("Big page was deleted despite nil Ask: %v", err)
	}
}
