// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

// Flows across features, with the real UI files of app/web served by the real handler: what the page loads, what its
// scripts call, and what a person does in a row (sign in, chat, search, engine banner). The browser itself is not
// here; these tests catch the breaks that need none: a renamed route, a missing element, a file that is not served.

import (
	"context"
	"io/fs"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/web"
)

// realUI is the fixture with the embedded UI files of app/web and the search index.
func realUI(t *testing.T, engineURL string) *fixture {
	t.Helper()
	f := newFixture(t, engineURL, "")
	ix, err := index.Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ix.Close() })
	syncer := index.NewSyncer(ix, f.notes, f.store)
	ctx, stop := context.WithCancel(context.Background())
	t.Cleanup(stop)
	go syncer.Run(ctx, time.Hour)
	f.cfg.Web, f.cfg.Search = web.Files, syncer
	f.h = New(f.cfg)
	f.login(t)
	return f
}

func read(t *testing.T, name string) string {
	t.Helper()
	b, err := fs.ReadFile(web.Files, name)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func scripts(t *testing.T) []string {
	t.Helper()
	files, err := fs.Glob(web.Files, "js/*.js")
	if err != nil || len(files) == 0 {
		t.Fatalf("no scripts: %v", err)
	}
	return files
}

// Every file the page names is served: the stylesheet, the icon, the module and every module it imports.
func TestPageAndItsFilesAreServed(t *testing.T) {
	f := realUI(t, "http://127.0.0.1:1")
	page := f.do(t, f.api(http.MethodGet, "/", ""))
	if page.Code != http.StatusOK || !strings.Contains(page.Body.String(), `<script type="module" src="/js/main.js">`) {
		t.Fatalf("page: %d", page.Code)
	}
	refs := regexp.MustCompile(`(?:src|href)="(/[^"#]+)"`).FindAllStringSubmatch(read(t, "index.html"), -1)
	imports := regexp.MustCompile(`from "\./([a-z-]+\.js)"`)
	for _, file := range scripts(t) {
		for _, m := range imports.FindAllStringSubmatch(read(t, file), -1) {
			refs = append(refs, []string{"", "/js/" + m[1]})
		}
	}
	if len(refs) < 10 {
		t.Fatalf("only %d references found: the pattern no longer matches the page", len(refs))
	}
	for _, m := range refs {
		if res := f.do(t, f.api(http.MethodGet, m[1], "")); res.Code != http.StatusOK || res.Body.Len() == 0 {
			t.Errorf("GET %s: %d", m[1], res.Code)
		}
	}
	for _, font := range regexp.MustCompile(`url\("?(/fonts/[^")]+)`).FindAllStringSubmatch(read(t, "app.css"), -1) {
		if res := f.do(t, f.api(http.MethodGet, font[1], "")); res.Code != http.StatusOK {
			t.Errorf("font %s: %d", font[1], res.Code)
		}
	}
}

// Every element the scripts look up by id is in the page: a renamed or removed element breaks the view that uses it.
func TestEveryElementTheScriptsUseIsInThePage(t *testing.T) {
	page := read(t, "index.html")
	have := map[string]bool{}
	for _, m := range regexp.MustCompile(`\bid="([^"]+)"`).FindAllStringSubmatch(page, -1) {
		have[m[1]] = true
	}
	lookup := regexp.MustCompile(`(?:\$|getElementById)\("([a-z0-9-]+)"\)`)
	used := 0
	for _, file := range scripts(t) {
		for _, m := range lookup.FindAllStringSubmatch(read(t, file), -1) {
			used++
			if !have[m[1]] {
				t.Errorf("%s looks up #%s, the page has no such element", file, m[1])
			}
		}
	}
	if used < 50 {
		t.Fatalf("only %d lookups found: the pattern no longer matches the scripts", used)
	}
}

// Every route the scripts call is one the server has, with the method the script uses.
func TestEveryCallOfTheScriptsHasARoute(t *testing.T) {
	f := realUI(t, "http://127.0.0.1:1")
	call := regexp.MustCompile("(?:json|call)\\(\"([A-Z]+)\", [`\"](/api/[^`\"?]*)")
	streamed := regexp.MustCompile(`stream\("(/api/[^"]+)"`)
	type route struct{ method, path string }
	var routes []route
	for _, file := range scripts(t) {
		src := read(t, file)
		for _, m := range call.FindAllStringSubmatch(src, -1) {
			routes = append(routes, route{m[1], m[2]})
		}
		for _, m := range streamed.FindAllStringSubmatch(src, -1) {
			routes = append(routes, route{http.MethodPost, m[1]})
		}
	}
	if len(routes) < 25 {
		t.Fatalf("only %d calls found: the pattern no longer matches the scripts", len(routes))
	}
	placeholder := regexp.MustCompile(`\$\{[^}]*\}`)
	for _, r := range routes {
		path := placeholder.ReplaceAllString(r.path, "x")
		res := f.do(t, f.api(r.method, path, `{}`))
		if res.Code == http.StatusMethodNotAllowed || strings.Contains(res.Body.String(), "No such API route") {
			t.Errorf("%s %s: the server has no such route (%d)", r.method, r.path, res.Code)
		}
	}
}

// Sign in with the token of the link, work, sign out: the page's own first and last steps.
func TestSignInAndOut(t *testing.T) {
	f := realUI(t, "http://127.0.0.1:1")
	f.cookie = nil
	if res := f.do(t, f.api(http.MethodGet, "/", "")); res.Code != http.StatusOK {
		t.Errorf("the page loads before sign-in (it shows the sign-in text): %d", res.Code)
	}
	for _, p := range []string{"/api/session", "/api/chats", "/api/notes", "/api/engine", "/api/search?q=a"} {
		if res := f.do(t, f.api(http.MethodGet, p, "")); res.Code != http.StatusUnauthorized {
			t.Errorf("GET %s without a session: %d", p, res.Code)
		}
	}
	if res := f.do(t, f.api(http.MethodPost, "/api/session", `{"token":"`+strings.Repeat("cd", 32)+`"}`)); res.Code != http.StatusUnauthorized {
		t.Errorf("a wrong token: %d", res.Code)
	}
	f.login(t)
	for _, p := range []string{"/api/session", "/api/chats", "/api/notes", "/api/engine"} {
		if res := f.do(t, f.api(http.MethodGet, p, "")); res.Code >= 300 {
			t.Errorf("GET %s signed in: %d", p, res.Code)
		}
	}
	out := f.do(t, f.api(http.MethodDelete, "/api/session", ""))
	if out.Code != http.StatusNoContent {
		t.Fatalf("sign out: %d", out.Code)
	}
	// the old cookie (a copy somewhere else) is dead on the server, not only expired in this browser
	if res := f.do(t, f.api(http.MethodGet, "/api/chats", "")); res.Code != http.StatusUnauthorized {
		t.Errorf("after sign out: %d", res.Code)
	}
}

func chatIDs(t *testing.T, f *fixture) []string {
	t.Helper()
	var ids []string
	res := f.do(t, f.api(http.MethodGet, "/api/chats", ""))
	for _, m := range regexp.MustCompile(`"id":"([^"]+)"`).FindAllStringSubmatch(res.Body.String(), -1) {
		ids = append(ids, m[1])
	}
	return ids
}

func searchHits(t *testing.T, f *fixture, q string) int {
	t.Helper()
	got := noteCall(t, f, http.MethodGet, "/api/search?q="+q, "", http.StatusOK)
	hits, _ := got["hits"].([]any)
	return len(hits)
}

// New chat, a question and its streamed answer, the list, a reload, search by what was said, rename, delete.
func TestChatFromFirstQuestionToDelete(t *testing.T) {
	fe := newFakeEngine(t, answerSSE)
	f := realUI(t, fe.URL)
	if ids := chatIDs(t, f); len(ids) != 0 {
		t.Fatalf("a new data folder starts without chats: %v", ids)
	}
	c := createChat(t, f)
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+c.ID+"/messages", `{"content":"Where is the quokka habitat?"}`))
	if !strings.Contains(res.Body.String(), "event: done") {
		t.Fatalf("no answer:\n%s", res.Body)
	}
	if ids := chatIDs(t, f); len(ids) != 1 || ids[0] != c.ID {
		t.Errorf("the list after the first question: %v", ids)
	}
	reload := noteCall(t, f, http.MethodGet, "/api/chats/"+c.ID, "", http.StatusOK)
	if msgs, _ := reload["messages"].([]any); len(msgs) != 2 || reload["title"] != "Where is the quokka habitat?" {
		t.Errorf("the chat after a reload: %v", reload)
	}
	if n := searchHits(t, f, "quokka"); n != 1 {
		t.Errorf("a question is found by its words: %d hits", n)
	}
	noteCall(t, f, http.MethodPatch, "/api/chats/"+c.ID, `{"title":"Marsupials"}`, http.StatusOK)
	if n := searchHits(t, f, "Marsupials"); n != 1 {
		t.Errorf("a renamed chat is found by its new name: %d hits", n)
	}
	f.do(t, f.api(http.MethodDelete, "/api/chats/"+c.ID, ""))
	if n := searchHits(t, f, "quokka"); n != 0 || len(chatIDs(t, f)) != 0 {
		t.Errorf("a deleted chat is gone from the list and from the search: %d hits", n)
	}
}

// Notes and chats in one search field, then each by its own kind.
func TestSearchAcrossNotesAndChats(t *testing.T) {
	f := realUI(t, newFakeEngine(t, answerSSE).URL)
	noteCall(t, f, http.MethodPost, "/api/notes/pages", `{"parent":"","name":"Garden","text":"# Garden\n\nPlant the zucchini in May."}`, http.StatusCreated)
	c := createChat(t, f)
	f.do(t, f.api(http.MethodPost, "/api/chats/"+c.ID+"/messages", `{"content":"When do zucchini seeds sprout?"}`))
	if n := searchHits(t, f, "zucchini"); n != 2 {
		t.Errorf("one hit per page and chat: %d", n)
	}
	if n := searchHits(t, f, "zucchini&kinds=note"); n != 1 {
		t.Errorf("notes only: %d", n)
	}
	if n := searchHits(t, f, "zucchini&kinds=chat"); n != 1 {
		t.Errorf("chats only: %d", n)
	}
}

// switchEngine is a fake engine that can be down (nobody listens), loading or up, as a real one is over a start.
type switchEngine struct {
	URL     string
	addr    string
	loading atomic.Bool
	srv     *http.Server
}

func newSwitchEngine(t *testing.T) *switchEngine {
	t.Helper()
	se := &switchEngine{addr: "127.0.0.1:" + closedPort(t)}
	se.URL = "http://" + se.addr
	t.Cleanup(se.down)
	return se
}

func (se *switchEngine) up(t *testing.T) {
	t.Helper()
	ln, err := net.Listen("tcp4", se.addr)
	if err != nil {
		t.Fatal(err)
	}
	se.srv = &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if se.loading.Load() {
			http.Error(w, `{"status":"loading"}`, http.StatusServiceUnavailable)
			return
		}
		if r.URL.Path == "/health" {
			_, _ = w.Write([]byte(`{"status":"ok","n_ctx":4096}`))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(answerSSE))
	})}
	go func() { _ = se.srv.Serve(ln) }()
}

func (se *switchEngine) down() {
	if se.srv != nil {
		_ = se.srv.Close()
		se.srv = nil
	}
}

func engineState(t *testing.T, f *fixture) map[string]any {
	t.Helper()
	st := noteCall(t, f, http.MethodGet, "/api/engine", "", http.StatusOK)
	s, _ := st["status"].(map[string]any)
	return s
}

// The banner over a start: the engine is down and the message goes back to the input, Start runs the fixed program, the model loads, the
// engine answers, and the same question goes through.
func TestEngineBannerFromDownToAnswer(t *testing.T) {
	se := newSwitchEngine(t)
	ctl, rec := fakeControl(t, `echo "started on port 8662"`)
	f := newFixtureControl(t, se.URL, "", ctl)
	if s := engineState(t, f); s["running"] != false {
		t.Fatalf("down: %v", s)
	}
	c := createChat(t, f)
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+c.ID+"/messages", `{"content":"hello?"}`))
	if res.Code != http.StatusServiceUnavailable || !strings.Contains(res.Body.String(), `"engine_down"`) {
		t.Fatalf("the question while down: %d %s", res.Code, res.Body)
	}
	if got, _ := f.store.Get(c.ID); len(got.Messages) != 0 {
		t.Errorf("the unanswered message is not stored (the browser keeps it in the input): %+v", got.Messages)
	}
	noteCall(t, f, http.MethodPost, "/api/engine/start", `{}`, http.StatusAccepted)
	se.loading.Store(true)
	se.up(t)
	if j := waitJob(t, f); j["state"] != "ok" {
		t.Errorf("start job: %v", j)
	}
	if s := engineState(t, f); s["running"] != true || s["loading"] != true {
		t.Errorf("loading: %v", s)
	}
	res = f.do(t, f.api(http.MethodPost, "/api/chats/"+c.ID+"/messages", `{"content":"hello?"}`))
	if res.Code == http.StatusOK {
		t.Errorf("a question while the model loads must not be accepted as an answer: %s", res.Body)
	}
	se.loading.Store(false)
	if s := engineState(t, f); s["running"] != true || s["loading"] == true || s["n_ctx"] != float64(4096) {
		t.Errorf("up: %v", s)
	}
	res = f.do(t, f.api(http.MethodPost, "/api/chats/"+c.ID+"/messages", `{"content":"hello?"}`))
	if !strings.Contains(res.Body.String(), "event: done") {
		t.Errorf("the answer after the start:\n%s", res.Body)
	}
	if args := readFile(t, rec); args != "start\n" {
		t.Errorf("the program ran with %q", args)
	}
}

func readFile(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}
