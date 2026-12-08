// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"testing/fstest"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/enginectl"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

const (
	testPort   = "8667"
	testHost   = "127.0.0.1:" + testPort
	testOrigin = "http://" + testHost
)

// testToken has the form of a real one (64 hex digits) and no entropy.
var testToken = strings.Repeat("ab", 32)

type fixture struct {
	h        http.Handler
	store    *chats.Store
	notes    *notes.Store
	files    *sources.Store
	filesDir string
	cookie   *http.Cookie
	cfg      Config
}

// newFixture builds the handler against the engine at engineURL and signs in once.
func newFixture(t *testing.T, engineURL, key string) *fixture {
	t.Helper()
	return newFixtureControl(t, engineURL, key, nil)
}

// newFixtureControl is newFixture with a controller that starts and stops the engine.
func newFixtureControl(t *testing.T, engineURL, key string, ctl *enginectl.Controller) *fixture {
	t.Helper()
	store, err := chats.Open(filepath.Join(t.TempDir(), "chats"))
	if err != nil {
		t.Fatal(err)
	}
	pages, err := notes.Open(filepath.Join(t.TempDir(), "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { pages.Close() })
	eng, err := engine.New(engineURL, key)
	if err != nil {
		t.Fatal(err)
	}
	web := fstest.MapFS{
		"index.html":  {Data: []byte("<!doctype html><title>tona</title>")},
		"js/main.js":  {Data: []byte("export {};")},
		"app.css":     {Data: []byte("body{}")},
		"fonts/a.ttf": {Data: []byte("font")},
	}
	hist, err := agent.OpenHistory(filepath.Join(t.TempDir(), "notes-chat.json"))
	if err != nil {
		t.Fatal(err)
	}
	filesDir := filepath.Join(t.TempDir(), "sources")
	files, err := sources.Open(filesDir)
	if err != nil {
		t.Fatal(err)
	}
	runner := &agent.Runner{Engine: eng, Notes: pages, Sources: files, History: hist, Confirms: &agent.Confirms{}}
	sheets, err := canvas.Open(filepath.Join(t.TempDir(), "canvas"), func(id, kind string) bool {
		src, err := files.Get(id)
		have, _ := sources.MediaType(src.Name)
		return err == nil && have == kind
	})
	if err != nil {
		t.Fatal(err)
	}
	chatAgent := &agent.ChatRunner{Engine: eng, Canvas: sheets, Sources: files, Notes: pages}
	f := &fixture{store: store, notes: pages, files: files, filesDir: filesDir}
	f.cfg = Config{Port: testPort, Token: testToken, Engine: eng, Chats: store, Notes: pages, Sources: files, Canvas: sheets, ChatAgent: chatAgent, Control: ctl, Agent: runner, Web: web}
	f.h = New(f.cfg)
	f.login(t)
	return f
}

func (f *fixture) login(t *testing.T) {
	t.Helper()
	f.cookie = nil
	res := f.do(t, f.api(http.MethodPost, "/api/session", `{"token":"`+testToken+`"}`))
	if res.Code != http.StatusNoContent {
		t.Fatalf("sign in: %d %s", res.Code, res.Body)
	}
	for _, c := range res.Result().Cookies() {
		if c.Name == "tona_app_"+testPort {
			f.cookie = c
		}
	}
	if f.cookie == nil {
		t.Fatal("no session cookie")
	}
}

// api is a request as the app's own page sends it.
func (f *fixture) api(method, path, body string) *http.Request {
	var r io.Reader
	if body != "" {
		r = strings.NewReader(body)
	}
	req := httptest.NewRequest(method, "http://"+testHost+path, r)
	req.Host = testHost
	req.Header.Set("X-Tona-App", "1")
	req.Header.Set("Sec-Fetch-Site", "same-origin")
	if method != http.MethodGet {
		req.Header.Set("Origin", testOrigin)
	}
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	if f.cookie != nil {
		req.AddCookie(f.cookie)
	}
	return req
}

func (f *fixture) do(t *testing.T, req *http.Request) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	f.h.ServeHTTP(rec, req)
	return rec
}

// fakeEngine answers /health and streams the given SSE body on /v1/chat/completions; it records the last request.
type fakeEngine struct {
	*httptest.Server
	auth, body string
}

func newFakeEngine(t *testing.T, sse string) *fakeEngine {
	t.Helper()
	fe := &fakeEngine{}
	fe.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			_, _ = io.WriteString(w, `{"status":"ok","n_ctx":4096}`)
			return
		}
		fe.auth = r.Header.Get("Authorization")
		b, _ := io.ReadAll(r.Body)
		fe.body = string(b)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sse)
	}))
	t.Cleanup(fe.Close)
	return fe
}

// closedPort returns a port that nothing listens on right now.
func closedPort(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	_, port, _ := net.SplitHostPort(ln.Addr().String())
	ln.Close()
	return port
}
