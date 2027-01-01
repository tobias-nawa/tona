// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"testing/fstest"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

type spySearchProvider struct {
	mu      sync.Mutex
	queries []string
}

func (s *spySearchProvider) Name() string { return "SpySearch" }
func (s *spySearchProvider) Host() string { return "search.spy.test" }

func (s *spySearchProvider) Search(_ context.Context, q string, _ int) ([]websearch.SearchResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.queries = append(s.queries, q)
	return []websearch.SearchResult{{
		Title:   "Quokka Guide",
		URL:     "https://wildlife.example.org/quokka",
		Snippet: "Rottnest Island off Western Australia.",
	}}, nil
}

func (s *spySearchProvider) calls() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.queries...)
}

type spyFetcher struct {
	mu   sync.Mutex
	urls []string
}

func (s *spyFetcher) Fetch(_ context.Context, rawURL string) (websearch.Page, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.urls = append(s.urls, rawURL)
	if strings.HasSuffix(rawURL, ".pdf") {
		return websearch.Page{
			URL:         rawURL,
			Title:       "report.pdf",
			ContentType: "application/pdf",
			Raw:         []byte("%PDF-1.4\n%test\n"),
			IsBinary:    true,
		}, nil
	}
	return websearch.Page{
		URL:         rawURL,
		Title:       "Quokka Guide",
		ContentType: "text/html",
		Text:        "Quokkas live on Rottnest Island off Western Australia.",
		Raw:         []byte("<html><body>Quokkas live on Rottnest Island.</body></html>"),
	}, nil
}

func (s *spyFetcher) calls() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.urls...)
}

type testLocalIndex struct{ s *index.Syncer }

func (l testLocalIndex) SearchLocal(q string, limit int) ([]websearch.LocalHit, error) {
	hits, err := l.s.Search(q, index.Options{Kinds: []string{index.KindNote, index.KindDocument}, Limit: limit})
	if err != nil {
		return nil, err
	}
	out := make([]websearch.LocalHit, len(hits))
	for i, h := range hits {
		out[i] = websearch.LocalHit{Kind: h.Kind, Src: h.Src, Title: h.Title, Text: h.Snippet, Snippet: h.Snippet}
	}
	return out, nil
}

type webRig struct {
	srv     *httptest.Server
	port    string
	origin  string
	cookie  *http.Cookie
	store   *chats.Store
	files   *sources.Store
	prov    *spySearchProvider
	fetcher *spyFetcher
	script  *scriptedEngine
}

type scriptedEngine struct {
	mu    sync.Mutex
	steps []string
	idx   int
	srv   *httptest.Server
}

func newScriptedEngine(t *testing.T, steps ...string) *scriptedEngine {
	t.Helper()
	se := &scriptedEngine{steps: steps}
	se.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			_, _ = w.Write([]byte(`{"status":"ok"}`))
			return
		}
		se.mu.Lock()
		step := "data: [DONE]\n\n"
		if se.idx < len(se.steps) {
			step = se.steps[se.idx]
			se.idx++
		}
		se.mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(step))
	}))
	t.Cleanup(se.srv.Close)
	return se
}

func openTestNotesIndex(t *testing.T, base string) (*notes.Store, *index.Syncer) {
	t.Helper()
	pages, err := notes.Open(filepath.Join(base, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { pages.Close() })
	if _, err := pages.Create("", "InvoiceNote", "# Private Invoice\n\nCustomer code ACME-9042 paid 148.50 EUR.\n"); err != nil {
		t.Fatal(err)
	}
	ix, err := index.Open(filepath.Join(base, "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ix.Close() })
	syncer := index.NewSyncer(ix, pages, nil)
	if err := syncer.Sync(); err != nil {
		t.Fatal(err)
	}
	return pages, syncer
}

func newWebRig(t *testing.T, steps ...string) *webRig {
	t.Helper()
	base := t.TempDir()
	store, err := chats.Open(filepath.Join(base, "chats"))
	if err != nil {
		t.Fatal(err)
	}
	pages, syncer := openTestNotesIndex(t, base)
	files, _ := sources.Open(filepath.Join(base, "sources"))
	sheets, _ := canvas.Open(filepath.Join(base, "canvas"), func(string, string) bool { return false })
	se := newScriptedEngine(t, steps...)
	eng, err := engine.New(se.srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	prov, fetcher := &spySearchProvider{}, &spyFetcher{}
	settings, _ := websearch.OpenSettings(filepath.Join(base, "web-search.json"))
	webSvc := &websearch.Service{
		Provider: prov, Fetcher: fetcher, Guard: &websearch.PrivacyGuard{Local: testLocalIndex{syncer}},
		Approvals: &websearch.Approvals{}, Settings: settings, Sources: files,
		ChatTitle: func(id string) string {
			if c, err := store.Get(id); err == nil {
				return c.Title
			}
			return "Chat"
		},
		Wait: 5 * time.Second,
	}
	srv := httptest.NewUnstartedServer(nil)
	u, _ := url.Parse("http://" + srv.Listener.Addr().String())
	port := u.Port()
	cfg := Config{
		Port: port, Token: testToken, Engine: eng, Chats: store, Notes: pages, Sources: files, Canvas: sheets,
		ChatAgent: &agent.ChatRunner{Engine: eng, Canvas: sheets, Sources: files, Web: webSvc},
		WebSearch: webSvc, Web: fstest.MapFS{"index.html": {Data: []byte("<!doctype html>")}},
	}
	srv.Config.Handler = New(cfg)
	srv.Start()
	t.Cleanup(srv.Close)

	rig := &webRig{srv: srv, port: port, origin: "http://127.0.0.1:" + port, store: store, files: files, prov: prov, fetcher: fetcher, script: se}
	rig.signIn(t)
	return rig
}

func (r *webRig) signIn(t *testing.T) {
	t.Helper()
	resp := r.do(t, "POST", "/api/session", `{"token":"`+testToken+`"}`)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusNoContent {
		t.Fatalf("sign in: %d", resp.StatusCode)
	}
	if cookies := resp.Cookies(); len(cookies) > 0 {
		r.cookie = cookies[0]
	}
}

func (r *webRig) do(t *testing.T, method, path, body string) *http.Response {
	t.Helper()
	var rd *strings.Reader
	if body != "" {
		rd = strings.NewReader(body)
	}
	var req *http.Request
	var err error
	if rd != nil {
		req, err = http.NewRequest(method, r.origin+path, rd)
	} else {
		req, err = http.NewRequest(method, r.origin+path, nil)
	}
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Origin", r.origin)
	req.Header.Set("Sec-Fetch-Site", "same-origin")
	req.Header.Set("X-Tona-App", "1")
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	if r.cookie != nil {
		req.AddCookie(r.cookie)
	}
	resp, err := r.srv.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func sseToolCall(id, name, args string) string {
	b, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{
			"delta": map[string]any{
				"role": "assistant",
				"tool_calls": []map[string]any{{
					"index":    0,
					"id":       id,
					"type":     "function",
					"function": map[string]string{"name": name, "arguments": args},
				}},
			},
		}},
	})
	return fmt.Sprintf("data: %s\n\ndata: [DONE]\n\n", b)
}

func sseAnswer(text string) string {
	b, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{
			"delta": map[string]any{"role": "assistant", "content": text},
		}},
	})
	return fmt.Sprintf("data: %s\n\ndata: [DONE]\n\n", b)
}

func (r *webRig) sendWithApprovals(t *testing.T, chatID, prompt string, onApproval func(websearch.ApprovalRequest)) ([]websearch.ApprovalRequest, chats.Message) {
	t.Helper()
	resp := r.do(t, "POST", "/api/chats/"+chatID+"/messages", fmt.Sprintf(`{"content":%q}`, prompt))
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("send status: %d", resp.StatusCode)
	}
	var eventName string
	var approvals []websearch.ApprovalRequest
	var done chats.Message
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "event: ") {
			eventName = strings.TrimPrefix(line, "event: ")
			continue
		}
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if eventName == "web_approval" {
			var req websearch.ApprovalRequest
			if err := json.Unmarshal([]byte(data), &req); err != nil {
				t.Fatal(err)
			}
			approvals = append(approvals, req)
			onApproval(req)
		} else if eventName == "done" {
			_ = json.Unmarshal([]byte(data), &done)
		}
	}
	return approvals, done
}

func TestWebSearchEndToEndApprovalAndResultFetch(t *testing.T) {
	rig := newWebRig(t,
		sseToolCall("c1", "web_search", `{"queries":["model draft 1","model draft 2"]}`),
		sseToolCall("c2", "web_fetch", `{"url":"https://wildlife.example.org/quokka"}`),
		sseAnswer("Quokkas live on Rottnest Island."),
	)
	chat, _ := rig.store.Create("Quokka")
	approvals, done := rig.sendWithApprovals(t, chat.ID, "Where do quokkas live?", func(req websearch.ApprovalRequest) {
		if len(rig.prov.calls()) != 0 {
			t.Fatalf("provider called before approval: %v", rig.prov.calls())
		}
		r2 := rig.do(t, "POST", "/api/web-search/approvals/"+req.ID, `{"allow":true,"queries":["edited quokka query"]}`)
		r2.Body.Close()
		if r2.StatusCode != http.StatusNoContent {
			t.Fatalf("approval POST: %d", r2.StatusCode)
		}
	})
	if len(approvals) != 1 || approvals[0].Kind != websearch.KindSearch {
		t.Fatalf("expected exactly 1 search approval: %+v", approvals)
	}
	if !reflect.DeepEqual(rig.prov.calls(), []string{"edited quokka query"}) {
		t.Fatalf("provider queries = %v, want exact edited query", rig.prov.calls())
	}
	if !reflect.DeepEqual(rig.fetcher.calls(), []string{"https://wildlife.example.org/quokka"}) {
		t.Fatalf("fetcher calls = %v", rig.fetcher.calls())
	}
	if len(done.Sources) != 1 || done.Sources[0].ID == "" {
		t.Fatalf("expected citable source persisted on message, got %+v", done.Sources)
	}
}

func TestArbitraryURLAndLeakGuardOverHTTP(t *testing.T) {
	rig := newWebRig(t,
		sseToolCall("c1", "web_fetch", `{"url":"https://papers.example.org/report.pdf"}`),
		sseAnswer("Saved report."),
		sseToolCall("c2", "web_search", `{"queries":["ACME-9042 invoice status"]}`),
		sseAnswer("Skipped leaking search."),
	)
	chat, _ := rig.store.Create("Audit")
	setResp := rig.do(t, "PUT", "/api/web-search/settings", `{"auto_approve_search":true}`)
	setResp.Body.Close()
	if setResp.StatusCode != http.StatusOK {
		t.Fatalf("PUT settings: %d", setResp.StatusCode)
	}

	fetchApprovals, _ := rig.sendWithApprovals(t, chat.ID, "Fetch report", func(req websearch.ApprovalRequest) {
		if len(rig.fetcher.calls()) != 0 {
			t.Fatal("arbitrary URL fetched before approval")
		}
		r2 := rig.do(t, "POST", "/api/web-search/approvals/"+req.ID, `{"allow":true}`)
		r2.Body.Close()
	})
	if len(fetchApprovals) != 1 || fetchApprovals[0].Kind != websearch.KindFetch || len(rig.fetcher.calls()) != 1 {
		t.Fatalf("arbitrary URL approval failed: %+v calls=%v", fetchApprovals, rig.fetcher.calls())
	}

	guardApprovals, _ := rig.sendWithApprovals(t, chat.ID, "Check ACME-9042", func(req websearch.ApprovalRequest) {
		r2 := rig.do(t, "POST", "/api/web-search/approvals/"+req.ID, `{"allow":false}`)
		r2.Body.Close()
	})
	if len(guardApprovals) != 1 || !guardApprovals[0].GuardTriggered || len(rig.prov.calls()) != 0 {
		t.Fatalf("leak guard must block auto-approve: %+v calls=%v", guardApprovals, rig.prov.calls())
	}

	r404 := rig.do(t, "POST", "/api/web-search/approvals/deadbeefdeadbeef", `{"allow":true}`)
	r404.Body.Close()
	if r404.StatusCode != http.StatusNotFound {
		t.Fatalf("unknown approval id: got %d, want 404", r404.StatusCode)
	}
}

func TestWebSearchPermissionModesOverHTTP(t *testing.T) {
	rig := newWebRig(t,
		sseToolCall("c1", "web_search", `{"queries":["mode once"]}`),
		sseAnswer("Allowed once."),
		sseToolCall("c2", "web_search", `{"queries":["mode always"]}`),
		sseAnswer("Allowed always."),
		sseToolCall("c3", "web_search", `{"queries":["mode never"]}`),
		sseAnswer("Disabled."),
	)
	chat, _ := rig.store.Create("Modes")

	// Mode 1: Allow this time (once) -> allows search, leaves auto_approve_search=false and disabled=false.
	_, _ = rig.sendWithApprovals(t, chat.ID, "Once", func(req websearch.ApprovalRequest) {
		r := rig.do(t, "POST", "/api/web-search/approvals/"+req.ID, `{"allow":true,"queries":["mode once"],"always_skip":false,"never_allow":false}`)
		r.Body.Close()
	})
	st := rig.getSettings(t)
	if st["auto_approve_search"] != false || st["disabled"] != false {
		t.Fatalf("after once: settings = %+v", st)
	}

	// Mode 2: Always allow -> allows search and persists auto_approve_search=true.
	_, _ = rig.sendWithApprovals(t, chat.ID, "Always", func(req websearch.ApprovalRequest) {
		r := rig.do(t, "POST", "/api/web-search/approvals/"+req.ID, `{"allow":true,"queries":["mode always"],"always_skip":true}`)
		r.Body.Close()
	})
	st = rig.getSettings(t)
	if st["auto_approve_search"] != true || st["disabled"] != false {
		t.Fatalf("after always: settings = %+v", st)
	}

	// Reset to ask before testing Mode 3: Never allow.
	reset := rig.do(t, "PUT", "/api/web-search/settings", `{"auto_approve_search":false,"disabled":false}`)
	reset.Body.Close()
	if reset.StatusCode != http.StatusOK {
		t.Fatalf("reset settings: %d", reset.StatusCode)
	}

	// Mode 3: Never allow -> cancels pending search and persists disabled=true.
	callsBefore := len(rig.prov.calls())
	_, done := rig.sendWithApprovals(t, chat.ID, "Never", func(req websearch.ApprovalRequest) {
		r := rig.do(t, "POST", "/api/web-search/approvals/"+req.ID, `{"allow":false,"never_allow":true}`)
		r.Body.Close()
	})
	if len(rig.prov.calls()) != callsBefore {
		t.Fatalf("never_allow must not run search provider: calls=%v", rig.prov.calls())
	}
	st = rig.getSettings(t)
	if st["disabled"] != true || st["auto_approve_search"] != false {
		t.Fatalf("after never_allow: settings = %+v", st)
	}
	if len(done.Ran) != 1 || done.Ran[0].Text != "Skipped web search (disabled)" {
		t.Fatalf("ran summary after never_allow = %+v", done.Ran)
	}

	// Re-enabling via PUT /api/web-search/settings clears disabled.
	reenable := rig.do(t, "PUT", "/api/web-search/settings", `{"auto_approve_search":false,"disabled":false}`)
	reenable.Body.Close()
	st = rig.getSettings(t)
	if st["disabled"] != false {
		t.Fatalf("after re-enable: settings = %+v", st)
	}
}

func (r *webRig) getSettings(t *testing.T) map[string]any {
	t.Helper()
	resp := r.do(t, "GET", "/api/web-search/settings", "")
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET settings: %d", resp.StatusCode)
	}
	var out map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	return out
}
