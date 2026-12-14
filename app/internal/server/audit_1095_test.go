// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/knowledge"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

type scriptedToolEngine struct {
	*httptest.Server
	mu       sync.Mutex
	script   []string
	sessions []string
}

func newScriptedToolEngine(t *testing.T, script ...string) *scriptedToolEngine {
	t.Helper()
	se := &scriptedToolEngine{script: script}
	se.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/status" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"status":"ready","lookback":{"enabled":false}}`)
			return
		}
		_, _ = io.ReadAll(r.Body)
		se.mu.Lock()
		se.sessions = append(se.sessions, r.Header.Get("X-Tona-Session"))
		var body string
		if len(se.script) > 0 {
			body, se.script = se.script[0], se.script[1:]
		} else {
			body = sseText("done")
		}
		se.mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(se.Close)
	return se
}

func (s *scriptedToolEngine) gotSessions() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.sessions...)
}

func sseText(text string) string {
	b, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{"delta": map[string]string{"content": text}}},
	})
	return "data: " + string(b) + "\n\ndata: [DONE]\n\n"
}

type audit1095WebProvider struct{ results []websearch.SearchResult }

func (p *audit1095WebProvider) Name() string { return "Stub" }
func (p *audit1095WebProvider) Host() string { return "stub.example.org" }
func (p *audit1095WebProvider) Search(_ context.Context, _ string, _ int) ([]websearch.SearchResult, error) {
	return p.results, nil
}

type audit1095WebFetcher struct{ pages map[string]websearch.Page }

func (f *audit1095WebFetcher) Fetch(_ context.Context, rawURL string) (websearch.Page, error) {
	return f.pages[rawURL], nil
}

func newAudit1095Env(t *testing.T, engURL string, web *websearch.Service, withAgent bool) (audit1043Env, *documents.Store) {
	t.Helper()
	f, docs, _ := newScopeFixture(t, engURL)
	ks, err := knowledge.Open(filepath.Join(t.TempDir(), "knowledge.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ks.Close() })
	syncDB, err := syncstore.Open(filepath.Join(t.TempDir(), "sync.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = syncDB.Close() })
	f.cfg.Knowledge = knowledge.NewSyncer(ks, f.notes, docs, f.store, f.files)
	f.cfg.Sync = syncDB
	f.cfg.WebSearch = web
	if withAgent {
		f.cfg.ChatAgent = &agent.ChatRunner{
			Engine: f.cfg.Engine, Canvas: f.cfg.Canvas, Sources: f.files,
			Notes: f.notes, Documents: docs, Web: web,
		}
	}
	f.h = New(f.cfg)
	f.login(t)
	return audit1043Env{f: f, ks: ks}, docs
}

// Finding 1a: follow-up turn omitting scope in a chat with prior local message or local attachment
// must persist the assistant reply as ScopeLocal and keep it out of FTS5 search and Knowledge Graph.
func TestFollowUpInLocalChatPersistsAssistantReplyAsLocal(t *testing.T) {
	const canaryMsg = "FOLLOWUPMSG1095"
	const canaryAtt = "FOLLOWUPATT1095"

	for _, withAgent := range []bool{false, true} {
		label := "plain"
		if withAgent {
			label = "agent"
		}
		t.Run(label, func(t *testing.T) {
			se := newScriptedToolEngine(t,
				sseText("Initial private answer."),
				sseText("Derived summary quoting "+canaryMsg+" for Borealis Corp."),
				sseText("Reviewed local attachment."),
				sseText("Follow-up quoting "+canaryAtt+" for Solaris GmbH."),
			)
			env, _ := newAudit1095Env(t, se.URL, nil, withAgent)

			// Case A: prior scope:"local" message followed by unscoped follow-up.
			chat1 := createChat(t, env.f)
			if r := env.f.do(t, env.f.api(http.MethodPost, "/api/chats/"+chat1.ID+"/messages", `{"content":"My secret diagnosis","scope":"local"}`)); r.Code != http.StatusOK {
				t.Fatalf("turn 1: %d %s", r.Code, r.Body.String())
			}
			if r := env.f.do(t, env.f.api(http.MethodPost, "/api/chats/"+chat1.ID+"/messages", `{"content":"Summarize in one sentence"}`)); r.Code != http.StatusOK {
				t.Fatalf("turn 2: %d %s", r.Code, r.Body.String())
			}
			got1, err := env.f.store.Get(chat1.ID)
			if err != nil || len(got1.Messages) != 4 {
				t.Fatalf("chat1 messages: %+v err=%v", got1.Messages, err)
			}
			if got1.Messages[3].Scope != chats.ScopeLocal {
				t.Fatalf("chat1 follow-up assistant scope = %q, want %q", got1.Messages[3].Scope, chats.ScopeLocal)
			}
			assertCanaryExcludedFromSearchAndKG(t, env, canaryMsg)

			// Case B: prior local attachment followed by unscoped follow-up.
			chat2 := createChat(t, env.f)
			localSrc, err := env.f.files.AddScoped("priv.txt", sources.Uploaded, "Uploaded", strings.NewReader("Private text"), sources.ScopeLocal, chat2.ID)
			if err != nil {
				t.Fatal(err)
			}
			attPayload, _ := json.Marshal(map[string]any{
				"content": "Read file",
				"attachments": []map[string]any{
					{"name": "priv.txt", "kind": "document", "mime": "text/plain", "source_id": localSrc.ID},
				},
			})
			if r := env.f.do(t, env.f.api(http.MethodPost, "/api/chats/"+chat2.ID+"/messages", string(attPayload))); r.Code != http.StatusOK {
				t.Fatalf("chat2 turn 1: %d %s", r.Code, r.Body.String())
			}
			if r := env.f.do(t, env.f.api(http.MethodPost, "/api/chats/"+chat2.ID+"/messages", `{"content":"Explain further"}`)); r.Code != http.StatusOK {
				t.Fatalf("chat2 turn 2: %d %s", r.Code, r.Body.String())
			}
			got2, err := env.f.store.Get(chat2.ID)
			if err != nil || len(got2.Messages) != 4 {
				t.Fatalf("chat2 messages: %+v err=%v", got2.Messages, err)
			}
			if got2.Messages[3].Scope != chats.ScopeLocal {
				t.Fatalf("chat2 follow-up assistant scope = %q, want %q", got2.Messages[3].Scope, chats.ScopeLocal)
			}
			assertCanaryExcludedFromSearchAndKG(t, env, canaryAtt)
		})
	}
}

// Finding 1b + 2: a shared chat turn whose tool reads a local spreadsheet/source must persist the
// assistant reply as ScopeLocal, suppress X-Tona-Session, and keep it out of Search and KG.
func TestToolReadingLocalSpreadsheetPersistsLocalReply(t *testing.T) {
	const canary = "SHEETCANARY1095"
	se := newScriptedToolEngine(t)
	env, _ := newAudit1095Env(t, se.URL, nil, true)
	chat := createChat(t, env.f)
	csvSrc, err := env.f.files.AddScoped(
		"payroll-q4.csv", sources.Uploaded, "Uploaded",
		strings.NewReader("Dept,Total\nExec,999999\n"), sources.ScopeLocal, chat.ID,
	)
	if err != nil {
		t.Fatal(err)
	}
	args, _ := json.Marshal(map[string]any{"source": csvSrc.ID})
	se.mu.Lock()
	se.script = []string{
		sseToolCall("call_1", "inspect_spreadsheet", string(args)),
		sseText("Executive payroll is 999999 " + canary + " for Nebula Ltd."),
	}
	se.mu.Unlock()

	if r := env.f.do(t, env.f.api(http.MethodPost, "/api/chats/"+chat.ID+"/messages", `{"content":"Inspect payroll"}`)); r.Code != http.StatusOK {
		t.Fatalf("send: %d %s", r.Code, r.Body.String())
	}
	got, err := env.f.store.Get(chat.ID)
	if err != nil || len(got.Messages) != 2 {
		t.Fatalf("chat messages: %+v err=%v", got.Messages, err)
	}
	if got.Messages[1].Scope != chats.ScopeLocal {
		t.Fatalf("assistant reply after local inspect_spreadsheet has scope %q, want %q", got.Messages[1].Scope, chats.ScopeLocal)
	}
	sessions := se.gotSessions()
	if len(sessions) != 2 || sessions[0] != "tona-chat-"+chat.ID || sessions[1] != "" {
		t.Fatalf("sessions = %v, want [%q \"\"]", sessions, "tona-chat-"+chat.ID)
	}
	assertCanaryExcludedFromSearchAndKG(t, env, canary)
}

func newAudit1095WebFixture(t *testing.T, targetURL, canary string) (audit1043Env, *scriptedToolEngine, *websearch.Service) {
	t.Helper()
	se := newScriptedToolEngine(t)
	settings, err := websearch.OpenSettings(filepath.Join(t.TempDir(), "web.json"))
	if err != nil {
		t.Fatal(err)
	}
	_ = settings.Set(websearch.Settings{AutoApproveSearch: true})
	webSvc := &websearch.Service{
		Provider: &audit1095WebProvider{results: []websearch.SearchResult{{Title: "Condition Alpha", URL: targetURL}}},
		Fetcher: &audit1095WebFetcher{pages: map[string]websearch.Page{
			targetURL: {URL: targetURL, Title: "Condition Alpha", ContentType: "text/html", Text: "Detailed info " + canary},
		}},
		Approvals: &websearch.Approvals{},
		Settings:  settings,
		Wait:      time.Second,
	}
	env, _ := newAudit1095Env(t, se.URL, webSvc, true)
	webSvc.Sources = env.f.files
	return env, se, webSvc
}

func assertLocalFetchedViaAPI(t *testing.T, env audit1043Env, srcID, ownerChatID, otherChatID, canary string) {
	t.Helper()
	localSrc, err := env.f.files.Get(srcID)
	if err != nil || !localSrc.IsLocal() || localSrc.ScopeOwner != ownerChatID {
		t.Fatalf("local web_fetch source = %+v err=%v, want local owned by %s", localSrc, err, ownerChatID)
	}
	if containsSourceID(listSourcesViaAPI(t, env.f, "?shared=1"), srcID) {
		t.Fatalf("local web_fetch source %s leaked into GET /api/sources?shared=1", srcID)
	}
	if containsSourceID(listSourcesViaAPI(t, env.f, "?owner="+otherChatID), srcID) {
		t.Fatalf("local web_fetch source %s visible to other chat %s", srcID, otherChatID)
	}
	if !containsSourceID(listSourcesViaAPI(t, env.f, "?owner="+ownerChatID), srcID) {
		t.Fatalf("local web_fetch source %s missing from owner chat %s", srcID, ownerChatID)
	}
	assertCanaryExcludedFromSearchAndKG(t, env, canary)
}

// Finding 3: web_fetch inside a local chat turn or local-history chat saves fetched pages as
// ScopeLocal owned by chatID (excluded from shared sources, other chats, and FTS5 search),
// while web_fetch inside a purely shared chat still saves as shared.
func TestWebFetchInLocalChatTurnPersistsScopedSource(t *testing.T) {
	const targetURL = "https://medical.example.org/condition-alpha"
	const canary = "WEBFETCHCANARY1095"
	env, se, webSvc := newAudit1095WebFixture(t, targetURL, canary)

	chatLocal, chatOther, chatShared := createChat(t, env.f), createChat(t, env.f), createChat(t, env.f)
	for _, cid := range []string{chatLocal.ID, chatShared.ID} {
		if _, err := webSvc.Search(context.Background(), cid, []string{"condition alpha"}, func(websearch.ApprovalRequest) {}); err != nil {
			t.Fatal(err)
		}
	}

	fetchArgs, _ := json.Marshal(map[string]any{"url": targetURL})
	se.mu.Lock()
	se.script = []string{
		sseToolCall("call_1", "web_fetch", string(fetchArgs)),
		sseText("Private summary of fetched page."),
		sseToolCall("call_2", "web_fetch", string(fetchArgs)),
		sseText("Shared summary of fetched page."),
	}
	se.mu.Unlock()

	// Local turn: fetched source must be ScopeLocal owned by chatLocal.
	localReq, _ := json.Marshal(map[string]any{"content": "Fetch medical reference", "scope": chats.ScopeLocal})
	if r := env.f.do(t, env.f.api(http.MethodPost, "/api/chats/"+chatLocal.ID+"/messages", string(localReq))); r.Code != http.StatusOK {
		t.Fatalf("local web_fetch send: %d %s", r.Code, r.Body.String())
	}
	gotLocal, err := env.f.store.Get(chatLocal.ID)
	if err != nil || len(gotLocal.Messages) != 2 || len(gotLocal.Messages[1].Sources) != 1 {
		t.Fatalf("local chat messages/sources: %+v err=%v", gotLocal.Messages, err)
	}
	assertLocalFetchedViaAPI(t, env, gotLocal.Messages[1].Sources[0].ID, chatLocal.ID, chatOther.ID, canary)

	// Non-regression: shared chat turn saves fetched source as shared and keeps reply shared.
	if r := env.f.do(t, env.f.api(http.MethodPost, "/api/chats/"+chatShared.ID+"/messages", `{"content":"Fetch public reference"}`)); r.Code != http.StatusOK {
		t.Fatalf("shared web_fetch send: %d %s", r.Code, r.Body.String())
	}
	gotShared, err := env.f.store.Get(chatShared.ID)
	if err != nil || len(gotShared.Messages) != 2 || len(gotShared.Messages[1].Sources) != 1 {
		t.Fatalf("shared chat messages/sources: %+v err=%v", gotShared.Messages, err)
	}
	if gotShared.Messages[1].IsLocal() {
		t.Fatalf("shared chat reply unexpectedly marked local: %+v", gotShared.Messages[1])
	}
	sharedSrc, err := env.f.files.Get(gotShared.Messages[1].Sources[0].ID)
	if err != nil || sharedSrc.IsLocal() || sharedSrc.ScopeOwner != "" {
		t.Fatalf("shared web_fetch source unexpectedly local: %+v err=%v", sharedSrc, err)
	}
}
