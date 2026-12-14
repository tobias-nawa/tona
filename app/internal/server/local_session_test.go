// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

type recordedEngine struct {
	*httptest.Server
	mu       sync.Mutex
	sessions []string
}

func newRecordedEngine(t *testing.T) *recordedEngine {
	t.Helper()
	rec := &recordedEngine{}
	rec.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/status" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"status":"ready","lookback":{"enabled":false}}`)
			return
		}
		if r.URL.Path != "/v1/chat/completions" {
			http.NotFound(w, r)
			return
		}
		b, _ := io.ReadAll(r.Body)
		rec.mu.Lock()
		rec.sessions = append(rec.sessions, r.Header.Get("X-Tona-Session"))
		rec.mu.Unlock()
		if strings.Contains(string(b), `"stream":false`) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"choices":[{"message":{"role":"assistant","content":"{\"title\":\"Extracted\",\"doc_type\":\"Invoice\",\"sender\":\"Acme\",\"summary\":\"Summary\",\"folder\":\"Finance\",\"tags\":[],\"fields\":{}}"}}]}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n")
	}))
	t.Cleanup(rec.Close)
	return rec
}

func (r *recordedEngine) take() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := append([]string(nil), r.sessions...)
	r.sessions = nil
	return out
}

func TestLocalAndMixedChatOmitsSessionHeader(t *testing.T) {
	for _, withAgent := range []bool{false, true} {
		name := "plain_stream"
		if withAgent {
			name = "chat_runner"
		}
		t.Run(name, func(t *testing.T) {
			rec := newRecordedEngine(t)
			f := newFixture(t, rec.URL, "")
			if withAgent {
				f.cfg.ChatAgent = &agent.ChatRunner{Engine: f.cfg.Engine, Canvas: f.cfg.Canvas, Sources: f.files}
				f.h = New(f.cfg)
				f.login(t)
			}
			assertSharedAndMixedChatSessions(t, f, rec)
			assertLocalAttachmentChatSessions(t, f, rec)
		})
	}
}

func assertSharedAndMixedChatSessions(t *testing.T, f *fixture, rec *recordedEngine) {
	t.Helper()
	sharedChat := createChat(t, f)
	if res := f.do(t, f.api(http.MethodPost, "/api/chats/"+sharedChat.ID+"/messages", `{"content":"Hello shared"}`)); res.Code != http.StatusOK {
		t.Fatalf("shared send = %d: %s", res.Code, res.Body.String())
	}
	if got := rec.take(); len(got) != 1 || got[0] != "tona-chat-"+sharedChat.ID {
		t.Fatalf("shared chat sessions = %v, want [%q]", got, "tona-chat-"+sharedChat.ID)
	}

	mixedChat := createChat(t, f)
	if res := f.do(t, f.api(http.MethodPost, "/api/chats/"+mixedChat.ID+"/messages", `{"content":"Secret salary","scope":"local"}`)); res.Code != http.StatusOK {
		t.Fatalf("local send = %d: %s", res.Code, res.Body.String())
	}
	if res := f.do(t, f.api(http.MethodPost, "/api/chats/"+mixedChat.ID+"/messages", `{"content":"Now summarize"}`)); res.Code != http.StatusOK {
		t.Fatalf("mixed follow-up = %d: %s", res.Code, res.Body.String())
	}
	if got := rec.take(); len(got) != 2 || got[0] != "" || got[1] != "" {
		t.Fatalf("local+mixed chat sessions = %v, want [\"\" \"\"]", got)
	}
}

func assertLocalAttachmentChatSessions(t *testing.T, f *fixture, rec *recordedEngine) {
	t.Helper()
	attChat := createChat(t, f)
	src, err := f.files.Add("private.txt", sources.Uploaded, "Uploaded", strings.NewReader("Private doc text"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.files.SetScope(src.ID, sources.ScopeLocal, attChat.ID); err != nil {
		t.Fatal(err)
	}
	payload := `{"content":"Review file","attachments":[{"name":"private.txt","kind":"text","mime":"text/plain","source_id":"` + src.ID + `","scope":"local","text":"Private doc text"}]}`
	if res := f.do(t, f.api(http.MethodPost, "/api/chats/"+attChat.ID+"/messages", payload)); res.Code != http.StatusOK {
		t.Fatalf("local att send = %d: %s", res.Code, res.Body.String())
	}
	if res := f.do(t, f.api(http.MethodPost, "/api/chats/"+attChat.ID+"/messages", `{"content":"Follow up"}`)); res.Code != http.StatusOK {
		t.Fatalf("local att follow-up = %d: %s", res.Code, res.Body.String())
	}
	if res := f.do(t, f.api(http.MethodPost, "/api/chats/"+attChat.ID+"/compact", `{}`)); res.Code != http.StatusOK {
		t.Fatalf("local att compact = %d: %s", res.Code, res.Body.String())
	}
	if got := rec.take(); len(got) != 3 || got[0] != "" || got[1] != "" || got[2] != "" {
		t.Fatalf("local attachment + compact sessions = %v, want [\"\" \"\" \"\"]", got)
	}
}

func TestLocalNoteChatRouteOmitsSessionHeader(t *testing.T) {
	rec := newRecordedEngine(t)
	f := newFixture(t, rec.URL, "")
	if _, err := f.notes.Create("", "SharedNote", "Shared info."); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "PrivateNote", "Private info."); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.SetScope("PrivateNote", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}

	if res := f.do(t, f.api(http.MethodPost, "/api/notes/chat", `{"page":"SharedNote","content":"Hi"}`)); res.Code != http.StatusOK {
		t.Fatalf("shared note chat = %d: %s", res.Code, res.Body.String())
	}
	if res := f.do(t, f.api(http.MethodPost, "/api/notes/chat", `{"page":"PrivateNote","content":"Hi"}`)); res.Code != http.StatusOK {
		t.Fatalf("local note chat = %d: %s", res.Code, res.Body.String())
	}
	got := rec.take()
	wantShared := agent.NotesSessionID("SharedNote")
	if len(got) != 2 || got[0] != wantShared || got[1] != "" {
		t.Fatalf("note chat sessions = %v, want [%q \"\"]", got, wantShared)
	}
}

func TestLocalDocumentOperationsOmitSessionHeader(t *testing.T) {
	rec := newRecordedEngine(t)
	f, docs, _ := newScopeFixture(t, rec.URL)
	eng, err := engine.New(rec.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	docs.Extractor = &documents.ModelExtractor{Client: eng}

	sharedDoc, err := docs.Ingest(context.Background(), "shared-v1.txt", []byte("Shared invoice 100 EUR"), nil)
	if err != nil {
		t.Fatal(err)
	}
	rec.take()
	if res := f.do(t, f.api(http.MethodPost, "/api/documents/"+sharedDoc.ID+"/retry", `{}`)); res.Code != http.StatusOK {
		t.Fatalf("shared retry = %d: %s", res.Code, res.Body.String())
	}
	if got := rec.take(); len(got) != 1 || got[0] != "tona-doc-"+sharedDoc.ID {
		t.Fatalf("shared doc retry sessions = %v, want [%q]", got, "tona-doc-"+sharedDoc.ID)
	}

	localDoc, err := docs.Ingest(context.Background(), "secret-v1.txt", []byte("Secret tax return v1"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := docs.SetScope(localDoc.ID, documents.ScopeLocal, "chat-owner"); err != nil {
		t.Fatal(err)
	}
	rec.take()

	if res := f.do(t, f.api(http.MethodPost, "/api/documents/"+localDoc.ID+"/retry", `{}`)); res.Code != http.StatusOK {
		t.Fatalf("local retry = %d: %s", res.Code, res.Body.String())
	}
	v2B64 := base64.StdEncoding.EncodeToString([]byte("Secret tax return v2 updated"))
	verBody := `{"filename":"secret-v2.txt","content_base64":"` + v2B64 + `","note":"v2"}`
	if res := f.do(t, f.api(http.MethodPost, "/api/documents/"+localDoc.ID+"/versions", verBody)); res.Code != http.StatusCreated {
		t.Fatalf("local upload version = %d: %s", res.Code, res.Body.String())
	}
	if res := f.do(t, f.api(http.MethodPost, "/api/documents/"+localDoc.ID+"/versions/1/restore", `{}`)); res.Code != http.StatusOK {
		t.Fatalf("local restore version = %d: %s", res.Code, res.Body.String())
	}
	if res := f.do(t, f.api(http.MethodPost, "/api/documents/"+localDoc.ID+"/versions/3/split", `{}`)); res.Code != http.StatusCreated {
		t.Fatalf("local split version = %d: %s", res.Code, res.Body.String())
	}
	_ = f.do(t, f.api(http.MethodPost, "/api/documents/"+localDoc.ID+"/resolve-version", `{"action":"attach"}`))

	got := rec.take()
	if len(got) < 4 {
		t.Fatalf("expected at least 4 extraction engine calls for local doc ops, got %d (%v)", len(got), got)
	}
	for i, sid := range got {
		if sid != "" {
			t.Errorf("local doc op engine call %d leaked X-Tona-Session = %q", i, sid)
		}
	}
}

type ledgerFilterSeed struct {
	sharedChatID string
	localChatID  string
	retroChatID  string
	attChatID    string
	sharedDocID  string
	localDocID   string
}

func seedLedgerFilterFixture(t *testing.T, f *fixture, docs *documents.Store) ledgerFilterSeed {
	t.Helper()
	sharedChat, localChat, retroChat, attChat := createChat(t, f), createChat(t, f), createChat(t, f), createChat(t, f)
	now := time.Now().UTC()
	if _, err := f.store.Append(sharedChat.ID, chats.Message{Role: "user", Content: "Public Q", Time: now}); err != nil {
		t.Fatal(err)
	}
	if _, err := f.store.Append(localChat.ID, chats.Message{Role: "user", Content: "Private Q", Scope: chats.ScopeLocal, Time: now}); err != nil {
		t.Fatal(err)
	}
	if _, err := f.store.Append(retroChat.ID, chats.Message{Role: "user", Content: "Initially shared", Time: now}); err != nil {
		t.Fatal(err)
	}
	if res := f.do(t, f.api(http.MethodPatch, "/api/chats/"+retroChat.ID+"/messages/0/scope", `{"scope":"local"}`)); res.Code != http.StatusOK {
		t.Fatalf("retro patch scope = %d: %s", res.Code, res.Body.String())
	}
	if _, err := f.store.Append(attChat.ID, chats.Message{
		Role: "user", Content: "See file", Attachments: []chats.Attachment{{Name: "a.txt", Kind: "text", Scope: chats.ScopeLocal}}, Time: now,
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "PublicPlan", "Shared plan"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "SidecarVault", "Secret vault"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.SetScope("SidecarVault", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "FrontVault", "---\nscope: local\n---\nSecret frontmatter"); err != nil {
		t.Fatal(err)
	}
	sharedDoc, err := docs.Ingest(context.Background(), "public.txt", []byte("Public doc"), nil)
	if err != nil {
		t.Fatal(err)
	}
	localDoc, err := docs.Ingest(context.Background(), "private.txt", []byte("Private doc"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := docs.SetScope(localDoc.ID, documents.ScopeLocal, localChat.ID); err != nil {
		t.Fatal(err)
	}
	return ledgerFilterSeed{
		sharedChatID: sharedChat.ID,
		localChatID:  localChat.ID,
		retroChatID:  retroChat.ID,
		attChatID:    attChat.ID,
		sharedDocID:  sharedDoc.ID,
		localDocID:   localDoc.ID,
	}
}

func TestFilterLocalLedgerDropsBlockedSessionsCompletely(t *testing.T) {
	var ledgerJSON string
	engSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/tona/v1/context/ledger" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, ledgerJSON)
			return
		}
		http.NotFound(w, r)
	}))
	defer engSrv.Close()

	f, docs, _ := newScopeFixture(t, engSrv.URL)
	seed := seedLedgerFilterFixture(t, f, docs)

	sidecarSum := sha256.Sum256([]byte("SidecarVault"))
	sidecarSession := "tona-notes-" + hex.EncodeToString(sidecarSum[:8])
	if got := agent.NotesSessionID("SidecarVault"); got != sidecarSession {
		t.Fatalf("NotesSessionID parity mismatch: got %q, want %q", got, sidecarSession)
	}

	payload := engine.LedgerResponse{
		LookbackEnabled: true,
		Sessions: []engine.LedgerSession{
			{SessionID: "tona-chat-" + seed.localChatID, Entries: []engine.LedgerEntry{{ID: "L1", Kind: "fact", Status: "active", Scope: "general", Text: "Private fact without files"}}},
			{SessionID: "tona-chat-" + seed.retroChatID, Entries: nil},
			{SessionID: "tona-chat-" + seed.attChatID, Entries: []engine.LedgerEntry{{ID: "L2", Kind: "fact", Status: "active", Scope: "general", Text: "Att chat fact"}}},
			{SessionID: sidecarSession, Entries: []engine.LedgerEntry{{ID: "L3", Kind: "fact", Status: "active", Scope: "general", Text: "Sidecar note fact without files"}}},
			{SessionID: agent.NotesSessionID("FrontVault"), Entries: nil},
			{SessionID: "tona-doc-" + seed.localDocID, Entries: []engine.LedgerEntry{{ID: "L4", Kind: "fact", Status: "active", Scope: "general", Text: "Local doc fact without files"}}},
			{SessionID: "tona-chat-" + seed.sharedChatID, Entries: []engine.LedgerEntry{{ID: "S1", Kind: "fact", Status: "active", Scope: "general", Text: "Shared chat fact"}}},
			{SessionID: agent.NotesSessionID("PublicPlan"), Entries: []engine.LedgerEntry{{ID: "S2", Kind: "fact", Status: "active", Scope: "general", Text: "Shared note fact"}}},
			{SessionID: "tona-doc-" + seed.sharedDocID, Entries: []engine.LedgerEntry{{ID: "S3", Kind: "fact", Status: "active", Scope: "general", Text: "Shared doc fact"}}},
		},
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	ledgerJSON = string(raw)

	res := f.do(t, f.api(http.MethodGet, "/api/knowledge/graph", ""))
	if res.Code != http.StatusOK {
		t.Fatalf("GET /api/knowledge/graph = %d: %s", res.Code, res.Body.String())
	}
	var graph KnowledgeGraph
	if err := json.Unmarshal(res.Body.Bytes(), &graph); err != nil {
		t.Fatal(err)
	}
	wantSessions := map[string]bool{
		"tona-chat-" + seed.sharedChatID:   true,
		agent.NotesSessionID("PublicPlan"): true,
		"tona-doc-" + seed.sharedDocID:     true,
	}
	if len(graph.Sessions) != len(wantSessions) {
		t.Fatalf("got %d sessions (%+v), want %d (%v)", len(graph.Sessions), graph.Sessions, len(wantSessions), wantSessions)
	}
	for _, sess := range graph.Sessions {
		if !wantSessions[sess.SessionID] {
			t.Errorf("unexpected blocked session leaked into graph: %+v", sess)
		}
	}
	if graph.Stats.Entries != 3 {
		t.Fatalf("graph.Stats.Entries = %d, want 3 (nodes=%+v)", graph.Stats.Entries, graph.Nodes)
	}
}
