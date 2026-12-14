// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/knowledge"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
)

func newAudit1035ChatEngine(t *testing.T, reply string) *httptest.Server {
	t.Helper()
	chunk, err := json.Marshal(map[string]any{
		"choices": []map[string]any{{"delta": map[string]string{"content": reply}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: " + string(chunk) + "\n\ndata: [DONE]\n\n"))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestSendMessageRejectsInvalidScope(t *testing.T) {
	eng := newAudit1035ChatEngine(t, "ok")
	f, _, _ := newScopeFixture(t, eng.URL)
	chat, err := f.store.Create("")
	if err != nil {
		t.Fatal(err)
	}

	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+chat.ID+"/messages",
		`{"content":"hello","scope":"private"}`))
	if res.Code != http.StatusBadRequest {
		t.Fatalf("invalid scope status = %d, want 400: %s", res.Code, res.Body.String())
	}
	var errBody struct {
		Error string `json:"error"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &errBody); err != nil {
		t.Fatalf("decode error body: %v", err)
	}
	if errBody.Error != "bad_scope" {
		t.Fatalf("error code = %q, want %q", errBody.Error, "bad_scope")
	}
}

func assertLocalChatStored1035(t *testing.T, f *fixture, chatID string) {
	t.Helper()
	gotChat, err := f.store.Get(chatID)
	if err != nil {
		t.Fatal(err)
	}
	if gotChat.Title != chats.DefaultTitle {
		t.Fatalf("local-scope chat auto-titled to %q, want %q", gotChat.Title, chats.DefaultTitle)
	}
	if len(gotChat.Messages) != 4 || !chats.IsAllLocal(gotChat) {
		t.Fatalf("expected 4 all-local messages, got %+v", gotChat.Messages)
	}
	for i, m := range gotChat.Messages {
		if !m.IsLocal() {
			t.Fatalf("message[%d] (role=%s) has scope %q, want %q", i, m.Role, m.Scope, chats.ScopeLocal)
		}
	}
}

func assertLocalChatIsolated1035(
	t *testing.T, f *fixture, ks *knowledge.Store, chatID string, markers []string,
) {
	t.Helper()
	assertLocalChatStored1035(t, f, chatID)
	for _, marker := range markers {
		if hits := scopeSearchHits(t, f, marker); len(hits) != 0 {
			t.Fatalf("local chat marker %q leaked into GET /api/search: %+v", marker, hits)
		}
	}
	if _, err := f.cfg.Knowledge.Sync(context.Background()); err != nil {
		t.Fatal(err)
	}
	for _, query := range append(markers, "Acme Payroll") {
		if hits, err := ks.QueryContext(query, "", 5); err != nil || len(hits) != 0 {
			t.Fatalf("local chat leaked into knowledge graph for %q: hits=%+v err=%v", query, hits, err)
		}
	}
	for _, ch := range doSyncPull(t, f, 0).Chats {
		if ch.ID == chatID || strings.Contains(ch.Title, markers[0]) {
			t.Fatalf("all-local chat leaked into GET /api/sync: %+v", ch)
		}
	}
}

func TestSendMessageLocalScopeStaysAllLocalAcrossSearchKGAndSync(t *testing.T) {
	const (
		promptMarker = "CONFIDENTIAL_DOC_PROMPT_1035"
		replyMarker  = "CONFIDENTIAL_DOC_ANSWER_1035"
		turn2Marker  = "CONFIDENTIAL_FOLLOWUP_1035"
	)
	eng := newAudit1035ChatEngine(t, "Summary for "+replyMarker+" regarding Acme Payroll.")
	f, docs, _ := newScopeFixture(t, eng.URL)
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
	f.h = New(f.cfg)
	f.login(t)

	chat, err := f.store.Create("")
	if err != nil {
		t.Fatal(err)
	}

	for _, text := range []string{
		"Document: \"Private Salary Memo\" Excerpt: " + promptMarker,
		"Follow-up question: " + turn2Marker,
	} {
		payload, _ := json.Marshal(map[string]any{"content": text, "scope": chats.ScopeLocal})
		res := f.do(t, f.api(http.MethodPost, "/api/chats/"+chat.ID+"/messages", string(payload)))
		if res.Code != http.StatusOK {
			t.Fatalf("send local message status %d: %s", res.Code, res.Body.String())
		}
	}
	assertLocalChatIsolated1035(t, f, ks, chat.ID, []string{promptMarker, replyMarker, turn2Marker})
}
