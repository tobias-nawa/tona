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
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/knowledge"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
)

func newMinimalChatEngine(t *testing.T) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestEmptyTextLocalAttachmentSetsLocalScopeAndNoLeak(t *testing.T) {
	eng := newMinimalChatEngine(t)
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

	src, err := f.files.Add("TopSecretPayroll-976.txt", sources.Uploaded, "Uploaded", strings.NewReader("Confidential salary sheet"))
	if err != nil {
		t.Fatal(err)
	}
	chat, err := f.store.Create("")
	if err != nil {
		t.Fatal(err)
	}

	payload, _ := json.Marshal(map[string]any{
		"content": "",
		"attachments": []map[string]any{
			{
				"name":      "TopSecretPayroll-976.txt",
				"kind":      "document",
				"mime":      "text/plain",
				"source_id": src.ID,
				"scope":     chats.ScopeLocal,
			},
		},
	})
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+chat.ID+"/messages", string(payload)))
	if res.Code != http.StatusOK {
		t.Fatalf("send local attachment status %d: %s", res.Code, res.Body.String())
	}

	gotChat, err := f.store.Get(chat.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(gotChat.Messages) == 0 || !gotChat.Messages[0].IsLocal() {
		t.Fatalf("expected message 0 to have ScopeLocal, got %+v", gotChat.Messages)
	}
	assertLocalAttachmentNoLeak(t, f, ks, gotChat, src.ID, "TopSecretPayroll-976")
}

func assertLocalAttachmentNoLeak(t *testing.T, f *fixture, ks *knowledge.Store, c chats.Chat, srcID, marker string) {
	t.Helper()
	if hits := scopeSearchHits(t, f, marker); len(hits) != 0 {
		t.Fatalf("local attachment filename leaked into search index: %+v", hits)
	}
	if got := syncChatTitle(c); got != chats.DefaultTitle {
		t.Fatalf("syncChatTitle = %q, want %q", got, chats.DefaultTitle)
	}
	if !isAllLocalChat(c) {
		t.Fatal("expected all-local chat to be excluded from mobile sync")
	}
	if _, err := f.cfg.Knowledge.Sync(context.Background()); err != nil {
		t.Fatal(err)
	}
	if hits, err := ks.QueryContext("TopSecretPayroll", "", 5); err != nil || len(hits) != 0 {
		t.Fatalf("local attachment filename leaked into knowledge graph: %+v err=%v", hits, err)
	}
	gotSrc, err := f.files.Get(srcID)
	if err != nil {
		t.Fatal(err)
	}
	for _, u := range gotSrc.UsedIn {
		if strings.Contains(u.Title, marker) {
			t.Fatalf("local attachment filename leaked into sources.UsedIn: %+v", gotSrc.UsedIn)
		}
	}
}

func TestEmptyTextMixedScopeAttachmentsUsesOnlySharedFilename(t *testing.T) {
	eng := newMinimalChatEngine(t)
	f, _, _ := newScopeFixture(t, eng.URL)

	chat, err := f.store.Create("")
	if err != nil {
		t.Fatal(err)
	}
	payload, _ := json.Marshal(map[string]any{
		"content": "",
		"attachments": []map[string]any{
			{
				"name":  "PrivateTaxReturn-976.txt",
				"kind":  "text",
				"mime":  "text/plain",
				"text":  "Private tax data",
				"scope": chats.ScopeLocal,
			},
			{
				"name": "PublicAgenda-976.txt",
				"kind": "text",
				"mime": "text/plain",
				"text": "Meeting agenda",
			},
		},
	})
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+chat.ID+"/messages", string(payload)))
	if res.Code != http.StatusOK {
		t.Fatalf("send mixed attachments status %d: %s", res.Code, res.Body.String())
	}

	gotChat, err := f.store.Get(chat.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(gotChat.Messages) == 0 {
		t.Fatal("expected stored user message")
	}
	if gotChat.Messages[0].Content != "PublicAgenda-976.txt" || gotChat.Messages[0].IsLocal() {
		t.Fatalf("unexpected mixed-scope message: %+v", gotChat.Messages[0])
	}
	if gotChat.Title != "PublicAgenda-976.txt" {
		t.Fatalf("chat title = %q, want %q", gotChat.Title, "PublicAgenda-976.txt")
	}
	if hits := scopeSearchHits(t, f, "PrivateTaxReturn-976"); len(hits) != 0 {
		t.Fatalf("local attachment filename leaked into search index: %+v", hits)
	}
	if hits := scopeSearchHits(t, f, "PublicAgenda-976"); len(hits) == 0 {
		t.Fatal("expected shared attachment filename to be searchable")
	}
}

func TestRecordAttachmentSourcesSuppressesLocalFirstMessageTitle(t *testing.T) {
	eng := newMinimalChatEngine(t)
	f, _, _ := newScopeFixture(t, eng.URL)

	chat, err := f.store.Create("")
	if err != nil {
		t.Fatal(err)
	}
	chat, err = f.store.Append(chat.ID, chats.Message{
		Role:    "user",
		Content: "Confidential CobraSecret-976 plan",
		Scope:   chats.ScopeLocal,
		Time:    time.Now().UTC(),
	})
	if err != nil {
		t.Fatal(err)
	}
	sharedSrc, err := f.files.Add("shared-brief.txt", sources.Uploaded, "Uploaded", strings.NewReader("Public brief"))
	if err != nil {
		t.Fatal(err)
	}

	payload, _ := json.Marshal(map[string]any{
		"content": "Summarize this shared brief",
		"attachments": []map[string]any{
			{
				"name":      "shared-brief.txt",
				"kind":      "document",
				"mime":      "text/plain",
				"source_id": sharedSrc.ID,
			},
		},
	})
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+chat.ID+"/messages", string(payload)))
	if res.Code != http.StatusOK {
		t.Fatalf("send shared attachment status %d: %s", res.Code, res.Body.String())
	}

	gotSrc, err := f.files.Get(sharedSrc.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(gotSrc.UsedIn) != 1 {
		t.Fatalf("expected 1 UsedIn entry, got %+v", gotSrc.UsedIn)
	}
	if strings.Contains(gotSrc.UsedIn[0].Title, "CobraSecret-976") || gotSrc.UsedIn[0].Title != chats.DefaultTitle {
		t.Fatalf("sources.UsedIn recorded leaked title: %+v", gotSrc.UsedIn[0])
	}
}
