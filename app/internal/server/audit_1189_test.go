// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"net/http"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/knowledge"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func sendDocAttachmentMessage(t *testing.T, f *fixture, chatID string, payload map[string]any) {
	t.Helper()
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+chatID+"/messages", string(raw)))
	if res.Code != http.StatusOK {
		t.Fatalf("POST /api/chats/%s/messages = %d: %s", chatID, res.Code, res.Body.String())
	}
}

func assertNoLeakInBody(t *testing.T, route, body, forbiddenRef, forbiddenTitle string) {
	t.Helper()
	if strings.Contains(body, forbiddenTitle) || strings.Contains(body, forbiddenRef) {
		t.Fatalf("%s leaked local chat metadata: %s", route, body)
	}
}

func assertSharedListSourceClean(t *testing.T, f *fixture, srcID, forbiddenRef, forbiddenTitle string) {
	t.Helper()
	res := f.do(t, f.api(http.MethodGet, "/api/sources?shared=1", ""))
	if res.Code != http.StatusOK {
		t.Fatalf("GET /api/sources?shared=1 = %d: %s", res.Code, res.Body.String())
	}
	assertNoLeakInBody(t, "GET /api/sources?shared=1", res.Body.String(), forbiddenRef, forbiddenTitle)
	var listBody struct {
		Sources []sourceView `json:"sources"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &listBody); err != nil {
		t.Fatalf("decode shared source list: %v", err)
	}
	for _, sv := range listBody.Sources {
		if sv.ID != srcID {
			continue
		}
		if len(sv.UsedIn) != 0 {
			t.Fatalf("GET /api/sources?shared=1 returned non-empty UsedIn: %+v", sv.UsedIn)
		}
		return
	}
	t.Fatalf("shared source %s missing from GET /api/sources?shared=1", srcID)
}

func assertSharedSourceEndpointsClean(t *testing.T, f *fixture, srcID, forbiddenRef, forbiddenTitle string) {
	t.Helper()
	gotSrc, err := f.files.Get(srcID)
	if err != nil {
		t.Fatalf("get source %s: %v", srcID, err)
	}
	if len(gotSrc.UsedIn) != 0 {
		t.Fatalf("shared source %s leaked UsedIn: %+v", srcID, gotSrc.UsedIn)
	}
	assertSharedListSourceClean(t, f, srcID, forbiddenRef, forbiddenTitle)

	route := "/api/sources/" + srcID
	getRes := f.do(t, f.api(http.MethodGet, route, ""))
	if getRes.Code != http.StatusOK {
		t.Fatalf("GET %s = %d: %s", route, getRes.Code, getRes.Body.String())
	}
	assertNoLeakInBody(t, "GET "+route, getRes.Body.String(), forbiddenRef, forbiddenTitle)
	var one sourceView
	if err := json.Unmarshal(getRes.Body.Bytes(), &one); err != nil {
		t.Fatalf("decode source %s: %v", srcID, err)
	}
	if len(one.UsedIn) != 0 {
		t.Fatalf("GET %s returned non-empty UsedIn: %+v", route, one.UsedIn)
	}
}

func assertDowngradedLocalSourceState(t *testing.T, f *fixture, srcID, chatID, secretTitle string) {
	t.Helper()
	gotSrc, err := f.files.Get(srcID)
	if err != nil {
		t.Fatal(err)
	}
	if !gotSrc.IsLocal() || gotSrc.ScopeOwner != chatID {
		t.Fatalf("expected downgraded local source owned by %s, got scope=%q owner=%q", chatID, gotSrc.Scope, gotSrc.ScopeOwner)
	}
	want := sources.Use{Kind: "chat", Ref: chatID, Title: "Chat"}
	if len(gotSrc.UsedIn) != 1 || gotSrc.UsedIn[0] != want {
		t.Fatalf("expected redacted UsedIn %+v for all-local chat, got %+v", want, gotSrc.UsedIn)
	}
	listRes := f.do(t, f.api(http.MethodGet, "/api/sources?shared=1", ""))
	if listRes.Code != http.StatusOK {
		t.Fatalf("GET /api/sources?shared=1 = %d: %s", listRes.Code, listRes.Body.String())
	}
	assertNoLeakInBody(t, "GET /api/sources?shared=1", listRes.Body.String(), srcID, secretTitle)
}

func TestAllLocalCustomTitledChatSharedSourceSkipsUsedIn(t *testing.T) {
	eng := newMinimalChatEngine(t)
	f, _, _ := newScopeFixture(t, eng.URL)

	sharedSrc, err := f.files.Add("public-brief-1189.txt", sources.Uploaded, "Uploaded", strings.NewReader("Quarterly public notes"))
	if err != nil {
		t.Fatal(err)
	}
	const secretTitle = "Confidential Merger 1189"
	chat, err := f.store.Create(secretTitle)
	if err != nil {
		t.Fatal(err)
	}

	sendDocAttachmentMessage(t, f, chat.ID, map[string]any{
		"content": "Review this document privately",
		"scope":   chats.ScopeLocal,
		"attachments": []map[string]any{{
			"name":      sharedSrc.Name,
			"kind":      "document",
			"mime":      "text/plain",
			"source_id": sharedSrc.ID,
		}},
	})

	gotChat, err := f.store.Get(chat.ID)
	if err != nil {
		t.Fatal(err)
	}
	if !chats.IsAllLocal(gotChat) {
		t.Fatalf("expected all-local chat, got messages %+v", gotChat.Messages)
	}
	assertSharedSourceEndpointsClean(t, f, sharedSrc.ID, chat.ID, secretTitle)
}

func TestMixedChatLocalTurnSharedSourceSkipsUsedIn(t *testing.T) {
	eng := newMinimalChatEngine(t)
	f, _, _ := newScopeFixture(t, eng.URL)

	sharedSrc, err := f.files.Add("team-handbook-1189.txt", sources.Uploaded, "Uploaded", strings.NewReader("Shared handbook"))
	if err != nil {
		t.Fatal(err)
	}
	const chatTitle = "Mixed Planning 1189"
	chat, err := f.store.Create(chatTitle)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.store.Append(chat.ID, chats.Message{
		Role:    "user",
		Content: "Shared intro message",
		Time:    time.Now().UTC(),
	}); err != nil {
		t.Fatal(err)
	}

	sendDocAttachmentMessage(t, f, chat.ID, map[string]any{
		"content": "Private follow-up on the handbook",
		"scope":   chats.ScopeLocal,
		"attachments": []map[string]any{{
			"name":      sharedSrc.Name,
			"kind":      "document",
			"mime":      "text/plain",
			"source_id": sharedSrc.ID,
		}},
	})

	gotChat, err := f.store.Get(chat.ID)
	if err != nil {
		t.Fatal(err)
	}
	if chats.IsAllLocal(gotChat) {
		t.Fatalf("expected mixed chat with shared message, got %+v", gotChat.Messages)
	}
	if len(gotChat.Messages) < 2 || !gotChat.Messages[1].IsLocal() {
		t.Fatalf("expected second message to be local, got %+v", gotChat.Messages)
	}
	assertSharedSourceEndpointsClean(t, f, sharedSrc.ID, chat.ID, chatTitle)
}

func TestLocalAttachmentDowngradePurgesKnowledgeAndRedactsAllLocalTitle(t *testing.T) {
	eng := newMinimalChatEngine(t)
	f, docs, _ := newScopeFixture(t, eng.URL)
	ks, err := knowledge.Open(filepath.Join(t.TempDir(), "knowledge.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ks.Close() })
	f.cfg.Knowledge = knowledge.NewSyncer(ks, f.notes, docs, f.store, f.files)
	f.h = New(f.cfg)
	f.login(t)

	const marker = "ZephyrAcquisition1189"
	sharedSrc, err := f.files.Add("merger-dossier-1189.txt", sources.Uploaded, "Uploaded", strings.NewReader(marker+" confidential terms"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.cfg.Knowledge.Sync(context.Background()); err != nil {
		t.Fatal(err)
	}
	if hits, qErr := ks.QueryContext(marker, "", 5); qErr != nil || len(hits) == 0 {
		t.Fatalf("expected shared source in knowledge index before downgrade, got hits=%+v err=%v", hits, qErr)
	}

	const secretTitle = "Project Zephyr Secret 1189"
	chat, err := f.store.Create(secretTitle)
	if err != nil {
		t.Fatal(err)
	}

	sendDocAttachmentMessage(t, f, chat.ID, map[string]any{
		"content": "Lock this dossier to this private chat",
		"scope":   chats.ScopeLocal,
		"attachments": []map[string]any{{
			"name":      sharedSrc.Name,
			"kind":      "document",
			"mime":      "text/plain",
			"source_id": sharedSrc.ID,
			"scope":     chats.ScopeLocal,
		}},
	})

	// Knowledge purge must happen eagerly during sendMessage without another Knowledge.Sync pass.
	if hits, qErr := ks.QueryContext(marker, "", 5); qErr != nil || len(hits) != 0 {
		t.Fatalf("downgraded local source remained in knowledge index: hits=%+v err=%v", hits, qErr)
	}
	assertDowngradedLocalSourceState(t, f, sharedSrc.ID, chat.ID, secretTitle)
}

func TestSharedTurnSharedSourceRecordsUsedInTitle(t *testing.T) {
	eng := newMinimalChatEngine(t)
	f, _, _ := newScopeFixture(t, eng.URL)

	sharedSrc, err := f.files.Add("roadmap-1189.txt", sources.Uploaded, "Uploaded", strings.NewReader("Public roadmap"))
	if err != nil {
		t.Fatal(err)
	}
	const chatTitle = "Roadmap Review 1189"
	chat, err := f.store.Create(chatTitle)
	if err != nil {
		t.Fatal(err)
	}

	sendDocAttachmentMessage(t, f, chat.ID, map[string]any{
		"content": "Summarize this shared roadmap",
		"attachments": []map[string]any{{
			"name":      sharedSrc.Name,
			"kind":      "document",
			"mime":      "text/plain",
			"source_id": sharedSrc.ID,
		}},
	})

	want := sources.Use{Kind: "chat", Ref: chat.ID, Title: chatTitle}
	gotSrc, err := f.files.Get(sharedSrc.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(gotSrc.UsedIn) != 1 || gotSrc.UsedIn[0] != want {
		t.Fatalf("expected UsedIn %+v, got %+v", want, gotSrc.UsedIn)
	}

	getRes := f.do(t, f.api(http.MethodGet, "/api/sources/"+sharedSrc.ID, ""))
	if getRes.Code != http.StatusOK {
		t.Fatalf("GET /api/sources/%s = %d: %s", sharedSrc.ID, getRes.Code, getRes.Body.String())
	}
	var one sourceView
	if err := json.Unmarshal(getRes.Body.Bytes(), &one); err != nil {
		t.Fatalf("decode source %s: %v", sharedSrc.ID, err)
	}
	if len(one.UsedIn) != 1 || one.UsedIn[0] != want {
		t.Fatalf("GET /api/sources/%s missing expected UsedIn %+v: %+v", sharedSrc.ID, want, one.UsedIn)
	}
}
