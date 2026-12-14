// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/knowledge"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
)

type audit1043Env struct {
	f  *fixture
	ks *knowledge.Store
}

func newAudit1043Env(t *testing.T, reply string) audit1043Env {
	t.Helper()
	eng := newAudit1035ChatEngine(t, reply)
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
	return audit1043Env{f: f, ks: ks}
}

func assertCanaryExcludedFromSearchAndKG(t *testing.T, env audit1043Env, canary string) {
	t.Helper()
	if hits := scopeSearchHits(t, env.f, canary); len(hits) != 0 {
		t.Fatalf("canary %q leaked into GET /api/search: %+v", canary, hits)
	}
	if _, err := env.f.cfg.Knowledge.Sync(context.Background()); err != nil {
		t.Fatal(err)
	}
	if hits, err := env.ks.QueryContext(canary, "", 5); err != nil || len(hits) != 0 {
		t.Fatalf("canary %q leaked into knowledge graph: hits=%+v err=%v", canary, hits, err)
	}
}

func listSourcesViaAPI(t *testing.T, f *fixture, query string) []sourceView {
	t.Helper()
	res := f.do(t, f.api(http.MethodGet, "/api/sources"+query, ""))
	if res.Code != http.StatusOK {
		t.Fatalf("GET /api/sources%s status %d: %s", query, res.Code, res.Body.String())
	}
	var body struct {
		Sources []sourceView `json:"sources"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode sources list: %v", err)
	}
	return body.Sources
}

func containsSourceID(list []sourceView, id string) bool {
	for _, item := range list {
		if item.ID == id {
			return true
		}
	}
	return false
}

// Path A: empty prompt text + local attachment (omitting top-level scope) must persist both user message
// and assistant reply as ScopeLocal and exclude the all-local chat from Search, Knowledge Graph, and Sync.
func TestSendMessagePathAEmptyTextLocalAttachmentReplyStaysLocal(t *testing.T) {
	const canary = "ZEBRAPATHA1043"
	env := newAudit1043Env(t, "Summary quoting "+canary+" from Acme Payroll.")
	chat, err := env.f.store.Create("")
	if err != nil {
		t.Fatal(err)
	}
	localSrc, err := env.f.files.AddScoped(
		"private-payroll.txt", sources.Uploaded, "Uploaded from this PC",
		strings.NewReader("Payroll details "+canary), sources.ScopeLocal, chat.ID,
	)
	if err != nil {
		t.Fatal(err)
	}

	payload, _ := json.Marshal(map[string]any{
		"content": "",
		"attachments": []map[string]any{
			{"name": "private-payroll.txt", "kind": "document", "mime": "text/plain", "source_id": localSrc.ID},
		},
	})
	res := env.f.do(t, env.f.api(http.MethodPost, "/api/chats/"+chat.ID+"/messages", string(payload)))
	if res.Code != http.StatusOK {
		t.Fatalf("send status %d: %s", res.Code, res.Body.String())
	}

	gotChat, err := env.f.store.Get(chat.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(gotChat.Messages) != 2 {
		t.Fatalf("expected 2 messages, got %+v", gotChat.Messages)
	}
	if gotChat.Messages[0].Scope != chats.ScopeLocal || gotChat.Messages[1].Scope != chats.ScopeLocal {
		t.Fatalf("expected both user and assistant messages local, got user=%q assistant=%q",
			gotChat.Messages[0].Scope, gotChat.Messages[1].Scope)
	}
	if !chats.IsAllLocal(gotChat) {
		t.Fatalf("expected all-local chat for Path A, got %+v", gotChat.Messages)
	}
	assertCanaryExcludedFromSearchAndKG(t, env, canary)
	assertCanaryExcludedFromSearchAndKG(t, env, "Acme Payroll")
	for _, ch := range doSyncPull(t, env.f, 0).Chats {
		if ch.ID == chat.ID {
			t.Fatalf("all-local Path A chat leaked into GET /api/sync: %+v", ch)
		}
	}
}

// Path B: non-empty prompt text + local attachment (omitting top-level scope) must persist the assistant
// reply as ScopeLocal so quoted local content is excluded from FTS5 Search and Knowledge Graph.
func TestSendMessagePathBNonEmptyTextLocalAttachmentReplyStaysLocal(t *testing.T) {
	const canary = "ZEBRAPATHB1043"
	env := newAudit1043Env(t, "The attached private file specifies "+canary+" for Acme Legal.")
	chat, err := env.f.store.Create("Mixed Review")
	if err != nil {
		t.Fatal(err)
	}
	localSrc, err := env.f.files.AddScoped(
		"contract-draft.txt", sources.Uploaded, "Uploaded from this PC",
		strings.NewReader("Clause "+canary), sources.ScopeLocal, chat.ID,
	)
	if err != nil {
		t.Fatal(err)
	}

	payload, _ := json.Marshal(map[string]any{
		"content": "Please summarize the key clause.",
		"attachments": []map[string]any{
			{"name": "contract-draft.txt", "kind": "document", "mime": "text/plain", "source_id": localSrc.ID},
		},
	})
	res := env.f.do(t, env.f.api(http.MethodPost, "/api/chats/"+chat.ID+"/messages", string(payload)))
	if res.Code != http.StatusOK {
		t.Fatalf("send status %d: %s", res.Code, res.Body.String())
	}

	gotChat, err := env.f.store.Get(chat.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(gotChat.Messages) != 2 {
		t.Fatalf("expected 2 messages, got %+v", gotChat.Messages)
	}
	if gotChat.Messages[1].Scope != chats.ScopeLocal {
		t.Fatalf("assistant reply scope = %q, want %q", gotChat.Messages[1].Scope, chats.ScopeLocal)
	}
	assertCanaryExcludedFromSearchAndKG(t, env, canary)
	assertCanaryExcludedFromSearchAndKG(t, env, "Acme Legal")

	// Inline local text attachment with non-empty prompt and omitted top-level scope also isolates the reply.
	const inlineCanary = "ZEBRAINLINE1043"
	env2 := newAudit1043Env(t, "Inline excerpt contains "+inlineCanary+" for Helios Holdings.")
	chat2, err := env2.f.store.Create("Mixed Review Two")
	if err != nil {
		t.Fatal(err)
	}
	inlinePayload, _ := json.Marshal(map[string]any{
		"content": "Summarize attached note",
		"attachments": []map[string]any{
			{"name": "secret.txt", "kind": "text", "mime": "text/plain", "text": inlineCanary, "scope": "local"},
		},
	})
	if r2 := env2.f.do(t, env2.f.api(http.MethodPost, "/api/chats/"+chat2.ID+"/messages", string(inlinePayload))); r2.Code != http.StatusOK {
		t.Fatalf("inline local send status %d: %s", r2.Code, r2.Body.String())
	}
	got2, err := env2.f.store.Get(chat2.ID)
	if err != nil || len(got2.Messages) != 2 || got2.Messages[1].Scope != chats.ScopeLocal {
		t.Fatalf("inline local text reply not local: %+v err=%v", got2.Messages, err)
	}
	assertCanaryExcludedFromSearchAndKG(t, env2, inlineCanary)
	assertCanaryExcludedFromSearchAndKG(t, env2, "Helios Holdings")
}

func assertLocalInlineImageIsolated(t *testing.T, f *fixture, chatAID, chatBID, srcID string) {
	t.Helper()
	src, err := f.files.Get(srcID)
	if err != nil || !src.IsLocal() || src.ScopeOwner != chatAID {
		t.Fatalf("inline image source not locally owned by chatA: src=%+v err=%v", src, err)
	}
	if containsSourceID(listSourcesViaAPI(t, f, "?shared=1"), src.ID) {
		t.Fatalf("local inline image %s leaked into GET /api/sources?shared=1", src.ID)
	}
	if containsSourceID(listSourcesViaAPI(t, f, "?owner="+chatBID), src.ID) {
		t.Fatalf("local inline image %s visible to other chat %s", src.ID, chatBID)
	}
	if !containsSourceID(listSourcesViaAPI(t, f, "?owner="+chatAID), src.ID) {
		t.Fatalf("local inline image %s missing from owner chat %s list", src.ID, chatAID)
	}
	stealBody, _ := json.Marshal(map[string]any{
		"content": "Attach chatA image",
		"attachments": []map[string]any{
			{"name": "private-receipt.png", "kind": "image", "mime": "image/png", "source_id": src.ID},
		},
	})
	noteCall(t, f, http.MethodPost, "/api/chats/"+chatBID+"/messages", string(stealBody), http.StatusBadRequest)
}

// Inline images and inline text uploaded inside a scope:"local" chat message (omitting attachment-level scope)
// inherit ScopeLocal and persist atomically without leaking into shared Sources or other chats.
func TestSendMessageLocalScopeInheritsToInlineImageAndTextAtomically(t *testing.T) {
	eng := newAudit1035ChatEngine(t, "Private screenshot analyzed.")
	f, _, _ := newScopeFixture(t, eng.URL)
	chatA, err := f.store.Create("")
	if err != nil {
		t.Fatal(err)
	}
	chatB, err := f.store.Create("Other Chat")
	if err != nil {
		t.Fatal(err)
	}
	dataURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString(tinyPNG)

	var stop atomic.Bool
	var sharedLeaks atomic.Int64
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for !stop.Load() {
			if list, err := f.files.List(sources.Filter{SharedOnly: true}); err == nil && len(list) > 0 {
				sharedLeaks.Add(int64(len(list)))
			}
		}
	}()

	payload, _ := json.Marshal(map[string]any{
		"content": "Inspect this private screenshot",
		"scope":   chats.ScopeLocal,
		"attachments": []map[string]any{
			{"name": "private-receipt.png", "kind": "image", "mime": "image/png", "data_url": dataURL},
			{"name": "private-note.txt", "kind": "text", "mime": "text/plain", "text": "Inline private text"},
		},
	})
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+chatA.ID+"/messages", string(payload)))
	stop.Store(true)
	wg.Wait()
	if res.Code != http.StatusOK {
		t.Fatalf("send local inline image status %d: %s", res.Code, res.Body.String())
	}
	if sharedLeaks.Load() != 0 {
		t.Fatalf("observed %d transient shared leaks in Sources while persisting local inline image", sharedLeaks.Load())
	}

	gotChat, err := f.store.Get(chatA.ID)
	if err != nil || len(gotChat.Messages) != 2 || len(gotChat.Messages[0].Attachments) != 2 {
		t.Fatalf("unexpected saved messages: %+v err=%v", gotChat.Messages, err)
	}
	imgAtt, txtAtt := gotChat.Messages[0].Attachments[0], gotChat.Messages[0].Attachments[1]
	if imgAtt.Scope != chats.ScopeLocal || txtAtt.Scope != chats.ScopeLocal || imgAtt.SourceID == "" {
		t.Fatalf("inline attachments did not inherit local scope: img=%+v txt=%+v", imgAtt, txtAtt)
	}
	assertLocalInlineImageIsolated(t, f, chatA.ID, chatB.ID, imgAtt.SourceID)
}

func assertSourcesStayShared(t *testing.T, f *fixture, ids []string, otherChatID string) {
	t.Helper()
	for _, id := range ids {
		gotSrc, err := f.files.Get(id)
		if err != nil || gotSrc.IsLocal() || gotSrc.ScopeOwner != "" {
			t.Fatalf("pre-existing shared source %s was downgraded: %+v err=%v", id, gotSrc, err)
		}
		if !containsSourceID(listSourcesViaAPI(t, f, "?shared=1"), id) {
			t.Fatalf("pre-existing shared source %s disappeared from GET /api/sources?shared=1", id)
		}
	}
	useB, _ := json.Marshal(map[string]any{
		"content": "Use shared handbook",
		"attachments": []map[string]any{
			{"name": "handbook.txt", "kind": "document", "mime": "text/plain", "source_id": ids[0]},
		},
	})
	if resB := f.do(t, f.api(http.MethodPost, "/api/chats/"+otherChatID+"/messages", string(useB))); resB.Code != http.StatusOK {
		t.Fatalf("other chat could not attach shared doc after local turn: %d %s", resB.Code, resB.Body.String())
	}
}

// Referencing pre-existing shared library sources in a scope:"local" turn must NOT downgrade those
// shared sources to local unless the attachment itself explicitly requests scope:"local".
func TestSendMessageLocalScopePreservesReferencedSharedSources(t *testing.T) {
	eng := newAudit1035ChatEngine(t, "Private commentary on shared files.")
	f, _, _ := newScopeFixture(t, eng.URL)
	sharedDoc, err := f.files.Add("handbook.txt", sources.Uploaded, "Uploaded from this PC",
		strings.NewReader("Company handbook text"))
	if err != nil {
		t.Fatal(err)
	}
	sharedImg, err := f.files.Add("diagram.png", sources.Uploaded, "Uploaded from this PC",
		bytes.NewReader(tinyPNG))
	if err != nil {
		t.Fatal(err)
	}
	chatA, err := f.store.Create("Private Turn")
	if err != nil {
		t.Fatal(err)
	}
	chatB, err := f.store.Create("Shared Consumer")
	if err != nil {
		t.Fatal(err)
	}

	payload, _ := json.Marshal(map[string]any{
		"content": "Compare these privately",
		"scope":   chats.ScopeLocal,
		"attachments": []map[string]any{
			{"name": "handbook.txt", "kind": "document", "mime": "text/plain", "source_id": sharedDoc.ID},
			{"name": "diagram.png", "kind": "image", "mime": "image/png", "source_id": sharedImg.ID},
		},
	})
	if res := f.do(t, f.api(http.MethodPost, "/api/chats/"+chatA.ID+"/messages", string(payload))); res.Code != http.StatusOK {
		t.Fatalf("send local turn with shared sources status %d: %s", res.Code, res.Body.String())
	}
	gotChat, err := f.store.Get(chatA.ID)
	if err != nil || len(gotChat.Messages) != 2 || !chats.IsAllLocal(gotChat) {
		t.Fatalf("expected local messages in chatA: %+v err=%v", gotChat.Messages, err)
	}
	assertSourcesStayShared(t, f, []string{sharedDoc.ID, sharedImg.ID}, chatB.ID)

	// Explicit attachment-level scope:"local" still locks a referenced source when requested.
	explicitLocal, _ := json.Marshal(map[string]any{
		"content": "Lock this document now",
		"scope":   chats.ScopeLocal,
		"attachments": []map[string]any{
			{"name": "handbook.txt", "kind": "document", "mime": "text/plain", "source_id": sharedDoc.ID, "scope": "local"},
		},
	})
	if resLock := f.do(t, f.api(http.MethodPost, "/api/chats/"+chatA.ID+"/messages", string(explicitLocal))); resLock.Code != http.StatusOK {
		t.Fatalf("explicit local lock status %d: %s", resLock.Code, resLock.Body.String())
	}
	locked, err := f.files.Get(sharedDoc.ID)
	if err != nil || !locked.IsLocal() || locked.ScopeOwner != chatA.ID {
		t.Fatalf("explicit attachment scope=local did not lock source: %+v err=%v", locked, err)
	}
}
