// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/url"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func newPairedPrivacyFixture(t *testing.T) (*fixture, *documents.Store, pairAuthResp, *http.Cookie) {
	t.Helper()
	f, devStore := newPersistentLANFixture(t, filepath.Join(t.TempDir(), "devices.db"))
	t.Cleanup(func() { _ = devStore.Close() })
	docs, err := documents.Open(filepath.Join(t.TempDir(), "docs"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = docs.Close() })
	f.cfg.Documents = docs
	f.h = New(f.cfg)
	f.login(t)
	dev, cookie := pairDeviceVia(t, f, "/api/pair/exchange", "Privacy Phone", "ios")
	return f, docs, dev, cookie
}

type pairedChatSeeds struct {
	allLocalID    string
	mixedID       string
	customMixedID string
}

func seedPairedPrivacyChats(t *testing.T, f *fixture) pairedChatSeeds {
	t.Helper()
	now := time.Now().UTC()
	allLocalID := seedLocalChat(t, f, "",
		chats.Message{Role: "user", Content: "Salary secret TOPSECRET-441", Time: now},
		chats.Message{Role: "assistant", Content: "Local reply TOPSECRET-442", Time: now.Add(time.Second)},
	)
	mustSetMsgScope(t, f, allLocalID, 0, chats.ScopeLocal)
	mustSetMsgScope(t, f, allLocalID, 1, chats.ScopeLocal)

	mixedID := seedLocalChat(t, f, "",
		chats.Message{Role: "user", Content: "Medical secret DIAG-991", Time: now},
		chats.Message{
			Role: "user", Content: "Shared question", Time: now.Add(time.Second),
			Attachments: []chats.Attachment{
				{Name: "private.txt", Kind: "text", Mime: "text/plain", Scope: chats.ScopeLocal},
				{Name: "public.txt", Kind: "text", Mime: "text/plain"},
			},
		},
		chats.Message{Role: "assistant", Content: "Shared answer", Time: now.Add(2 * time.Second)},
	)
	mustSetMsgScope(t, f, mixedID, 0, chats.ScopeLocal)

	customMixedID := seedLocalChat(t, f, "Weekly Sync",
		chats.Message{Role: "user", Content: "Local first note PRIV-111", Scope: chats.ScopeLocal, Time: now},
		chats.Message{Role: "assistant", Content: "Public recap", Time: now.Add(time.Second)},
	)
	return pairedChatSeeds{allLocalID: allLocalID, mixedID: mixedID, customMixedID: customMixedID}
}

func mustSetMsgScope(t *testing.T, f *fixture, chatID string, idx int, scope string) {
	t.Helper()
	if _, err := f.store.SetMessageScope(chatID, idx, scope); err != nil {
		t.Fatal(err)
	}
}

func assertPairedChatList(t *testing.T, f *fixture, label string, req *http.Request, seeds pairedChatSeeds) {
	t.Helper()
	res := f.do(t, req)
	if res.Code != http.StatusOK {
		t.Fatalf("GET /api/chats (%s) = %d %s", label, res.Code, res.Body)
	}
	body := res.Body.String()
	if strings.Contains(body, "TOPSECRET-441") || strings.Contains(body, "DIAG-991") {
		t.Fatalf("GET /api/chats (%s) leaked local title: %s", label, body)
	}
	var list struct {
		Chats []chats.Meta `json:"chats"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &list); err != nil {
		t.Fatal(err)
	}
	byID := map[string]chats.Meta{}
	for _, m := range list.Chats {
		byID[m.ID] = m
	}
	if _, leaked := byID[seeds.allLocalID]; leaked {
		t.Fatalf("all-local chat leaked in GET /api/chats (%s)", label)
	}
	if got := byID[seeds.mixedID]; got.Title != chats.DefaultTitle {
		t.Fatalf("mixed auto-title (%s) = %q, want %q", label, got.Title, chats.DefaultTitle)
	}
	if got := byID[seeds.customMixedID]; got.Title != "Weekly Sync" {
		t.Fatalf("custom title (%s) = %q, want Weekly Sync", label, got.Title)
	}
}

func assertPairedChatDetail(t *testing.T, f *fixture, bearer string, seeds pairedChatSeeds) {
	t.Helper()
	if res := f.do(t, lanBearerRequest(http.MethodGet, "/api/chats/"+seeds.allLocalID, "", bearer)); res.Code != http.StatusNotFound {
		t.Fatalf("paired GET all-local chat = %d %s, want 404", res.Code, res.Body)
	}
	mixRes := f.do(t, lanBearerRequest(http.MethodGet, "/api/chats/"+seeds.mixedID, "", bearer))
	if mixRes.Code != http.StatusOK {
		t.Fatalf("paired GET mixed chat = %d %s", mixRes.Code, mixRes.Body)
	}
	if strings.Contains(mixRes.Body.String(), "DIAG-991") || strings.Contains(mixRes.Body.String(), "private.txt") {
		t.Fatalf("paired GET mixed chat leaked local content: %s", mixRes.Body)
	}
	var got chats.Chat
	if err := json.Unmarshal(mixRes.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.Title != chats.DefaultTitle || len(got.Messages) != 2 || len(got.Messages[0].Attachments) != 1 {
		t.Fatalf("unexpected paired mixed chat: %+v", got)
	}
}

func assertDesktopChatsUnchanged(t *testing.T, f *fixture, seeds pairedChatSeeds) {
	t.Helper()
	deskList := f.do(t, f.api(http.MethodGet, "/api/chats", ""))
	if deskList.Code != http.StatusOK || !strings.Contains(deskList.Body.String(), seeds.allLocalID) || !strings.Contains(deskList.Body.String(), "DIAG-991") {
		t.Fatalf("desktop GET /api/chats missing local chat/title: %d %s", deskList.Code, deskList.Body)
	}
	deskAll := f.do(t, f.api(http.MethodGet, "/api/chats/"+seeds.allLocalID, ""))
	if deskAll.Code != http.StatusOK || !strings.Contains(deskAll.Body.String(), "TOPSECRET-441") {
		t.Fatalf("desktop GET all-local chat failed: %d %s", deskAll.Code, deskAll.Body)
	}
	deskMix := f.do(t, f.api(http.MethodGet, "/api/chats/"+seeds.mixedID, ""))
	if deskMix.Code != http.StatusOK || !strings.Contains(deskMix.Body.String(), "DIAG-991") || !strings.Contains(deskMix.Body.String(), "private.txt") {
		t.Fatalf("desktop GET mixed chat missing local items: %d %s", deskMix.Code, deskMix.Body)
	}
}

func TestPairedDeviceChatPrivacyAndDesktopUnchanged(t *testing.T) {
	f, _, dev, devCookie := newPairedPrivacyFixture(t)
	seeds := seedPairedPrivacyChats(t, f)
	assertPairedChatList(t, f, "bearer", lanBearerRequest(http.MethodGet, "/api/chats", "", dev.DeviceToken), seeds)
	assertPairedChatList(t, f, "cookie", lanAPIRequest(http.MethodGet, "/api/chats", "", devCookie), seeds)
	assertPairedChatDetail(t, f, dev.DeviceToken, seeds)
	assertDesktopChatsUnchanged(t, f, seeds)
}

type pairedNoteSeeds struct {
	localVerID      string
	histLocalVerID  string
	histSharedVerID string
}

func seedPairedPrivacyNotes(t *testing.T, f *fixture) pairedNoteSeeds {
	t.Helper()
	pgLoc, err := f.notes.Create("", "LocalVault", "# Local v1\n\nLinks to [[PublicNote]].\n")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Save("LocalVault", "# Local v2\n\nLinks to [[PublicNote]].\n", pgLoc.Rev); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.SetScope("LocalVault", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	locVers, err := f.notes.Versions("LocalVault")
	if err != nil || len(locVers) == 0 {
		t.Fatalf("LocalVault versions: %+v err=%v", locVers, err)
	}

	pgPub, err := f.notes.Create("", "PublicNote", "---\nscope: local\n---\n# Historical Secret VER-771\n")
	if err != nil {
		t.Fatal(err)
	}
	pgPub2, err := f.notes.Save("PublicNote", "# Public v2\n\nVisible text.\n", pgPub.Rev)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Save("PublicNote", "# Public v3\n", pgPub2.Rev); err != nil {
		t.Fatal(err)
	}
	return classifyPublicNoteVersions(t, f, locVers[0].ID)
}

func classifyPublicNoteVersions(t *testing.T, f *fixture, localVerID string) pairedNoteSeeds {
	t.Helper()
	pubVers, err := f.notes.Versions("PublicNote")
	if err != nil || len(pubVers) < 2 {
		t.Fatalf("PublicNote versions: %+v err=%v", pubVers, err)
	}
	out := pairedNoteSeeds{localVerID: localVerID}
	for _, v := range pubVers {
		txt, err := f.notes.Version("PublicNote", v.ID)
		if err != nil {
			t.Fatal(err)
		}
		if notes.HasLocalFrontmatter(txt) {
			out.histLocalVerID = v.ID
		} else {
			out.histSharedVerID = v.ID
		}
	}
	if out.histLocalVerID == "" || out.histSharedVerID == "" {
		t.Fatalf("expected both local and shared versions, got %+v", out)
	}
	return out
}

func assertNoteVersionResp(t *testing.T, f *fixture, req *http.Request, wantScope, wantSubstr string) {
	t.Helper()
	res := f.do(t, req)
	if res.Code != http.StatusOK {
		t.Fatalf("GET %s = %d %s", req.URL.RequestURI(), res.Code, res.Body)
	}
	var payload map[string]string
	if err := json.Unmarshal(res.Body.Bytes(), &payload); err != nil {
		t.Fatal(err)
	}
	if payload["scope"] != wantScope || !strings.Contains(payload["text"], wantSubstr) {
		t.Fatalf("GET %s payload = %+v, want scope=%q substr=%q", req.URL.RequestURI(), payload, wantScope, wantSubstr)
	}
}

func TestPairedDeviceNoteVersionAndNoteSiblingPrivacy(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	seeds := seedPairedPrivacyNotes(t, f)

	for _, path := range []string{
		"/api/notes/page?path=LocalVault",
		"/api/notes/versions?path=LocalVault",
		"/api/notes/version?path=LocalVault&id=" + url.QueryEscape(seeds.localVerID),
		"/api/notes/version?path=PublicNote&id=" + url.QueryEscape(seeds.histLocalVerID),
	} {
		if res := f.do(t, lanBearerRequest(http.MethodGet, path, "", dev.DeviceToken)); res.Code != http.StatusNotFound {
			t.Fatalf("paired GET %s = %d %s, want 404", path, res.Code, res.Body)
		}
	}

	assertNoteVersionResp(t, f,
		lanBearerRequest(http.MethodGet, "/api/notes/version?path=PublicNote&id="+url.QueryEscape(seeds.histSharedVerID), "", dev.DeviceToken),
		notes.ScopeShared, "Public v2")
	assertNoteVersionResp(t, f,
		f.api(http.MethodGet, "/api/notes/version?path=PublicNote&id="+url.QueryEscape(seeds.histLocalVerID), ""),
		notes.ScopeLocal, "VER-771")

	treeRes := f.do(t, lanBearerRequest(http.MethodGet, "/api/notes", "", dev.DeviceToken))
	if treeRes.Code != http.StatusOK || strings.Contains(treeRes.Body.String(), "LocalVault") || !strings.Contains(treeRes.Body.String(), "PublicNote") {
		t.Fatalf("paired GET /api/notes leaked LocalVault or dropped PublicNote: %d %s", treeRes.Code, treeRes.Body)
	}
	pubRes := f.do(t, lanBearerRequest(http.MethodGet, "/api/notes/page?path=PublicNote", "", dev.DeviceToken))
	if pubRes.Code != http.StatusOK || strings.Contains(pubRes.Body.String(), "LocalVault") {
		t.Fatalf("paired GET PublicNote leaked LocalVault backlink: %d %s", pubRes.Code, pubRes.Body)
	}
}

type pairedAssetSeeds struct {
	pubDocID, locDocID     string
	pubSrcID, locSrcID     string
	allLocalChat, sharedCh string
}

func seedPairedPrivacyAssets(t *testing.T, f *fixture, docs *documents.Store) pairedAssetSeeds {
	t.Helper()
	now := time.Now().UTC()
	pubDoc, err := docs.Ingest(context.Background(), "public-receipt.txt", []byte("Receipt PUBLIC-DOC-100"), nil)
	if err != nil {
		t.Fatal(err)
	}
	locDoc, err := docs.Ingest(context.Background(), "private-tax.txt", []byte("Tax secret PRIV-DOC-900"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := docs.SetScope(locDoc.ID, documents.ScopeLocal, "chat-owner"); err != nil {
		t.Fatal(err)
	}
	pubSrc, err := f.files.Add("shared-guide.txt", sources.Uploaded, "Uploaded", strings.NewReader("Shared guide"))
	if err != nil {
		t.Fatal(err)
	}
	locSrc, err := f.files.AddScoped("local-diary.txt", sources.Uploaded, "Uploaded", strings.NewReader("Local secret SRC-888"), sources.ScopeLocal, "chat-owner")
	if err != nil {
		t.Fatal(err)
	}
	locImg, err := f.files.AddScoped("local-scan.png", sources.Uploaded, "Uploaded", strings.NewReader("\x89PNG\r\n\x1a\n"), sources.ScopeLocal, "chat-owner")
	if err != nil {
		t.Fatal(err)
	}
	allLocalChat := seedLocalChat(t, f, "", chats.Message{Role: "user", Content: "Hidden", Scope: chats.ScopeLocal, Time: now})
	if _, err := f.cfg.Canvas.Add(allLocalChat, canvas.You, canvas.Text, "Secret Widget", canvas.Content{Text: "Hidden"}, ""); err != nil {
		t.Fatal(err)
	}
	sharedChat := seedLocalChat(t, f, "Shared Chat", chats.Message{Role: "user", Content: "Hello", Time: now})
	if _, err := f.cfg.Canvas.Add(sharedChat, canvas.You, canvas.Text, "Public Widget", canvas.Content{Text: "Visible"}, ""); err != nil {
		t.Fatal(err)
	}
	if _, err := f.cfg.Canvas.Add(sharedChat, canvas.You, canvas.Image, "Local Ref Widget", canvas.Content{Source: locImg.ID}, ""); err != nil {
		t.Fatal(err)
	}
	return pairedAssetSeeds{
		pubDocID: pubDoc.ID, locDocID: locDoc.ID, pubSrcID: pubSrc.ID, locSrcID: locSrc.ID,
		allLocalChat: allLocalChat, sharedCh: sharedChat,
	}
}

func assertPairedNotFound(t *testing.T, f *fixture, bearer string, paths []string) {
	t.Helper()
	for _, p := range paths {
		if res := f.do(t, lanBearerRequest(http.MethodGet, p, "", bearer)); res.Code != http.StatusNotFound {
			t.Fatalf("paired GET %s = %d %s, want 404", p, res.Code, res.Body)
		}
	}
}

func TestPairedDeviceDocumentSourceAndCanvasPrivacy(t *testing.T) {
	f, docs, dev, _ := newPairedPrivacyFixture(t)
	s := seedPairedPrivacyAssets(t, f, docs)

	docList := f.do(t, lanBearerRequest(http.MethodGet, "/api/documents", "", dev.DeviceToken))
	if docList.Code != http.StatusOK || strings.Contains(docList.Body.String(), s.locDocID) || !strings.Contains(docList.Body.String(), s.pubDocID) {
		t.Fatalf("paired GET /api/documents leaked local doc: %d %s", docList.Code, docList.Body)
	}
	srcList := f.do(t, lanBearerRequest(http.MethodGet, "/api/sources?owner=chat-owner", "", dev.DeviceToken))
	if srcList.Code != http.StatusOK || strings.Contains(srcList.Body.String(), s.locSrcID) || !strings.Contains(srcList.Body.String(), s.pubSrcID) {
		t.Fatalf("paired GET /api/sources leaked local source: %d %s", srcList.Code, srcList.Body)
	}
	assertPairedNotFound(t, f, dev.DeviceToken, []string{
		"/api/documents/" + s.locDocID,
		"/api/documents/" + s.locDocID + "/download",
		"/api/documents/" + s.locDocID + "/line-items",
		"/api/documents/" + s.locDocID + "/versions",
		"/api/sources/" + s.locSrcID,
		"/api/sources/" + s.locSrcID + "/text",
		"/api/sources/" + s.locSrcID + "/original",
		"/api/chats/" + s.allLocalChat + "/canvas",
	})

	cvRes := f.do(t, lanBearerRequest(http.MethodGet, "/api/chats/"+s.sharedCh+"/canvas", "", dev.DeviceToken))
	if cvRes.Code != http.StatusOK || strings.Contains(cvRes.Body.String(), "Local Ref Widget") || !strings.Contains(cvRes.Body.String(), "Public Widget") {
		t.Fatalf("paired GET shared canvas leaked local-source widget: %d %s", cvRes.Code, cvRes.Body)
	}
	for _, p := range []string{"/api/documents/" + s.locDocID, "/api/sources/" + s.locSrcID, "/api/chats/" + s.allLocalChat + "/canvas"} {
		if res := f.do(t, f.api(http.MethodGet, p, "")); res.Code != http.StatusOK {
			t.Fatalf("desktop GET %s = %d %s", p, res.Code, res.Body)
		}
	}
}
