// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func mustWriteTestFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func seedD31NotesTree(t *testing.T, f *fixture) {
	t.Helper()
	notesDir := filepath.Join(t.TempDir(), "notes")
	pages, err := notes.Open(notesDir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = pages.Close() })
	f.notes = pages
	f.cfg.Notes = pages
	f.h = New(f.cfg)

	if _, err := f.notes.Create("", "SharedParent", "Public parent"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.CreateScoped("SharedParent", "SecretChild", "TOP-SECRET-CHILD", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "PureShared", "Public only"); err != nil {
		t.Fatal(err)
	}
	mustWriteTestFile(t, filepath.Join(notesDir, "VirtualPrivate", "HiddenLeaf.md"), "---\nscope: local\n---\nSecret")
	mustWriteTestFile(t, filepath.Join(notesDir, "VirtualPrivate", "secret~bad.md"), "bad")
	mustWriteTestFile(t, filepath.Join(notesDir, "SharedParent", "SecretChild", "diag~file.md"), "bad")
	mustWriteTestFile(t, filepath.Join(notesDir, "shared~ok.md"), "bad")
}

func TestPairedDeviceD31LocalSubtreeVirtualFoldersAndSkippedNames(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	seedD31NotesTree(t, f)

	// GET /api/notes for paired device drops empty virtual folder and hides skipped names inside local folders.
	treeRes := f.do(t, lanBearerRequest(http.MethodGet, "/api/notes", "", dev.DeviceToken))
	if treeRes.Code != http.StatusOK {
		t.Fatalf("paired GET /api/notes = %d %s", treeRes.Code, treeRes.Body)
	}
	body := treeRes.Body.String()
	for _, leak := range []string{"SecretChild", "VirtualPrivate", "HiddenLeaf", "secret~bad.md", "diag~file.md"} {
		if strings.Contains(body, leak) {
			t.Fatalf("paired GET /api/notes leaked %q: %s", leak, body)
		}
	}
	if !strings.Contains(body, "SharedParent") || !strings.Contains(body, "shared~ok.md") {
		t.Fatalf("paired GET /api/notes missing shared entries: %s", body)
	}

	// Paired delete/rename/move on SharedParent (which has a local child) must be rejected WITHOUT leaking child counts.
	for _, tc := range []struct{ path, payload string }{
		{"/api/notes/delete", `{"path":"SharedParent","children":false}`},
		{"/api/notes/delete", `{"path":"SharedParent","children":true}`},
		{"/api/notes/rename", `{"path":"SharedParent","name":"RenamedParent"}`},
		{"/api/notes/move", `{"path":"SharedParent","parent":"PureShared"}`},
	} {
		res := f.do(t, lanBearerRequest(http.MethodPost, tc.path, tc.payload, dev.DeviceToken))
		if res.Code != http.StatusForbidden && res.Code != http.StatusNotFound {
			t.Fatalf("paired POST %s %s = %d %s, want 403 or 404", tc.path, tc.payload, res.Code, res.Body)
		}
		if strings.Contains(res.Body.String(), "has_children") || strings.Contains(res.Body.String(), "child pages") {
			t.Fatalf("paired POST %s leaked child count: %s", tc.path, res.Body)
		}
	}
	if _, err := f.notes.Page("SharedParent/SecretChild"); err != nil {
		t.Fatalf("SecretChild was damaged by rejected paired mutation: %v", err)
	}
}

func TestPairedDeviceD32SourceUsedInRedaction(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	pubSrc, err := f.files.Add("shared-report.txt", sources.Uploaded, "Uploaded", strings.NewReader("Public report"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "PublicNote", "Hello"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.CreateScoped("", "PrivateMedical", "Diagnosis", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	localChatID := seedLocalChat(t, f, "LOCAL-CHAT-SECRET", chats.Message{Role: "user", Content: "Secret only", Scope: chats.ScopeLocal, Time: now})
	mixedChatID := seedLocalChat(t, f, "",
		chats.Message{Role: "user", Content: "SECRET-FIRST-TURN", Scope: chats.ScopeLocal, Time: now},
		chats.Message{Role: "user", Content: "Shared followup question", Time: now.Add(time.Second)},
	)
	for _, u := range []sources.Use{
		{Kind: "note", Ref: "PublicNote", Title: "PublicNote"},
		{Kind: "note", Ref: "PrivateMedical", Title: "PrivateMedical"},
		{Kind: "chat", Ref: localChatID, Title: "LOCAL-CHAT-SECRET"},
		{Kind: "chat", Ref: mixedChatID, Title: "SECRET-FIRST-TURN"},
	} {
		if err := f.files.RecordUse(pubSrc.ID, u); err != nil {
			t.Fatal(err)
		}
	}

	for _, tc := range []struct{ method, path, body string }{
		{http.MethodGet, "/api/sources", ""},
		{http.MethodGet, "/api/sources/" + pubSrc.ID, ""},
		{http.MethodPut, "/api/sources/" + pubSrc.ID + "/keep", `{"keep":true}`},
	} {
		res := f.do(t, lanBearerRequest(tc.method, tc.path, tc.body, dev.DeviceToken))
		if res.Code != http.StatusOK {
			t.Fatalf("paired %s %s = %d %s", tc.method, tc.path, res.Code, res.Body)
		}
		out := res.Body.String()
		for _, leak := range []string{"PrivateMedical", "LOCAL-CHAT-SECRET", "SECRET-FIRST-TURN"} {
			if strings.Contains(out, leak) {
				t.Fatalf("paired %s %s leaked %q in UsedIn: %s", tc.method, tc.path, leak, out)
			}
		}
		if !strings.Contains(out, "PublicNote") || !strings.Contains(out, `"title":"New chat"`) {
			t.Fatalf("paired %s %s missing sanitized shared uses: %s", tc.method, tc.path, out)
		}
	}
}

func TestPairedDeviceD33LiveAttachmentSourceScopeLookup(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	now := time.Now().UTC()
	src, err := f.files.Add("later-local.txt", sources.Uploaded, "Uploaded", strings.NewReader("Later marked local"))
	if err != nil {
		t.Fatal(err)
	}
	chatID := seedLocalChat(t, f, "Shared Chat",
		chats.Message{
			Role: "user", Content: "See attached file", Time: now,
			Attachments: []chats.Attachment{{Name: "later-local.txt", Kind: "document", SourceID: src.ID}},
		},
		chats.Message{Role: "assistant", Content: "Shared answer", Time: now.Add(time.Second)},
	)
	if _, err := f.store.InsertCompact(chatID, 2, "COMPACT-SUMMARY-OF-LATER-LOCAL", 2); err != nil {
		t.Fatal(err)
	}
	// Upgrade the source to local AFTER the attachment was recorded without att.Scope="local".
	if _, err := f.files.SetScope(src.ID, sources.ScopeLocal, chatID); err != nil {
		t.Fatal(err)
	}

	res := f.do(t, lanBearerRequest(http.MethodGet, "/api/chats/"+chatID, "", dev.DeviceToken))
	if res.Code != http.StatusOK {
		t.Fatalf("paired GET /api/chats/%s = %d %s", chatID, res.Code, res.Body)
	}
	var got chats.Chat
	if err := json.Unmarshal(res.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(res.Body.String(), "later-local.txt") || strings.Contains(res.Body.String(), "COMPACT-SUMMARY-OF-LATER-LOCAL") {
		t.Fatalf("paired GET chat leaked live-local attachment or subsequent compact summary: %s", res.Body)
	}
	if len(got.Messages) != 2 || len(got.Messages[0].Attachments) != 0 {
		t.Fatalf("expected 2 non-compact messages with local attachment omitted, got %+v", got.Messages)
	}
}
