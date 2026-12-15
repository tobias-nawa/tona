// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func assertSourceUnchanged(t *testing.T, files *sources.Store, before sources.Source) {
	t.Helper()
	got, err := files.Get(before.ID)
	mustOK(t, err)
	if len(got.UsedIn) != len(before.UsedIn) {
		t.Fatalf("source %s UsedIn = %+v; want unchanged %+v", before.ID, got.UsedIn, before.UsedIn)
	}
	if !got.LastUsed.Equal(before.LastUsed) {
		t.Fatalf("source %s LastUsed changed from %v to %v", before.ID, before.LastUsed, got.LastUsed)
	}
}

func TestRecordCanvasUseSkipsLocalChatsOnSharedSources(t *testing.T) {
	dir := t.TempDir()
	files, err := sources.Open(filepath.Join(dir, "sources"))
	mustOK(t, err)
	chatStore, err := chats.Open(filepath.Join(dir, "chats"))
	mustOK(t, err)

	localOnly, err := chatStore.Create("Private Health")
	mustOK(t, err)
	_, err = chatStore.Append(localOnly.ID, chats.Message{Role: "user", Content: "Private note", Scope: chats.ScopeLocal})
	mustOK(t, err)

	mixedMsg, err := chatStore.Create("Mixed Chat")
	mustOK(t, err)
	_, err = chatStore.Append(mixedMsg.ID, chats.Message{Role: "user", Content: "Public intro"})
	mustOK(t, err)
	_, err = chatStore.Append(mixedMsg.ID, chats.Message{Role: "user", Content: "Secret detail", Scope: chats.ScopeLocal})
	mustOK(t, err)

	mixedAtt, err := chatStore.Create("Mixed Attachment")
	mustOK(t, err)
	_, err = chatStore.Append(mixedAtt.ID, chats.Message{
		Role:        "user",
		Content:     "See file",
		Attachments: []chats.Attachment{{Name: "secret.csv", Scope: chats.ScopeLocal}},
	})
	mustOK(t, err)

	sharedChat, err := chatStore.Create("Quarterly Planning")
	mustOK(t, err)
	_, err = chatStore.Append(sharedChat.ID, chats.Message{Role: "user", Content: "Public summary"})
	mustOK(t, err)

	sharedImg, err := files.Add("board.png", sources.Uploaded, "Uploaded", strings.NewReader("png-bytes"))
	mustOK(t, err)
	localImg, err := files.AddScoped("private.png", sources.Uploaded, "Uploaded", strings.NewReader("png-bytes"), sources.ScopeLocal, localOnly.ID)
	mustOK(t, err)

	// Local-only and mixed-local chats must not leak chat ID or LastUsed onto shared sources.
	for _, cid := range []string{localOnly.ID, mixedMsg.ID, mixedAtt.ID} {
		recordCanvasUse(files, chatStore, cid, sharedImg.ID)
		assertSourceUnchanged(t, files, sharedImg)
	}

	// Missing chat or missing source fails closed without modifying shared source metadata.
	recordCanvasUse(files, chatStore, strings.Repeat("a", 32), sharedImg.ID)
	assertSourceUnchanged(t, files, sharedImg)
	recordCanvasUse(files, chatStore, sharedChat.ID, strings.Repeat("b", 32))
	assertSourceUnchanged(t, files, sharedImg)

	// A local-only chat may still record use on its own local source with a redacted title.
	recordCanvasUse(files, chatStore, localOnly.ID, localImg.ID)
	gotLocal, err := files.Get(localImg.ID)
	mustOK(t, err)
	if len(gotLocal.UsedIn) != 1 || gotLocal.UsedIn[0].Ref != localOnly.ID || gotLocal.UsedIn[0].Title != "Chat" {
		t.Fatalf("local source UsedIn = %+v; want single Chat entry for %s", gotLocal.UsedIn, localOnly.ID)
	}

	// A normal shared chat still records UsedIn with its safe title.
	recordCanvasUse(files, chatStore, sharedChat.ID, sharedImg.ID)
	gotShared, err := files.Get(sharedImg.ID)
	mustOK(t, err)
	if len(gotShared.UsedIn) != 1 || gotShared.UsedIn[0].Ref != sharedChat.ID || gotShared.UsedIn[0].Title != "Quarterly Planning" {
		t.Fatalf("shared source UsedIn = %+v; want Quarterly Planning for %s", gotShared.UsedIn, sharedChat.ID)
	}
}

func TestCanvasStoreUsedCallbackProtectsSharedSourceFromLocalChat(t *testing.T) {
	dir := t.TempDir()
	files, err := sources.Open(filepath.Join(dir, "sources"))
	mustOK(t, err)
	chatStore, err := chats.Open(filepath.Join(dir, "chats"))
	mustOK(t, err)
	sheets, err := canvas.Open(filepath.Join(dir, "canvas"), mediaCheck(files))
	mustOK(t, err)
	sheets.Used = func(chat, source string) { recordCanvasUse(files, chatStore, chat, source) }

	localChat, err := chatStore.Create("Confidential")
	mustOK(t, err)
	_, err = chatStore.Append(localChat.ID, chats.Message{Role: "user", Content: "Private", Scope: chats.ScopeLocal})
	mustOK(t, err)

	sharedImg, err := files.Add("diagram.png", sources.Uploaded, "Uploaded", strings.NewReader("png-bytes"))
	mustOK(t, err)

	_, err = sheets.Add(localChat.ID, canvas.You, canvas.Image, "Diagram", canvas.Content{Source: sharedImg.ID}, "")
	mustOK(t, err)
	assertSourceUnchanged(t, files, sharedImg)
}
