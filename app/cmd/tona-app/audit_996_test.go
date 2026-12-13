// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func assertSourceUsedBy(t *testing.T, files *sources.Store, srcID string, wantChats []string) {
	t.Helper()
	got, err := files.Get(srcID)
	mustOK(t, err)
	if len(got.UsedIn) != len(wantChats) {
		t.Fatalf("source %s UsedIn = %+v; want chats %v", srcID, got.UsedIn, wantChats)
	}
	for i, want := range wantChats {
		if got.UsedIn[i].Ref != want {
			t.Fatalf("source %s UsedIn[%d].Ref = %q; want %q", srcID, i, got.UsedIn[i].Ref, want)
		}
	}
}

func TestRecordCanvasUseSkipsRestrictedLocalSource(t *testing.T) {
	dir := t.TempDir()
	files, err := sources.Open(filepath.Join(dir, "sources"))
	mustOK(t, err)
	chatStore, err := chats.Open(filepath.Join(dir, "chats"))
	mustOK(t, err)

	chatA, err := chatStore.Create("Owner Chat")
	mustOK(t, err)
	chatB, err := chatStore.Create("Other Chat")
	mustOK(t, err)

	localSrc, err := files.Add("private.csv", sources.Uploaded, "Uploaded", strings.NewReader("a,b\n1,2\n"))
	mustOK(t, err)
	localSrc, err = files.SetScope(localSrc.ID, sources.ScopeLocal, chatA.ID)
	mustOK(t, err)
	sharedSrc, err := files.Add("shared.csv", sources.Uploaded, "Uploaded", strings.NewReader("a,b\n3,4\n"))
	mustOK(t, err)

	// Cross-chat use must not be recorded on a local source.
	recordCanvasUse(files, chatStore, chatB.ID, localSrc.ID)
	assertSourceUsedBy(t, files, localSrc.ID, nil)

	// Owner chat use is recorded on its own local source.
	recordCanvasUse(files, chatStore, chatA.ID, localSrc.ID)
	assertSourceUsedBy(t, files, localSrc.ID, []string{chatA.ID})

	// Shared source records use from any chat.
	recordCanvasUse(files, chatStore, chatB.ID, sharedSrc.ID)
	assertSourceUsedBy(t, files, sharedSrc.ID, []string{chatB.ID})
}
