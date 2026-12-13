// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
)

func TestSafeUseChatTitleSuppressesLocalFirstMessage(t *testing.T) {
	dir := t.TempDir()
	st, err := chats.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	c, err := st.Create("")
	if err != nil {
		t.Fatal(err)
	}
	c, err = st.Append(c.ID,
		chats.Message{Role: "user", Content: "Confidential CobaltTitle-976 notes", Time: time.Now().UTC()},
		chats.Message{Role: "user", Content: "Shared follow-up", Time: time.Now().UTC()},
	)
	if err != nil {
		t.Fatal(err)
	}
	if got := safeUseChatTitle(c); got != c.Title {
		t.Fatalf("shared chat title = %q, want %q", got, c.Title)
	}
	if _, err := st.SetMessageScope(c.ID, 0, chats.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	c, err = st.Get(c.ID)
	if err != nil {
		t.Fatal(err)
	}
	if got := safeUseChatTitle(c); got != "Chat" {
		t.Fatalf("local-message-0 auto-title = %q, want %q", got, "Chat")
	}

	if _, err := st.Rename(c.ID, "Quarterly Planning"); err != nil {
		t.Fatal(err)
	}
	c, err = st.Get(c.ID)
	if err != nil {
		t.Fatal(err)
	}
	if got := safeUseChatTitle(c); got != "Quarterly Planning" {
		t.Fatalf("explicitly renamed chat with shared msg = %q, want %q", got, "Quarterly Planning")
	}

	if _, err := st.SetMessageScope(c.ID, 1, chats.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	c, err = st.Get(c.ID)
	if err != nil {
		t.Fatal(err)
	}
	if got := safeUseChatTitle(c); got != "Chat" {
		t.Fatalf("all-local chat title = %q, want %q", got, "Chat")
	}
}
