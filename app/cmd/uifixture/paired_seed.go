// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

// seedPairedProbe adds the two model-made artifacts that render desktop-only controls: a note page changed by a chat
// task (its "Undo" mark) and an answer with an auto-approved web search (its "Ask before searching" action). The
// paired-browser sweep needs both on screen; only the LAN pairing fixture carries them so other baselines stay put.
func seedPairedProbe(pages *notes.Store, store *chats.Store) error {
	by := notes.Actor{By: "model", Task: "paired-probe", Label: "Added a section"}
	if _, err := pages.CreateAs(by, "", "Paired model note", "# Paired model note\n\nWritten by the chat.\n"); err != nil {
		return err
	}
	chat, err := store.Create("Paired search probe")
	if err != nil {
		return err
	}
	now := time.Now().UTC()
	_, err = store.Append(chat.ID,
		chats.Message{Role: "user", Content: "Look this up.", Time: now},
		chats.Message{
			Role: "assistant", Content: "Here is what the search found.", Time: now.Add(time.Second),
			Ran: []chats.Ran{{Text: "Searched the web for tona", AutoApproved: true}},
		})
	return err
}
