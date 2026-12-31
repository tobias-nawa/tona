// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"errors"
	"fmt"
	"log"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

// forgetStoredChat asks the engine to delete what it stored for a chat that was just deleted: the prompt cache files
// and conversations in memory, Lookback's summaries and decision lists, and the project notes taken from the chat
// (#1644). When the engine is off or fails, the wish is kept and sent later. It returns a plain sentence for the user
// when there is something to say, else "".
func (s *api) forgetStoredChat(ctx context.Context, chatID string) string {
	q := s.cfg.ForgetQueue
	if q == nil {
		return ""
	}
	session := engine.ChatSessionName(chatID)
	if s.cfg.Engine == nil {
		return keepForgetWish(q, session, nil)
	}
	res, err := s.cfg.Engine.Forget(ctx, session, false)
	switch {
	case err == nil:
		return keptNotesNotice(res.MemoryKept)
	case errors.Is(err, engine.ErrForgetUnsupported):
		return "The chat is deleted. This version of the engine cannot delete what it stored for the chat; update Tona."
	}
	return keepForgetWish(q, session, err)
}

func keepForgetWish(q *engine.ForgetQueue, session string, cause error) string {
	if err := q.Add(session); err != nil {
		log.Printf("forget queue: %v", err)
		return "The chat is deleted, but Tona could not note that the engine still has to delete what it stored for it."
	}
	if cause == nil || errors.Is(cause, engine.ErrNotRunning) || errors.Is(cause, engine.ErrBusy) {
		return "The chat is deleted. Tona deletes what the engine stored for it as soon as the engine runs."
	}
	var he *engine.HTTPError
	if errors.As(cause, &he) && he.Loading() {
		return "The chat is deleted. The engine is still loading; Tona deletes what it stored for the chat when it is ready."
	}
	log.Printf("forget chat: %v", cause)
	return "The chat is deleted, but the engine could not delete what it stored for it. Tona tries again."
}

func keptNotesNotice(kept int) string {
	switch kept {
	case 0:
		return ""
	case 1:
		return "The chat is deleted. 1 note you asked Tona to remember stays in the project memory."
	}
	return fmt.Sprintf("The chat is deleted. %d notes you asked Tona to remember stay in the project memory.", kept)
}
