// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package chats

import "strings"

// RoleCompact marks a persisted summary boundary inside Chat.Messages. Messages before the latest compact boundary
// stay readable in the timeline and search index, while LLM prompts start from the summary plus later turns.
const RoleCompact = "compact"

// Window holds the active prompt slice of a chat after the latest compact boundary.
type Window struct {
	Summary      string
	StartIndex   int
	Messages     []Message
	CompactIndex int // index of the latest compact entry, or -1 if none
}

// ActiveWindow returns the latest compact summary (if any) and the non-compact turns after it.
func ActiveWindow(c Chat) Window {
	lastCompact := -1
	for i := len(c.Messages) - 1; i >= 0; i-- {
		if c.Messages[i].Role == RoleCompact {
			lastCompact = i
			break
		}
	}
	start := lastCompact + 1
	summary := ""
	if lastCompact >= 0 {
		summary = strings.TrimSpace(c.Messages[lastCompact].Content)
	}
	active := make([]Message, 0, len(c.Messages)-start)
	for _, m := range c.Messages[start:] {
		if m.Role == "user" || m.Role == "assistant" {
			active = append(active, m)
		}
	}
	return Window{Summary: summary, StartIndex: start, Messages: active, CompactIndex: lastCompact}
}

// InsertCompact persists a summary boundary at index `at` (between 1 and len(Messages)).
func (s *Store) InsertCompact(id string, at int, summary string, compactedCount int) (Chat, error) {
	summary = strings.TrimSpace(summary)
	if summary == "" || compactedCount < 1 {
		return Chat{}, ErrInvalid
	}
	if len(summary) > MaxContent {
		return Chat{}, ErrTooLarge
	}
	return s.update(id, func(c *Chat) error {
		if at < 1 || at > len(c.Messages) {
			return ErrInvalid
		}
		scope := ""
		for _, m := range c.Messages[:at] {
			if m.IsLocal() {
				scope = ScopeLocal
				break
			}
		}
		entry := Message{
			Role:           RoleCompact,
			Content:        summary,
			CompactedCount: compactedCount,
			Scope:          scope,
			Time:           s.now(),
		}
		out := make([]Message, 0, len(c.Messages)+1)
		out = append(out, c.Messages[:at]...)
		out = append(out, entry)
		out = append(out, c.Messages[at:]...)
		c.Messages = out
		return nil
	})
}

// DropLast removes the last message when it matches role (used to roll back an unsent user turn on context overflow).
func (s *Store) DropLast(id, role string) error {
	_, err := s.update(id, func(c *Chat) error {
		if len(c.Messages) == 0 || c.Messages[len(c.Messages)-1].Role != role {
			return nil
		}
		c.Messages = c.Messages[:len(c.Messages)-1]
		return nil
	})
	return err
}
