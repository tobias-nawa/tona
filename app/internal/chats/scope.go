// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package chats

import "strings"

// Scope values for per-message and per-attachment isolation (#606).
const (
	ScopeShared = "shared"
	ScopeLocal  = "local"
)

// NormalizeScope validates and normalizes a scope string ("shared" default or "local").
func NormalizeScope(raw string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", ScopeShared:
		return ScopeShared, nil
	case ScopeLocal:
		return ScopeLocal, nil
	default:
		return "", ErrInvalid
	}
}

// IsLocal reports whether a message is isolated to this chat only.
func (m Message) IsLocal() bool { return m.Scope == ScopeLocal }

// EffectiveScope returns "local" or "shared" for a message.
func (m Message) EffectiveScope() string {
	if m.Scope == ScopeLocal {
		return ScopeLocal
	}
	return ScopeShared
}

// HasSharedMessage reports whether the chat contains at least one non-local, non-compaction message.
func (c Chat) HasSharedMessage() bool {
	for _, m := range c.Messages {
		if !m.IsLocal() && m.Role != RoleCompact {
			return true
		}
	}
	return false
}

// IsAllLocal reports whether a non-empty chat contains only local-scope (or compaction) messages.
func IsAllLocal(c Chat) bool {
	return len(c.Messages) > 0 && !c.HasSharedMessage()
}

// HasLocalContent reports whether the chat contains any local-scope message or attachment.
func (c Chat) HasLocalContent() bool {
	for _, m := range c.Messages {
		if m.IsLocal() {
			return true
		}
		for _, att := range m.Attachments {
			if att.Scope == ScopeLocal {
				return true
			}
		}
	}
	return false
}

// SafeTitle returns the chat title unless it was auto-derived from a local-only first message,
// in which case it returns "".
func (c Chat) SafeTitle() string {
	if len(c.Messages) == 0 || !c.Messages[0].IsLocal() {
		return c.Title
	}
	auto := TitleFrom(c.Messages[0].Content)
	if c.Title == auto {
		return ""
	}
	if cleaned, err := CleanTitle(auto); err == nil && c.Title == cleaned {
		return ""
	}
	return c.Title
}

// SetMessageScope updates the scope ("shared" or "local") of one message by zero-based index.
func (s *Store) SetMessageScope(id string, index int, scope string) (Message, error) {
	norm, err := NormalizeScope(scope)
	if err != nil {
		return Message{}, err
	}
	var updated Message
	_, err = s.update(id, func(c *Chat) error {
		if index < 0 || index >= len(c.Messages) {
			return ErrNotFound
		}
		if norm == ScopeLocal {
			c.Messages[index].Scope = ScopeLocal
		} else {
			c.Messages[index].Scope = ""
		}
		updated = c.Messages[index]
		updated.Scope = norm
		return nil
	})
	return updated, err
}

// SetAttachmentScope updates the scope ("shared" or "local") of one attachment on a message.
func (s *Store) SetAttachmentScope(id string, msgIndex, attIndex int, scope string) (Attachment, error) {
	norm, err := NormalizeScope(scope)
	if err != nil {
		return Attachment{}, err
	}
	var updated Attachment
	_, err = s.update(id, func(c *Chat) error {
		if msgIndex < 0 || msgIndex >= len(c.Messages) {
			return ErrNotFound
		}
		atts := c.Messages[msgIndex].Attachments
		if attIndex < 0 || attIndex >= len(atts) {
			return ErrNotFound
		}
		if norm == ScopeLocal {
			atts[attIndex].Scope = ScopeLocal
		} else {
			atts[attIndex].Scope = ""
		}
		updated = atts[attIndex]
		updated.Scope = norm
		return nil
	})
	return updated, err
}
