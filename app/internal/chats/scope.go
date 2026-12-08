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
