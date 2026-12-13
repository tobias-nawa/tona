// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package knowledge

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"path/filepath"
	"sort"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

const metaBlockedHash = "blocked_hash"

func (s *Syncer) invalidateScopeLocked() {
	s.synced = false
	_ = s.Store.DeleteMeta(metaBlockedHash)
}

func (s *Syncer) collectBlockedLocked() map[string]bool {
	blocked := map[string]bool{}
	add := func(v string) {
		v = strings.ToLower(strings.TrimSpace(strings.ReplaceAll(v, "\\", "/")))
		if v != "" {
			blocked[v] = true
			blocked[strings.ToLower(filepath.Base(v))] = true
		}
	}
	if s.Notes != nil {
		for _, p := range s.Notes.LocalPaths() {
			add(p)
			add(p + ".md")
		}
	}
	if s.Docs != nil {
		for _, ref := range s.Docs.LocalIdentifiers() {
			add(ref)
		}
	}
	if s.Sources != nil {
		for _, ref := range s.Sources.LocalNames() {
			add(ref)
		}
	}
	if s.Chats != nil {
		for _, m := range s.Chats.List() {
			c, err := s.Chats.Get(m.ID)
			if err != nil {
				continue
			}
			if !c.HasSharedMessage() || strings.TrimSpace(safeChatTitle(c)) == "" {
				add(c.ID)
			}
		}
	}
	return blocked
}

func blockedHash(blocked map[string]bool) string {
	keys := make([]string, 0, len(blocked))
	for k := range blocked {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	h := sha256.New()
	for _, k := range keys {
		_, _ = h.Write([]byte(k))
		_, _ = h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil))
}

func hashString(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

func (s *Syncer) resolveUsedInChat(chatID string) (string, bool) {
	if s.Chats == nil {
		return "", false
	}
	c, err := s.Chats.Get(chatID)
	if err != nil || !c.HasSharedMessage() {
		return "", false
	}
	title := strings.TrimSpace(safeChatTitle(c))
	if title == "" || strings.EqualFold(title, chats.DefaultTitle) || strings.EqualFold(title, "Chat") {
		return "", false
	}
	return title, true
}

func (s *Syncer) resolveUsedInNote(notePath string) (string, bool) {
	if s.Notes == nil {
		return "", false
	}
	segs, err := notes.ParsePage(strings.TrimSpace(notePath))
	if err != nil {
		return "", false
	}
	norm := strings.Join(segs, "/")
	if s.Notes.IsLocal(norm) {
		return "", false
	}
	if _, err := s.Notes.ReadSharedText(norm); err != nil {
		return "", false
	}
	title := strings.TrimSpace(segs[len(segs)-1])
	if title == "" {
		return "", false
	}
	return title, true
}

func (s *Syncer) sourceUseResolvers() sourceUseResolvers {
	var r sourceUseResolvers
	if s.Chats != nil {
		r.chat = s.resolveUsedInChat
	}
	if s.Notes != nil {
		r.note = s.resolveUsedInNote
	}
	return r
}

func (s *Syncer) sourceRevLocked(src sources.Source) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%s\x00%d\x00%t\x00%d", src.Name, src.Size, src.HasText, len(src.UsedIn))
	for _, u := range src.UsedIn {
		b.WriteByte('\x00')
		b.WriteString(u.Kind)
		b.WriteByte('\x00')
		b.WriteString(u.Ref)
		b.WriteByte('\x00')
		switch {
		case u.Kind == "chat" && s.Chats != nil:
			if live, ok := s.resolveUsedInChat(u.Ref); ok {
				b.WriteString(live)
			} else {
				b.WriteString("<suppressed>")
			}
		case u.Kind == "note" && s.Notes != nil:
			if live, ok := s.resolveUsedInNote(u.Ref); ok {
				b.WriteString(live)
			} else {
				b.WriteString("<suppressed>")
			}
		default:
			b.WriteString(u.Title)
		}
	}
	return hashString(b.String())
}
