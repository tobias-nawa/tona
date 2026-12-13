// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"errors"
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

const (
	maxPrivacyScanItems = 256
	maxPrivacyScanBytes = 4 << 20
	maxPrivacyItemBytes = 128 << 10
)

type localPrivacySearcher struct {
	syncer  *index.Syncer
	notes   *notes.Store
	docs    *documents.Store
	sources *sources.Store
	chats   *chats.Store
}

func (l localPrivacySearcher) SearchLocal(query string, limit int) ([]websearch.LocalHit, error) {
	hits, err := l.syncer.Search(query, index.Options{
		Kinds: []string{index.KindNote, index.KindDocument, index.KindSource},
		Limit: limit,
	})
	if err != nil {
		return nil, err
	}
	out := make([]websearch.LocalHit, len(hits))
	for i, h := range hits {
		text := h.Body
		if text == "" {
			text = h.Snippet
		}
		out[i] = websearch.LocalHit{Kind: h.Kind, Src: h.Src, Title: h.Title, Text: text, Snippet: h.Snippet}
	}
	return out, nil
}

func (l localPrivacySearcher) SearchChatLocal(chatID, query string, limit int) ([]websearch.LocalHit, error) {
	chatID = strings.TrimSpace(chatID)
	if limit <= 0 {
		limit = 50
	}
	tokens := extractPrivacyTokens(query)
	var out []websearch.LocalHit
	noteHits, err := l.localNoteHits(tokens, limit)
	if err != nil {
		return nil, err
	}
	out = append(out, noteHits...)
	docHits, err := l.localDocHits(chatID, tokens, limit)
	if err != nil {
		return nil, err
	}
	out = append(out, docHits...)
	srcHits, err := l.localSourceHits(chatID, tokens, limit)
	if err != nil {
		return nil, err
	}
	out = append(out, srcHits...)
	chatHits, err := l.localChatHits(chatID, tokens, limit)
	if err != nil {
		return nil, err
	}
	out = append(out, chatHits...)
	return out, nil
}

func (l localPrivacySearcher) localNoteHits(tokens []string, limit int) ([]websearch.LocalHit, error) {
	if l.notes == nil {
		return nil, nil
	}
	items, err := l.notes.LocalNoteTexts(maxPrivacyScanItems, maxPrivacyScanBytes)
	if err != nil {
		return nil, err
	}
	var out []websearch.LocalHit
	for _, item := range items {
		combined := item.Path + "\n" + item.Text
		if !matchesPrivacyTokens(combined, tokens) {
			continue
		}
		out = append(out, websearch.LocalHit{
			Kind:     index.KindNote,
			Src:      item.Path,
			Title:    "local note",
			Text:     combined,
			Redacted: true,
		})
		if len(out) >= limit {
			break
		}
	}
	return out, nil
}

func (l localPrivacySearcher) localDocHits(chatID string, tokens []string, limit int) ([]websearch.LocalHit, error) {
	if l.docs == nil {
		return nil, nil
	}
	items, err := l.docs.AllLocalTexts(chatID, maxPrivacyScanItems, maxPrivacyScanBytes)
	if err != nil {
		return nil, err
	}
	var out []websearch.LocalHit
	for _, item := range items {
		combined := item.Title + "\n" + item.Text
		if !matchesPrivacyTokens(combined, tokens) {
			continue
		}
		title, redacted := "local document", true
		if chatID != "" && item.ScopeOwner == chatID {
			title, redacted = item.Title, false
		}
		out = append(out, websearch.LocalHit{
			Kind:     index.KindDocument,
			Src:      item.DocID,
			Title:    title,
			Text:     combined,
			Redacted: redacted,
		})
		if len(out) >= limit {
			break
		}
	}
	return out, nil
}

func (l localPrivacySearcher) localSourceHits(chatID string, tokens []string, limit int) ([]websearch.LocalHit, error) {
	if l.sources == nil {
		return nil, nil
	}
	srcs, err := l.sources.List(sources.Filter{})
	if err != nil {
		return nil, err
	}
	ordered := prioritizeLocalSources(srcs, chatID)
	var out []websearch.LocalHit
	totalBytes := 0
	for i, src := range ordered {
		if i >= maxPrivacyScanItems || totalBytes >= maxPrivacyScanBytes || len(out) >= limit {
			break
		}
		txt, err := l.sources.PeekText(src.ID)
		if err != nil && !errors.Is(err, sources.ErrNotFound) {
			return nil, err
		}
		txt = clipPrivacyBytes(txt, min(maxPrivacyItemBytes, maxPrivacyScanBytes-totalBytes))
		totalBytes += len(txt)
		combined := src.Name + "\n" + txt
		if !matchesPrivacyTokens(combined, tokens) {
			continue
		}
		title, redacted := "local source", true
		if chatID != "" && src.ScopeOwner == chatID {
			title, redacted = src.Name, false
		}
		out = append(out, websearch.LocalHit{
			Kind:     index.KindSource,
			Src:      src.ID,
			Title:    title,
			Text:     combined,
			Redacted: redacted,
		})
	}
	return out, nil
}

func prioritizeLocalSources(srcs []sources.Source, chatID string) []sources.Source {
	var owned, other []sources.Source
	for _, src := range srcs {
		if !src.IsLocal() {
			continue
		}
		if chatID != "" && src.ScopeOwner == chatID {
			owned = append(owned, src)
		} else {
			other = append(other, src)
		}
	}
	return append(owned, other...)
}

func (l localPrivacySearcher) localChatHits(chatID string, tokens []string, limit int) ([]websearch.LocalHit, error) {
	if l.chats == nil || chatID == "" {
		return nil, nil
	}
	c, err := l.chats.Get(chatID)
	if errors.Is(err, chats.ErrNotFound) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []websearch.LocalHit
	totalBytes := 0
	for i, m := range c.Messages {
		if totalBytes >= maxPrivacyScanBytes || len(out) >= limit {
			break
		}
		text := localMessageText(m)
		if text == "" {
			continue
		}
		text = clipPrivacyBytes(text, min(maxPrivacyItemBytes, maxPrivacyScanBytes-totalBytes))
		totalBytes += len(text)
		if !matchesPrivacyTokens(text, tokens) {
			continue
		}
		out = append(out, websearch.LocalHit{
			Kind:     index.KindChat,
			Src:      fmt.Sprintf("%s#%d", chatID, i),
			Title:    "local chat message",
			Text:     text,
			Redacted: true,
		})
	}
	return out, nil
}

func localMessageText(m chats.Message) string {
	var parts []string
	if m.IsLocal() && strings.TrimSpace(m.Content) != "" {
		parts = append(parts, m.Content)
	}
	for _, att := range m.Attachments {
		if (m.IsLocal() || att.Scope == chats.ScopeLocal) && strings.TrimSpace(att.Name) != "" {
			parts = append(parts, att.Name)
		}
	}
	return strings.Join(parts, "\n")
}

func extractPrivacyTokens(query string) []string {
	raw := strings.FieldsFunc(query, func(r rune) bool {
		return unicode.IsSpace(r) || strings.ContainsRune(`"'()[]{}<>,;!?`, r)
	})
	var out []string
	seen := make(map[string]bool, len(raw))
	for _, t := range raw {
		t = strings.Trim(strings.ToLower(t), ".:/")
		if len(t) >= 3 && !seen[t] {
			seen[t] = true
			out = append(out, t)
		}
	}
	return out
}

func matchesPrivacyTokens(text string, tokens []string) bool {
	if len(tokens) == 0 {
		return true
	}
	lower := strings.ToLower(text)
	for _, tok := range tokens {
		if strings.Contains(lower, tok) {
			return true
		}
	}
	return false
}

func clipPrivacyBytes(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	n := maxBytes
	for n > 0 && !utf8.RuneStart(s[n]) {
		n--
	}
	return s[:n]
}
