// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

type localPrivacySearcher struct {
	syncer  *index.Syncer
	docs    *documents.Store
	sources *sources.Store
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

func (l localPrivacySearcher) SearchChatLocal(chatID, _ string, limit int) ([]websearch.LocalHit, error) {
	if chatID == "" {
		return nil, nil
	}
	var out []websearch.LocalHit
	if l.docs != nil {
		hits, err := l.docs.OwnedLocalTexts(chatID, limit)
		if err != nil {
			return nil, err
		}
		for _, h := range hits {
			out = append(out, websearch.LocalHit{
				Kind:    index.KindDocument,
				Src:     h.DocID,
				Title:   h.Title,
				Text:    h.Snippet,
				Snippet: h.Snippet,
			})
		}
	}
	if l.sources != nil {
		srcs, err := l.sources.List(sources.Filter{VisibleTo: chatID})
		if err != nil {
			return nil, err
		}
		for _, src := range srcs {
			if !src.IsLocal() || src.ScopeOwner != chatID {
				continue
			}
			txt, _ := l.sources.PeekText(src.ID)
			out = append(out, websearch.LocalHit{
				Kind:    index.KindSource,
				Src:     src.ID,
				Title:   src.Name,
				Text:    txt,
				Snippet: txt,
			})
		}
	}
	return out, nil
}
