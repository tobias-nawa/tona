// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"path/filepath"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

type docIndexSource struct{ s *documents.Store }

func (d docIndexSource) DocStamps() ([]index.DocStamp, error) {
	stamps, err := d.s.Stamps()
	if err != nil {
		return nil, err
	}
	out := make([]index.DocStamp, len(stamps))
	for i, st := range stamps {
		out[i] = index.DocStamp{ID: st.ID, Rev: st.Rev, Title: st.Title}
	}
	return out, nil
}

func (d docIndexSource) PageTexts(id string) ([]string, error) { return d.s.PageTexts(id) }
func (d docIndexSource) Gen() uint64                           { return d.s.Gen() }

type sourceIndexAdapter struct{ ix *index.Index }

func (a sourceIndexAdapter) Put(id, name, text string) error {
	return a.ix.Replace(index.Doc{
		Kind:   index.KindSource,
		Src:    id,
		Ver:    "live",
		Title:  name,
		Chunks: index.NoteChunks(text),
	})
}

func (a sourceIndexAdapter) Purge(id string) error {
	return a.ix.Remove(index.KindSource, id)
}

type scheduleDeadlineSink struct{ s *schedule.Store }

func (k scheduleDeadlineSink) SyncDocumentDeadline(docID, title, details string, dueDate time.Time) error {
	_, err := k.s.UpsertDocumentDeadline(schedule.DocumentDeadline{
		SourceRef: "doc:" + docID,
		Title:     title,
		Details:   details,
		DueAt:     dueDate,
	})
	return err
}

func (k scheduleDeadlineSink) RemoveDocumentDeadline(docID string) error {
	return k.s.DeleteDocumentDeadline("doc:" + docID)
}

type docTextSearcher struct{ s *index.Syncer }

func (d docTextSearcher) SearchDocuments(query string, limit int) ([]documents.TextHit, error) {
	hits, err := d.s.Search(query, index.Options{Kinds: []string{index.KindDocument}, Limit: limit})
	if err != nil {
		return nil, err
	}
	out := make([]documents.TextHit, len(hits))
	for i, h := range hits {
		out[i] = documents.TextHit{DocID: h.Src, Title: h.Title, Page: h.Page, Snippet: h.Snippet}
	}
	return out, nil
}

func openWebSearch(dataDir string, st appStores, syncer *index.Syncer) (*websearch.Service, error) {
	settings, err := websearch.OpenSettings(filepath.Join(dataDir, "web-search.json"))
	if err != nil {
		return nil, err
	}
	searcher := localPrivacySearcher{
		syncer:  syncer,
		notes:   st.notes,
		docs:    st.docs,
		sources: st.sources,
		chats:   st.chats,
	}
	return &websearch.Service{
		Provider:  &websearch.DDGProvider{},
		Fetcher:   &websearch.HTTPFetcher{},
		Guard:     &websearch.PrivacyGuard{Local: searcher, ChatLocal: searcher},
		Approvals: &websearch.Approvals{},
		Settings:  settings,
		Sources:   st.sources,
		ChatTitle: func(id string) string {
			if c, err := st.chats.Get(id); err == nil {
				return safeUseChatTitle(c)
			}
			return "Chat"
		},
	}, nil
}

func safeUseChatTitle(c chats.Chat) string {
	if len(c.Messages) > 0 && !c.HasSharedMessage() {
		return "Chat"
	}
	if t := strings.TrimSpace(c.SafeTitle()); t != "" && !strings.EqualFold(t, chats.DefaultTitle) {
		return t
	}
	return "Chat"
}
