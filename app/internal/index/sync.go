// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package index

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"sync"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

// NoteSource is the part of the notes store the index reads.
type NoteSource interface {
	Stamps() ([]notes.Stamp, error)
	Text(path string) (string, error)
	Gen() uint64
}

// ChatSource is the part of the chat store the index reads.
type ChatSource interface {
	Stamps() []chats.Stamp
	Get(id string) (chats.Chat, error)
	Gen() uint64
}

// DocStamp identifies one document and its current revision for index synchronization.
type DocStamp struct {
	ID    string
	Rev   string
	Title string
}

// DocSource is the part of the documents store the index reads (#279).
type DocSource interface {
	DocStamps() ([]DocStamp, error)
	PageTexts(id string) ([]string, error)
	Gen() uint64
}

// SourceSource is the part of the sources store the index reads (#941).
type SourceSource interface {
	List(f sources.Filter) ([]sources.Source, error)
	PeekText(id string) (string, error)
	Gen() uint64
}

// TodoEntry is one todo as the index reads it: Ver changes whenever the todo does.
type TodoEntry struct {
	ID, Ver, Title, Text string
}

// TodoSource is the part of the todos store the index reads. Gen changes whenever a todo is added, edited or removed.
type TodoSource interface {
	IndexTodos() ([]TodoEntry, error)
	Gen() uint64
}

// Syncer keeps the index equal to the notes, chats, documents, sources, and todos: at start (which also removes what was
// deleted while the app did not run), after every change that went through a store, and on a timer for changes made
// outside the app. A search waits for the first pass and refreshes first when a store reports a change, so the answer
// is never older than the last save or delete.
type Syncer struct {
	Index   *Index
	Notes   NoteSource
	Chats   ChatSource   // may be nil
	Docs    DocSource    // may be nil
	Sources SourceSource // may be nil
	Todos   TodoSource   // may be nil

	mu        sync.Mutex // one pass at a time
	noteGen   uint64
	chatGen   uint64
	docGen    uint64
	sourceGen uint64
	todoGen   uint64
	ready     chan struct{}
	readyOne  sync.Once
}

// NewSyncer returns a syncer; call Run (or Sync) before the first Search.
func NewSyncer(ix *Index, n NoteSource, c ChatSource) *Syncer {
	return &Syncer{Index: ix, Notes: n, Chats: c, ready: make(chan struct{})}
}

// SetDocuments attaches a documents store to the syncer so documents share the same search index (#279).
func (s *Syncer) SetDocuments(d DocSource) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.Docs = d
}

// SetSources attaches a sources store to the syncer so shared sources are reconciled in the search index (#941).
func (s *Syncer) SetSources(src SourceSource) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.Sources = src
}

// SetTodos attaches a todos store to the syncer so the todos of the Todos view are found by the search.
func (s *Syncer) SetTodos(t TodoSource) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.Todos = t
}

const externalEditResyncEvery = 5 * time.Minute

// Run does the first pass, then refreshes on interval only when a store's Gen() advanced
// (with a slower periodic fallback to pick up external edits on disk).
func (s *Syncer) Run(ctx context.Context, interval time.Duration) {
	if err := s.Sync(); err != nil {
		log.Printf("search index: %v", err)
	}
	lastSync := time.Now()
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			if !s.stale() && time.Since(lastSync) < externalEditResyncEvery {
				continue
			}
			if err := s.Sync(); err != nil {
				log.Printf("search index: %v", err)
			} else {
				lastSync = time.Now()
			}
		}
	}
}

// Search refreshes when a store changed, then asks the index.
func (s *Syncer) Search(query string, opt Options) ([]Hit, error) {
	if s.ready != nil {
		select {
		case <-s.ready:
		case <-time.After(30 * time.Second):
			return nil, errors.New("the search index is still being built")
		}
	}
	if s.stale() {
		if err := s.Sync(); err != nil {
			return nil, err
		}
	}
	return s.Index.Search(query, opt)
}

func (s *Syncer) stale() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.Notes.Gen() != s.noteGen ||
		(s.Chats != nil && s.Chats.Gen() != s.chatGen) ||
		(s.Docs != nil && s.Docs.Gen() != s.docGen) ||
		(s.Sources != nil && s.Sources.Gen() != s.sourceGen) ||
		(s.Todos != nil && s.Todos.Gen() != s.todoGen)
}

// Sync makes the index equal to the stores. Purging of replaced text runs in the background (Index.Replace).
func (s *Syncer) Sync() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	// the generation is read before the stores are, so a change during the pass makes the next search run another
	ng := s.Notes.Gen()
	var cg, dg, sg, tg uint64
	if s.Chats != nil {
		cg = s.Chats.Gen()
	}
	if s.Docs != nil {
		dg = s.Docs.Gen()
	}
	if s.Sources != nil {
		sg = s.Sources.Gen()
	}
	if s.Todos != nil {
		tg = s.Todos.Gen()
	}
	defer s.readyOne.Do(func() { close(s.ready) })
	err := s.syncNotes()
	if s.Chats != nil {
		err = errors.Join(err, s.syncChats())
	}
	if s.Docs != nil {
		err = errors.Join(err, s.syncDocuments())
	}
	if s.Sources != nil {
		err = errors.Join(err, s.syncSources())
	}
	if s.Todos != nil {
		err = errors.Join(err, s.syncTodos())
	}
	s.Index.Settle()
	if err == nil {
		s.noteGen, s.chatGen, s.docGen, s.sourceGen, s.todoGen = ng, cg, dg, sg, tg
	}
	return err
}

func (s *Syncer) syncNotes() error {
	stamps, err := s.Notes.Stamps()
	if err != nil {
		return err
	}
	have, err := s.Index.Versions(KindNote)
	if err != nil {
		return err
	}
	var errs []error
	for _, st := range stamps {
		old, ok := have[st.Path]
		delete(have, st.Path)
		if ok && old == st.Rev {
			continue
		}
		text, err := s.Notes.Text(st.Path)
		if err != nil {
			if !errors.Is(err, os.ErrNotExist) && !errors.Is(err, notes.ErrNotFound) {
				errs = append(errs, err)
			}
			continue
		}
		errs = append(errs, s.Index.replace(Doc{Kind: KindNote, Src: st.Path, Ver: st.Rev, Title: st.Path, Chunks: NoteChunks(text)}, false))
	}
	return errors.Join(append(errs, s.drop(KindNote, have))...)
}

func (s *Syncer) syncChats() error {
	stamps := s.Chats.Stamps()
	have, err := s.Index.Versions(KindChat)
	if err != nil {
		return err
	}
	var errs []error
	for _, st := range stamps {
		old, ok := have[st.ID]
		delete(have, st.ID)
		if ok && old == st.Rev {
			continue
		}
		c, err := s.Chats.Get(st.ID)
		if err != nil {
			if !errors.Is(err, chats.ErrNotFound) {
				errs = append(errs, err)
			}
			continue
		}
		roles := make([]string, 0, len(c.Messages))
		texts := make([]string, 0, len(c.Messages))
		for _, m := range c.Messages {
			if m.IsLocal() || m.Role == chats.RoleCompact {
				continue
			}
			roles = append(roles, m.Role)
			texts = append(texts, m.Content)
		}
		if len(roles) == 0 && len(c.Messages) > 0 {
			if ok {
				have[st.ID] = old
			}
			continue
		}
		title := indexedChatTitle(st.Title, c.Messages)
		errs = append(errs, s.Index.replace(Doc{Kind: KindChat, Src: st.ID, Ver: st.Rev, Title: title, Chunks: ChatChunks(roles, texts)}, false))
	}
	return errors.Join(append(errs, s.drop(KindChat, have))...)
}

// indexedChatTitle suppresses an auto-generated chat title derived from a local-only first message.
func indexedChatTitle(title string, msgs []chats.Message) string {
	if len(msgs) == 0 || !msgs[0].IsLocal() {
		return title
	}
	auto := chats.TitleFrom(msgs[0].Content)
	if title == auto {
		return ""
	}
	if cleaned, err := chats.CleanTitle(auto); err == nil && title == cleaned {
		return ""
	}
	return title
}

func (s *Syncer) syncDocuments() error {
	stamps, err := s.Docs.DocStamps()
	if err != nil {
		return err
	}
	have, err := s.Index.Versions(KindDocument)
	if err != nil {
		return err
	}
	var errs []error
	for _, st := range stamps {
		old, ok := have[st.ID]
		delete(have, st.ID)
		if ok && old == st.Rev {
			continue
		}
		pages, err := s.Docs.PageTexts(st.ID)
		if err != nil {
			errs = append(errs, err)
			continue
		}
		errs = append(errs, s.Index.replace(Doc{
			Kind:   KindDocument,
			Src:    st.ID,
			Ver:    st.Rev,
			Title:  st.Title,
			Chunks: PageChunks(pages),
		}, false))
	}
	return errors.Join(append(errs, s.drop(KindDocument, have))...)
}

func sourceStampVer(src sources.Source) string {
	return fmt.Sprintf("%s:%d:%d", src.Name, src.Size, src.Added.UnixNano())
}

func (s *Syncer) syncSources() error {
	srcs, err := s.Sources.List(sources.Filter{SharedOnly: true})
	if err != nil {
		return err
	}
	have, err := s.Index.Versions(KindSource)
	if err != nil {
		return err
	}
	var errs []error
	for _, src := range srcs {
		if !src.HasText || src.IsLocal() {
			continue
		}
		ver := sourceStampVer(src)
		old, ok := have[src.ID]
		delete(have, src.ID)
		if ok && old == ver {
			continue
		}
		text, err := s.Sources.PeekText(src.ID)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) || errors.Is(err, sources.ErrNotFound) {
				if ok {
					have[src.ID] = old
				}
				continue
			}
			errs = append(errs, err)
			continue
		}
		errs = append(errs, s.Index.replace(Doc{
			Kind:   KindSource,
			Src:    src.ID,
			Ver:    ver,
			Title:  src.Name,
			Chunks: NoteChunks(text),
		}, false))
	}
	return errors.Join(append(errs, s.drop(KindSource, have))...)
}

func (s *Syncer) syncTodos() error {
	entries, err := s.Todos.IndexTodos()
	if err != nil {
		return err
	}
	have, err := s.Index.Versions(KindTodo)
	if err != nil {
		return err
	}
	var errs []error
	for _, e := range entries {
		old, ok := have[e.ID]
		delete(have, e.ID)
		if ok && old == e.Ver {
			continue
		}
		errs = append(errs, s.Index.replace(Doc{Kind: KindTodo, Src: e.ID, Ver: e.Ver, Title: e.Title, Chunks: NoteChunks(e.Text)}, false))
	}
	return errors.Join(append(errs, s.drop(KindTodo, have))...)
}

// drop removes the sources the store no longer has.
func (s *Syncer) drop(kind string, gone map[string]string) error {
	srcs := make([]string, 0, len(gone))
	for src := range gone {
		srcs = append(srcs, src)
	}
	return s.Index.Remove(kind, srcs...)
}

// FindNotes serves search_notes of the notes chat: pages only, best first.
func (s *Syncer) FindNotes(query string, limit int) ([]notes.Hit, error) {
	hits, err := s.Search(query, Options{Kinds: []string{KindNote}, Limit: limit})
	if errors.Is(err, ErrInvalid) {
		return nil, notes.ErrInvalid
	}
	out := make([]notes.Hit, 0, len(hits))
	for _, h := range hits {
		out = append(out, notes.Hit{Path: h.Src, Snippet: h.Snippet})
	}
	return out, err
}
