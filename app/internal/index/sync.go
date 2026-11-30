package index

import (
	"context"
	"errors"
	"log"
	"os"
	"sync"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/notes"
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

// Syncer keeps the index equal to the notes and chats: at start (which also removes what was deleted while the app
// did not run), after every change that went through a store, and on a timer for changes made outside the app. A
// search waits for the first pass and refreshes first when a store reports a change, so the answer is never older
// than the last save or delete.
type Syncer struct {
	Index *Index
	Notes NoteSource
	Chats ChatSource // may be nil

	mu       sync.Mutex // one pass at a time
	noteGen  uint64
	chatGen  uint64
	ready    chan struct{}
	readyOne sync.Once
}

// NewSyncer returns a syncer; call Run (or Sync) before the first Search.
func NewSyncer(ix *Index, n NoteSource, c ChatSource) *Syncer {
	return &Syncer{Index: ix, Notes: n, Chats: c, ready: make(chan struct{})}
}

// Run does the first pass, then one every interval, until ctx ends.
func (s *Syncer) Run(ctx context.Context, interval time.Duration) {
	if err := s.Sync(); err != nil {
		log.Printf("search index: %v", err)
	}
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			if err := s.Sync(); err != nil {
				log.Printf("search index: %v", err)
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
		if err := s.sync(false); err != nil {
			return nil, err
		}
	}
	return s.Index.Search(query, opt)
}

func (s *Syncer) stale() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.Notes.Gen() != s.noteGen || (s.Chats != nil && s.Chats.Gen() != s.chatGen)
}

// Sync makes the index equal to the stores and purges (the timer pass). A search starts the same pass without the purge.
func (s *Syncer) Sync() error { return s.sync(true) }

func (s *Syncer) sync(idle bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	// the generation is read before the stores are, so a change during the pass makes the next search run another
	ng := s.Notes.Gen()
	var cg uint64
	if s.Chats != nil {
		cg = s.Chats.Gen()
	}
	defer s.readyOne.Do(func() { close(s.ready) })
	err := s.syncNotes()
	if s.Chats != nil {
		err = errors.Join(err, s.syncChats())
	}
	// The merge of the FTS segments (a few hundred milliseconds) waits for the timer pass: a search after a save does
	// not pay it. A delete purges at once (Index.Remove); the old text of an edit is not findable meanwhile.
	if idle && s.Index.Dirty() {
		err = errors.Join(err, s.Index.Purge())
	}
	if err == nil {
		s.noteGen, s.chatGen = ng, cg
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
		errs = append(errs, s.Index.Replace(Doc{Kind: KindNote, Src: st.Path, Ver: st.Rev, Title: st.Path, Chunks: NoteChunks(text)}))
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
		roles, texts := make([]string, len(c.Messages)), make([]string, len(c.Messages))
		for i, m := range c.Messages {
			roles[i], texts[i] = m.Role, m.Content
		}
		errs = append(errs, s.Index.Replace(Doc{Kind: KindChat, Src: st.ID, Ver: st.Rev, Title: st.Title, Chunks: ChatChunks(roles, texts)}))
	}
	return errors.Join(append(errs, s.drop(KindChat, have))...)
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
