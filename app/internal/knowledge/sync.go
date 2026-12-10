// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package knowledge

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

// Syncer keeps knowledge.db synchronized with shared notes, documents, chats, and sources
// while strictly excluding all scope == "local" items and descendants.
type Syncer struct {
	Store   *Store
	Notes   *notes.Store
	Docs    *documents.Store
	Chats   *chats.Store
	Sources *sources.Store

	mu        sync.Mutex
	synced    bool
	noteGen   uint64
	docGen    uint64
	chatGen   uint64
	sourceGen uint64
}

// NewSyncer creates a knowledge syncer bound to the given persistent Store and optional workspace stores.
func NewSyncer(store *Store, n *notes.Store, d *documents.Store, c *chats.Store, src *sources.Store) *Syncer {
	return &Syncer{Store: store, Notes: n, Docs: d, Chats: c, Sources: src}
}

const externalSyncFallback = 5 * time.Minute

// Run performs an initial sync pass and then refreshes on interval only when workspace stores are stale
// (with a slower periodic fallback to catch external file edits).
func (s *Syncer) Run(ctx context.Context, interval time.Duration) {
	if _, err := s.Sync(ctx); err != nil {
		log.Printf("knowledge sync: %v", err)
	}
	if interval <= 0 {
		return
	}
	lastSync := time.Now()
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			if !s.stale() && time.Since(lastSync) < externalSyncFallback {
				continue
			}
			if _, err := s.Sync(ctx); err != nil {
				log.Printf("knowledge sync: %v", err)
			} else {
				lastSync = time.Now()
			}
		}
	}
}

// EnsureSynced runs an incremental sync if any workspace store changed since the last pass.
func (s *Syncer) EnsureSynced(ctx context.Context) error {
	if !s.stale() {
		return nil
	}
	_, err := s.Sync(ctx)
	return err
}

func (s *Syncer) stale() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.synced {
		return true
	}
	return (s.Notes != nil && s.Notes.Gen() != s.noteGen) ||
		(s.Docs != nil && s.Docs.Gen() != s.docGen) ||
		(s.Chats != nil && s.Chats.Gen() != s.chatGen) ||
		(s.Sources != nil && s.Sources.Gen() != s.sourceGen)
}

// Sync incrementally updates knowledge.db from all shared workspace stores and purges deleted or local-scoped items.
func (s *Syncer) Sync(ctx context.Context) (SyncStats, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.syncLocked(ctx)
}

// Rebuild resets knowledge.db, preserves user pins, and re-indexes every shared workspace item.
func (s *Syncer) Rebuild(ctx context.Context) (SyncStats, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	pinned, _ := s.Store.PinnedSlugs()
	if err := s.Store.Reset(); err != nil {
		return SyncStats{}, err
	}
	s.synced = false
	stats, err := s.syncLocked(ctx)
	_ = s.Store.SetPinnedBySlugs(pinned)
	return stats, err
}

// Reset wipes knowledge.db and optionally rebuilds it from shared workspace items.
func (s *Syncer) Reset(ctx context.Context, rebuild bool) (SyncStats, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.Store.Reset(); err != nil {
		return SyncStats{}, err
	}
	if !rebuild {
		s.recordGensLocked()
		s.synced = true
		return SyncStats{}, nil
	}
	s.synced = false
	return s.syncLocked(ctx)
}

// PurgeNote immediately removes a note (and any descendants) from knowledge.db when deleted or marked scope=local.
func (s *Syncer) PurgeNote(notePath string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.Store.PurgeSourceID(notePath, SourceNote, SourceAudio); err != nil {
		return err
	}
	have, err := s.Store.Watermarks(SourceNote)
	if err != nil {
		return nil
	}
	lowPrefix := strings.ToLower(notePath) + "/"
	for p := range have {
		if strings.EqualFold(p, notePath) || strings.HasPrefix(strings.ToLower(p), lowPrefix) {
			_ = s.Store.PurgeSourceID(p, SourceNote, SourceAudio)
		}
	}
	return nil
}

// PurgeDocument immediately removes a document from knowledge.db when deleted or marked scope=local.
func (s *Syncer) PurgeDocument(docID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.Store.PurgeSourceID(docID, SourceDocument, SourceAudio)
}

// PurgeSourceItem immediately removes an uploaded/fetched source from knowledge.db when deleted or marked scope=local.
func (s *Syncer) PurgeSourceItem(sourceID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.Store.PurgeSourceID(sourceID, SourceFile, SourceAudio)
}

// PurgeChat immediately removes a chat from knowledge.db when deleted.
func (s *Syncer) PurgeChat(chatID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.Store.PurgeSource(SourceChat, chatID)
}

// SyncChat re-indexes a single chat immediately (for example after one message becomes scope=local).
func (s *Syncer) SyncChat(chatID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.Chats == nil {
		return nil
	}
	blocked := s.collectBlockedLocked()
	c, err := s.Chats.Get(chatID)
	if err != nil {
		if errors.Is(err, chats.ErrNotFound) {
			return s.Store.PurgeSource(SourceChat, chatID)
		}
		return err
	}
	rev := c.Updated.Format(time.RFC3339Nano) + "|" + c.Title
	contrib := ExtractChat(c, rev, blocked)
	if len(contrib.Entities) == 0 {
		if err := s.Store.PurgeSource(SourceChat, chatID); err != nil {
			return err
		}
		return s.Store.SetWatermark(SourceChat, chatID, rev)
	}
	return s.Store.ApplyContribution(contrib)
}

func (s *Syncer) recordGensLocked() {
	if s.Notes != nil {
		s.noteGen = s.Notes.Gen()
	}
	if s.Docs != nil {
		s.docGen = s.Docs.Gen()
	}
	if s.Chats != nil {
		s.chatGen = s.Chats.Gen()
	}
	if s.Sources != nil {
		s.sourceGen = s.Sources.Gen()
	}
}

func (s *Syncer) syncLocked(ctx context.Context) (SyncStats, error) {
	var ng, dg, cg, sg uint64
	if s.Notes != nil {
		ng = s.Notes.Gen()
	}
	if s.Docs != nil {
		dg = s.Docs.Gen()
	}
	if s.Chats != nil {
		cg = s.Chats.Gen()
	}
	if s.Sources != nil {
		sg = s.Sources.Gen()
	}

	blocked := s.collectBlockedLocked()
	var total SyncStats
	var errs []error
	if err := s.syncNotesLocked(ctx, blocked, &total); err != nil {
		errs = append(errs, err)
	}
	if err := s.syncDocumentsLocked(ctx, blocked, &total); err != nil {
		errs = append(errs, err)
	}
	if err := s.syncChatsLocked(ctx, blocked, &total); err != nil {
		errs = append(errs, err)
	}
	if err := s.syncSourcesLocked(ctx, blocked, &total); err != nil {
		errs = append(errs, err)
	}
	err := errors.Join(errs...)
	if err == nil {
		s.noteGen, s.docGen, s.chatGen, s.sourceGen = ng, dg, cg, sg
		s.synced = true
	}
	return total, err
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
	return blocked
}

func (s *Syncer) syncNotesLocked(ctx context.Context, blocked map[string]bool, stats *SyncStats) error {
	if s.Notes == nil {
		return nil
	}
	stamps, err := s.Notes.Stamps()
	if err != nil {
		return err
	}
	have, err := s.Store.Watermarks(SourceNote)
	if err != nil {
		return err
	}
	var errs []error
	for _, st := range stamps {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if err := s.syncOneNoteLocked(st, have, blocked, stats); err != nil {
			errs = append(errs, err)
		}
	}
	for gone := range have {
		if err := s.Store.PurgeSourceID(gone, SourceNote, SourceAudio); err != nil {
			errs = append(errs, err)
			continue
		}
		stats.Purged++
	}
	return errors.Join(errs...)
}

func (s *Syncer) syncOneNoteLocked(st notes.Stamp, have map[string]string, blocked map[string]bool, stats *SyncStats) error {
	if s.Notes.IsLocal(st.Path) {
		return nil
	}
	old, ok := have[st.Path]
	delete(have, st.Path)
	if ok && old == st.Rev {
		return nil
	}
	text, err := s.Notes.Text(st.Path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) || errors.Is(err, notes.ErrNotFound) {
			return nil
		}
		return err
	}
	if s.Notes.IsLocal(st.Path) {
		return nil
	}
	contrib := ExtractNote(st.Path, st.Rev, text, blocked)
	if err := s.applyOrClear(contrib, SourceNote, st.Path, st.Rev, SourceAudio); err != nil {
		return err
	}
	stats.Indexed++
	return nil
}

func (s *Syncer) syncDocumentsLocked(ctx context.Context, blocked map[string]bool, stats *SyncStats) error {
	if s.Docs == nil {
		return nil
	}
	stamps, err := s.Docs.Stamps()
	if err != nil {
		return err
	}
	have, err := s.Store.Watermarks(SourceDocument)
	if err != nil {
		return err
	}
	var errs []error
	for _, st := range stamps {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		old, ok := have[st.ID]
		delete(have, st.ID)
		if ok && old == st.Rev {
			continue
		}
		doc, err := s.Docs.Get(st.ID)
		if err != nil {
			if !errors.Is(err, documents.ErrNotFound) {
				errs = append(errs, err)
			}
			continue
		}
		if doc.IsLocal() {
			have[st.ID] = old
			continue
		}
		pages, _ := s.Docs.PageTexts(st.ID)
		contrib := ExtractDocument(doc, st.Rev, pages, blocked)
		if err := s.applyOrClear(contrib, SourceDocument, st.ID, st.Rev, SourceAudio); err != nil {
			errs = append(errs, err)
			continue
		}
		stats.Indexed++
	}
	for gone := range have {
		if err := s.Store.PurgeSourceID(gone, SourceDocument, SourceAudio); err != nil {
			errs = append(errs, err)
			continue
		}
		stats.Purged++
	}
	return errors.Join(errs...)
}

func (s *Syncer) syncChatsLocked(ctx context.Context, blocked map[string]bool, stats *SyncStats) error {
	if s.Chats == nil {
		return nil
	}
	stamps := s.Chats.Stamps()
	have, err := s.Store.Watermarks(SourceChat)
	if err != nil {
		return err
	}
	var errs []error
	for _, st := range stamps {
		if ctx.Err() != nil {
			return ctx.Err()
		}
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
		contrib := ExtractChat(c, st.Rev, blocked)
		if err := s.applyOrClear(contrib, SourceChat, st.ID, st.Rev); err != nil {
			errs = append(errs, err)
			continue
		}
		stats.Indexed++
	}
	for gone := range have {
		if err := s.Store.PurgeSource(SourceChat, gone); err != nil {
			errs = append(errs, err)
			continue
		}
		stats.Purged++
	}
	return errors.Join(errs...)
}

func (s *Syncer) syncSourcesLocked(ctx context.Context, blocked map[string]bool, stats *SyncStats) error {
	if s.Sources == nil {
		return nil
	}
	list, err := s.Sources.List(sources.Filter{SharedOnly: true})
	if err != nil {
		return err
	}
	have, err := s.Store.Watermarks(SourceFile)
	if err != nil {
		return err
	}
	var errs []error
	for _, src := range list {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if src.IsLocal() {
			continue
		}
		rev := fmt.Sprintf("%s|%d|%d|%t", src.Name, src.Size, len(src.UsedIn), src.HasText)
		old, ok := have[src.ID]
		delete(have, src.ID)
		if ok && old == rev {
			continue
		}
		var text string
		if src.HasText {
			text, _ = s.Sources.PeekText(src.ID)
		}
		contrib := ExtractSource(src, rev, text, blocked)
		if err := s.applyOrClear(contrib, SourceFile, src.ID, rev, SourceAudio); err != nil {
			errs = append(errs, err)
			continue
		}
		stats.Indexed++
	}
	for gone := range have {
		if err := s.Store.PurgeSourceID(gone, SourceFile, SourceAudio); err != nil {
			errs = append(errs, err)
			continue
		}
		stats.Purged++
	}
	return errors.Join(errs...)
}

func (s *Syncer) applyOrClear(contrib SourceContribution, bucket, itemID, rev string, extraKinds ...string) error {
	if len(contrib.Entities) == 0 {
		kinds := append([]string{bucket}, extraKinds...)
		if err := s.Store.PurgeSourceID(itemID, kinds...); err != nil {
			return err
		}
		return s.Store.SetWatermark(bucket, itemID, rev)
	}
	return s.Store.ApplyContribution(contrib)
}
