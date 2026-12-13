// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package knowledge

import (
	"context"
	"errors"
	"log"
	"os"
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
	if err == nil {
		lowPrefix := strings.ToLower(notePath) + "/"
		for p := range have {
			if strings.EqualFold(p, notePath) || strings.HasPrefix(strings.ToLower(p), lowPrefix) {
				_ = s.Store.PurgeSourceID(p, SourceNote, SourceAudio)
			}
		}
	}
	s.invalidateScopeLocked()
	return nil
}

// PurgeDocument immediately removes a document from knowledge.db when deleted or marked scope=local.
func (s *Syncer) PurgeDocument(docID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.Store.PurgeSourceID(docID, SourceDocument, SourceAudio); err != nil {
		return err
	}
	s.invalidateScopeLocked()
	return nil
}

// PurgeSourceItem immediately removes an uploaded/fetched source from knowledge.db when deleted or marked scope=local.
func (s *Syncer) PurgeSourceItem(sourceID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.Store.PurgeSourceID(sourceID, SourceFile, SourceAudio); err != nil {
		return err
	}
	s.invalidateScopeLocked()
	return nil
}

// PurgeChat immediately removes a chat from knowledge.db when deleted.
func (s *Syncer) PurgeChat(chatID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.Store.PurgeSource(SourceChat, chatID); err != nil {
		return err
	}
	s.invalidateScopeLocked()
	return nil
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
			if err := s.Store.PurgeSource(SourceChat, chatID); err != nil {
				return err
			}
			s.invalidateScopeLocked()
			return nil
		}
		return err
	}
	rev := hashString(c.Updated.Format(time.RFC3339Nano) + "|" + c.Title)
	contrib := ExtractChat(c, rev, blocked)
	if err := s.applyOrClear(contrib, SourceChat, chatID, rev); err != nil {
		return err
	}
	s.invalidateScopeLocked()
	s.Store.Checkpoint()
	return nil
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
	hash := blockedHash(blocked)
	prevHash, _ := s.Store.Meta(metaBlockedHash)
	forceReindex := prevHash != hash
	var total SyncStats
	var errs []error
	if err := s.syncNotesLocked(ctx, blocked, forceReindex, &total); err != nil {
		errs = append(errs, err)
	}
	if err := s.syncDocumentsLocked(ctx, blocked, forceReindex, &total); err != nil {
		errs = append(errs, err)
	}
	if err := s.syncChatsLocked(ctx, blocked, forceReindex, &total); err != nil {
		errs = append(errs, err)
	}
	if err := s.syncSourcesLocked(ctx, blocked, forceReindex, &total); err != nil {
		errs = append(errs, err)
	}
	err := errors.Join(errs...)
	if err == nil {
		if forceReindex {
			_ = s.Store.SetMeta(metaBlockedHash, hash)
		}
		if forceReindex || total.Purged > 0 || total.Indexed > 0 {
			s.Store.Checkpoint()
		}
		s.noteGen, s.docGen, s.chatGen, s.sourceGen = ng, dg, cg, sg
		s.synced = true
	}
	return total, err
}

func (s *Syncer) syncNotesLocked(ctx context.Context, blocked map[string]bool, force bool, stats *SyncStats) error {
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
		if err := s.syncOneNoteLocked(st, have, blocked, force, stats); err != nil {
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

func (s *Syncer) syncOneNoteLocked(st notes.Stamp, have map[string]string, blocked map[string]bool, force bool, stats *SyncStats) error {
	if s.Notes.IsLocal(st.Path) {
		return nil
	}
	old, ok := have[st.Path]
	delete(have, st.Path)
	if !force && ok && old == st.Rev {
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

func (s *Syncer) syncDocumentsLocked(ctx context.Context, blocked map[string]bool, force bool, stats *SyncStats) error {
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
		if err := s.syncOneDocumentLocked(st, have, blocked, force, stats); err != nil {
			errs = append(errs, err)
		}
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

func (s *Syncer) syncOneDocumentLocked(st documents.Stamp, have map[string]string, blocked map[string]bool, force bool, stats *SyncStats) error {
	old, ok := have[st.ID]
	delete(have, st.ID)
	if !force && ok && old == st.Rev {
		return nil
	}
	doc, err := s.Docs.Get(st.ID)
	if err != nil {
		if errors.Is(err, documents.ErrNotFound) {
			return nil
		}
		return err
	}
	if doc.IsLocal() {
		if ok {
			have[st.ID] = old
		}
		return nil
	}
	pages, _ := s.Docs.PageTexts(st.ID)
	contrib := ExtractDocument(doc, st.Rev, pages, blocked)
	if err := s.applyOrClear(contrib, SourceDocument, st.ID, st.Rev, SourceAudio); err != nil {
		return err
	}
	stats.Indexed++
	return nil
}

func (s *Syncer) syncChatsLocked(ctx context.Context, blocked map[string]bool, force bool, stats *SyncStats) error {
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
		rev := hashString(st.Rev)
		old, ok := have[st.ID]
		delete(have, st.ID)
		if !force && ok && old == rev {
			continue
		}
		c, err := s.Chats.Get(st.ID)
		if err != nil {
			if !errors.Is(err, chats.ErrNotFound) {
				errs = append(errs, err)
			}
			continue
		}
		contrib := ExtractChat(c, rev, blocked)
		if err := s.applyOrClear(contrib, SourceChat, st.ID, rev); err != nil {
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

func (s *Syncer) syncSourcesLocked(ctx context.Context, blocked map[string]bool, force bool, stats *SyncStats) error {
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
	var chatResolver chatTitleResolver
	if s.Chats != nil {
		chatResolver = s.resolveUsedInChat
	}
	var errs []error
	for _, src := range list {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if src.IsLocal() {
			continue
		}
		rev := s.sourceRevLocked(src)
		old, ok := have[src.ID]
		delete(have, src.ID)
		if !force && ok && old == rev {
			continue
		}
		var text string
		if src.HasText {
			text, _ = s.Sources.PeekText(src.ID)
		}
		contrib := extractSource(src, rev, text, blocked, chatResolver)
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
