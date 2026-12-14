// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"fmt"
	"sync"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
)

const defaultSyncNotesRescanTTL = 30 * time.Second

// syncState serializes per-domain sync reconciliation and caches last-reconciled store generations for GET /api/sync.
type syncState struct {
	notesMu            sync.Mutex
	notesPtr           *notes.Store
	notesGen           uint64
	notesOK            bool
	notesLastReconcile time.Time
	notesRescanTTL     time.Duration
	now                func() time.Time

	docsMu  sync.Mutex
	docsPtr *documents.Store
	docsGen uint64
	docsOK  bool

	chatsMu  sync.Mutex
	chatsPtr *chats.Store
	chatsGen uint64
	chatsOK  bool
}

func newSyncState() *syncState {
	return &syncState{
		notesRescanTTL: defaultSyncNotesRescanTTL,
		now:            time.Now,
	}
}

func (st *syncState) nowTime() time.Time {
	if st.now != nil {
		return st.now()
	}
	return time.Now()
}

func (st *syncState) notesTTL() time.Duration {
	if st.notesRescanTTL > 0 {
		return st.notesRescanTTL
	}
	return defaultSyncNotesRescanTTL
}

func (s *api) syncNoteRev(store *syncstore.Store, state syncstore.NoteLiveState) (int64, error) {
	if s.sync != nil {
		s.sync.notesMu.Lock()
		defer s.sync.notesMu.Unlock()
	}
	return store.SyncNoteRev(state)
}

func (s *api) newSyncCoordinator() *syncstore.SyncCoordinator {
	return s.newSyncCoordinatorForPull(false)
}

func (s *api) newSyncCoordinatorForPull(forceNotesRescan bool) *syncstore.SyncCoordinator {
	return syncstore.NewCoordinator(
		s.cfg.Sync,
		&notesSyncDomain{api: s, forceRescan: forceNotesRescan},
		&documentsSyncDomain{api: s},
		&chatsSyncDomain{api: s},
		&todosSyncDomain{api: s, forceRescan: forceNotesRescan},
	)
}

type notesSyncDomain struct {
	api         *api
	forceRescan bool
}

func (d *notesSyncDomain) Name() string      { return "notes" }
func (d *notesSyncDomain) OpKinds() []string { return []string{syncpkg.OpNoteSave} }

func (d *notesSyncDomain) Reconcile(store *syncstore.Store) error {
	ns := d.api.cfg.Notes
	if ns == nil {
		return nil
	}
	st := d.api.sync
	st.notesMu.Lock()
	defer st.notesMu.Unlock()
	now := st.nowTime()
	gen := ns.Gen()
	ttl := st.notesTTL()
	ttlDue := st.notesLastReconcile.IsZero() || !now.Before(st.notesLastReconcile.Add(ttl))
	if !d.forceRescan && !ttlDue && st.notesOK && st.notesPtr == ns && st.notesGen == gen {
		return nil
	}
	pages, err := ns.SyncPages()
	if err != nil {
		return err
	}
	live := make([]syncstore.NoteLiveState, 0, len(pages))
	for _, pg := range pages {
		live = append(live, syncstore.NoteLiveState{
			Path:         pg.Path,
			ContentHash:  pg.ContentRev,
			VersionCount: pg.VersionCount,
			UpdatedAt:    pg.ModTime.UTC().Format(time.RFC3339),
		})
	}
	if err := store.ReconcileNotes(live); err != nil {
		return err
	}
	if !st.notesOK || st.notesPtr != ns || gen >= st.notesGen {
		st.notesPtr, st.notesGen, st.notesOK, st.notesLastReconcile = ns, gen, true, now
	}
	return nil
}

func (d *notesSyncDomain) CollectBounded(store *syncstore.Store, since, maxRev int64, resp *syncpkg.PullResponse) error {
	if d.api.cfg.Notes == nil {
		return nil
	}
	items, err := store.NotesSinceBounded(since, maxRev)
	if err != nil {
		return err
	}
	resp.Notes = items
	return nil
}

func (d *notesSyncDomain) ApplyOp(store *syncstore.Store, op syncpkg.PushOp, _ string, now time.Time) syncpkg.OpResult {
	return d.api.applyNoteSaveOp(store, op, now)
}

type documentsSyncDomain struct {
	api        *api
	sharedDocs []documents.Document
	docsLoaded bool
}

func (d *documentsSyncDomain) Name() string      { return "documents" }
func (d *documentsSyncDomain) OpKinds() []string { return nil }
func (d *documentsSyncDomain) ApplyOp(_ *syncstore.Store, op syncpkg.PushOp, _ string, _ time.Time) syncpkg.OpResult {
	return rejectedResult(op.OpID, op.EntityID, "unsupported op kind")
}

func (d *documentsSyncDomain) Reconcile(store *syncstore.Store) error {
	ds := d.api.cfg.Documents
	if ds == nil {
		return nil
	}
	st := d.api.sync
	st.docsMu.Lock()
	defer st.docsMu.Unlock()
	gen := ds.Gen()
	if st.docsOK && st.docsPtr == ds && st.docsGen == gen {
		return nil
	}
	docs, _, err := ds.List(documents.Filter{})
	if err != nil {
		return err
	}
	liveFPs := make(map[string]string, len(docs))
	shared := make([]documents.Document, 0, len(docs))
	for _, doc := range docs {
		if doc.IsLocal() {
			continue
		}
		shared = append(shared, doc)
		liveFPs[doc.ID] = fmt.Sprintf("%s|%s|%s|%s|%s|%d", doc.Title, doc.DocType, doc.Folder, doc.State, doc.UpdatedAt, doc.Version)
	}
	if _, err := store.ReconcileEntities("document", liveFPs); err != nil {
		return err
	}
	if !st.docsOK || st.docsPtr != ds || gen >= st.docsGen {
		st.docsPtr, st.docsGen, st.docsOK = ds, gen, true
	}
	d.sharedDocs = shared
	d.docsLoaded = true
	return nil
}

func (d *documentsSyncDomain) CollectBounded(store *syncstore.Store, since, maxRev int64, resp *syncpkg.PullResponse) error {
	if d.api.cfg.Documents == nil {
		return nil
	}
	liveRevs, deletedIDs, err := store.EntitiesSinceBounded("document", since, maxRev)
	if err != nil {
		return err
	}
	if len(liveRevs) == 0 && len(deletedIDs) == 0 {
		return nil
	}
	shared := d.sharedDocs
	if !d.docsLoaded && len(liveRevs) > 0 {
		docs, _, err := d.api.cfg.Documents.List(documents.Filter{})
		if err != nil {
			return err
		}
		for _, doc := range docs {
			if !doc.IsLocal() {
				shared = append(shared, doc)
			}
		}
	}
	out := make([]syncpkg.DocumentSyncItem, 0, len(liveRevs)+len(deletedIDs))
	for _, doc := range shared {
		if _, ok := liveRevs[doc.ID]; !ok {
			continue
		}
		out = append(out, syncpkg.DocumentSyncItem{
			ID: doc.ID, Title: doc.Title, DocType: doc.DocType, Folder: doc.Folder, UpdatedAt: doc.UpdatedAt, State: doc.State,
		})
	}
	for _, id := range deletedIDs {
		out = append(out, syncpkg.DocumentSyncItem{ID: id, Deleted: true})
	}
	resp.Documents = out
	return nil
}

type chatsSyncDomain struct {
	api         *api
	sharedChats []syncpkg.ChatSyncItem
	chatsLoaded bool
}

func (d *chatsSyncDomain) Name() string      { return "chats" }
func (d *chatsSyncDomain) OpKinds() []string { return nil }
func (d *chatsSyncDomain) ApplyOp(_ *syncstore.Store, op syncpkg.PushOp, _ string, _ time.Time) syncpkg.OpResult {
	return rejectedResult(op.OpID, op.EntityID, "unsupported op kind")
}

func isAllLocalChat(c chats.Chat) bool {
	return chats.IsAllLocal(c)
}

func syncChatTitle(c chats.Chat) string {
	if t := c.SafeTitle(); t != "" {
		return t
	}
	return chats.DefaultTitle
}

func (d *chatsSyncDomain) Reconcile(store *syncstore.Store) error {
	cs := d.api.cfg.Chats
	if cs == nil {
		return nil
	}
	st := d.api.sync
	st.chatsMu.Lock()
	defer st.chatsMu.Unlock()
	gen := cs.Gen()
	if st.chatsOK && st.chatsPtr == cs && st.chatsGen == gen {
		return nil
	}
	metas := cs.List()
	liveFPs := make(map[string]string, len(metas))
	shared := make([]syncpkg.ChatSyncItem, 0, len(metas))
	for _, m := range metas {
		c, err := cs.Get(m.ID)
		if err != nil || isAllLocalChat(c) {
			continue
		}
		title := syncChatTitle(c)
		liveFPs[m.ID] = title + "|" + m.Updated.UTC().Format(time.RFC3339Nano)
		shared = append(shared, syncpkg.ChatSyncItem{
			ID:        m.ID,
			Title:     title,
			UpdatedAt: m.Updated.UTC().Format(time.RFC3339),
		})
	}
	if _, err := store.ReconcileEntities("chat", liveFPs); err != nil {
		return err
	}
	if !st.chatsOK || st.chatsPtr != cs || gen >= st.chatsGen {
		st.chatsPtr, st.chatsGen, st.chatsOK = cs, gen, true
	}
	d.sharedChats = shared
	d.chatsLoaded = true
	return nil
}

func (d *chatsSyncDomain) CollectBounded(store *syncstore.Store, since, maxRev int64, resp *syncpkg.PullResponse) error {
	cs := d.api.cfg.Chats
	if cs == nil {
		return nil
	}
	liveRevs, deletedIDs, err := store.EntitiesSinceBounded("chat", since, maxRev)
	if err != nil {
		return err
	}
	if len(liveRevs) == 0 && len(deletedIDs) == 0 {
		return nil
	}
	out := make([]syncpkg.ChatSyncItem, 0, len(liveRevs)+len(deletedIDs))
	if len(liveRevs) > 0 {
		out = append(out, d.collectLiveChats(cs, liveRevs)...)
	}
	for _, id := range deletedIDs {
		out = append(out, syncpkg.ChatSyncItem{ID: id, Deleted: true})
	}
	resp.Chats = out
	return nil
}

func (d *chatsSyncDomain) collectLiveChats(cs *chats.Store, liveRevs map[string]int64) []syncpkg.ChatSyncItem {
	out := make([]syncpkg.ChatSyncItem, 0, len(liveRevs))
	if d.chatsLoaded {
		for _, item := range d.sharedChats {
			if _, ok := liveRevs[item.ID]; ok {
				out = append(out, item)
			}
		}
		return out
	}
	for _, m := range cs.List() {
		if _, ok := liveRevs[m.ID]; !ok {
			continue
		}
		c, err := cs.Get(m.ID)
		if err != nil || isAllLocalChat(c) {
			continue
		}
		out = append(out, syncpkg.ChatSyncItem{
			ID:        m.ID,
			Title:     syncChatTitle(c),
			UpdatedAt: m.Updated.UTC().Format(time.RFC3339),
		})
	}
	return out
}

type todosSyncDomain struct {
	api         *api
	forceRescan bool
}

func (d *todosSyncDomain) Name() string { return "todos" }
func (d *todosSyncDomain) OpKinds() []string {
	return []string{
		syncpkg.OpTodoUpsert,
		syncpkg.OpTodoPatch,
		syncpkg.OpTodoDelete,
		syncpkg.OpTodoReorder,
	}
}

func (d *todosSyncDomain) Reconcile(_ *syncstore.Store) error {
	if d.api.cfg.Todos == nil {
		return nil
	}
	if d.forceRescan {
		return d.api.cfg.Todos.ReconcileVirtualTodosForce()
	}
	return d.api.cfg.Todos.ReconcileVirtualTodos()
}

func (d *todosSyncDomain) CollectBounded(_ *syncstore.Store, since, maxRev int64, resp *syncpkg.PullResponse) error {
	if d.api.cfg.Todos == nil {
		return nil
	}
	items, err := d.api.cfg.Todos.SyncTodosBounded(since, maxRev)
	if err != nil {
		return err
	}
	out := make([]syncpkg.TodoSyncItem, len(items))
	for i, t := range items {
		out[i] = t.ToSyncItem()
	}
	resp.Todos = out
	return nil
}

func (d *todosSyncDomain) ApplyOp(_ *syncstore.Store, op syncpkg.PushOp, clientTS string, _ time.Time) syncpkg.OpResult {
	return d.api.applyTodoSyncOp(op, clientTS)
}
