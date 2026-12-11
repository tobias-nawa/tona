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

// syncState caches last-reconciled store generation counters for GET /api/sync.
type syncState struct {
	genMu    sync.Mutex
	notesPtr *notes.Store
	notesGen uint64
	notesOK  bool
	docsPtr  *documents.Store
	docsGen  uint64
	docsOK   bool
	chatsPtr *chats.Store
	chatsGen uint64
	chatsOK  bool
}

func newSyncState() *syncState {
	return &syncState{}
}

func (st *syncState) needsReconcileNotes(ns *notes.Store) (uint64, bool) {
	gen := ns.Gen()
	st.genMu.Lock()
	defer st.genMu.Unlock()
	return gen, !st.notesOK || st.notesPtr != ns || st.notesGen != gen
}

func (st *syncState) markNotesReconciled(ns *notes.Store, gen uint64) {
	st.genMu.Lock()
	st.notesPtr, st.notesGen, st.notesOK = ns, gen, true
	st.genMu.Unlock()
}

func (st *syncState) needsReconcileDocs(ds *documents.Store) (uint64, bool) {
	gen := ds.Gen()
	st.genMu.Lock()
	defer st.genMu.Unlock()
	return gen, !st.docsOK || st.docsPtr != ds || st.docsGen != gen
}

func (st *syncState) markDocsReconciled(ds *documents.Store, gen uint64) {
	st.genMu.Lock()
	st.docsPtr, st.docsGen, st.docsOK = ds, gen, true
	st.genMu.Unlock()
}

func (st *syncState) needsReconcileChats(cs *chats.Store) (uint64, bool) {
	gen := cs.Gen()
	st.genMu.Lock()
	defer st.genMu.Unlock()
	return gen, !st.chatsOK || st.chatsPtr != cs || st.chatsGen != gen
}

func (st *syncState) markChatsReconciled(cs *chats.Store, gen uint64) {
	st.genMu.Lock()
	st.chatsPtr, st.chatsGen, st.chatsOK = cs, gen, true
	st.genMu.Unlock()
}

func (s *api) newSyncCoordinator() *syncstore.SyncCoordinator {
	return syncstore.NewCoordinator(
		s.cfg.Sync,
		&notesSyncDomain{api: s},
		&documentsSyncDomain{api: s},
		&chatsSyncDomain{api: s},
		&todosSyncDomain{api: s},
	)
}

type notesSyncDomain struct{ api *api }

func (d *notesSyncDomain) Name() string      { return "notes" }
func (d *notesSyncDomain) OpKinds() []string { return []string{syncpkg.OpNoteSave} }

func (d *notesSyncDomain) Reconcile(store *syncstore.Store) error {
	if d.api.cfg.Notes == nil {
		return nil
	}
	if gen, needed := d.api.sync.needsReconcileNotes(d.api.cfg.Notes); needed {
		pages, err := d.api.cfg.Notes.SyncPages()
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
		d.api.sync.markNotesReconciled(d.api.cfg.Notes, gen)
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
	if d.api.cfg.Documents == nil {
		return nil
	}
	if gen, needed := d.api.sync.needsReconcileDocs(d.api.cfg.Documents); needed {
		docs, _, err := d.api.cfg.Documents.List(documents.Filter{})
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
		d.api.sync.markDocsReconciled(d.api.cfg.Documents, gen)
		d.sharedDocs = shared
		d.docsLoaded = true
	}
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

type chatsSyncDomain struct{ api *api }

func (d *chatsSyncDomain) Name() string      { return "chats" }
func (d *chatsSyncDomain) OpKinds() []string { return nil }
func (d *chatsSyncDomain) ApplyOp(_ *syncstore.Store, op syncpkg.PushOp, _ string, _ time.Time) syncpkg.OpResult {
	return rejectedResult(op.OpID, op.EntityID, "unsupported op kind")
}

func (d *chatsSyncDomain) Reconcile(store *syncstore.Store) error {
	if d.api.cfg.Chats == nil {
		return nil
	}
	if gen, needed := d.api.sync.needsReconcileChats(d.api.cfg.Chats); needed {
		metas := d.api.cfg.Chats.List()
		liveFPs := make(map[string]string, len(metas))
		for _, m := range metas {
			liveFPs[m.ID] = m.Title + "|" + m.Updated.UTC().Format(time.RFC3339Nano)
		}
		if _, err := store.ReconcileEntities("chat", liveFPs); err != nil {
			return err
		}
		d.api.sync.markChatsReconciled(d.api.cfg.Chats, gen)
	}
	return nil
}

func (d *chatsSyncDomain) CollectBounded(store *syncstore.Store, since, maxRev int64, resp *syncpkg.PullResponse) error {
	if d.api.cfg.Chats == nil {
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
		for _, m := range d.api.cfg.Chats.List() {
			if _, ok := liveRevs[m.ID]; !ok {
				continue
			}
			out = append(out, syncpkg.ChatSyncItem{
				ID: m.ID, Title: m.Title, UpdatedAt: m.Updated.UTC().Format(time.RFC3339),
			})
		}
	}
	for _, id := range deletedIDs {
		out = append(out, syncpkg.ChatSyncItem{ID: id, Deleted: true})
	}
	resp.Chats = out
	return nil
}

type todosSyncDomain struct{ api *api }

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
