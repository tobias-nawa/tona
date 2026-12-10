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
)

// syncState caches last-reconciled store generation counters for GET /api/sync
// and serializes concurrent POST /api/sync/push operations sharing the same op_id.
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

	opMu     sync.Mutex
	inFlight map[string]chan struct{}
}

func newSyncState() *syncState {
	return &syncState{inFlight: map[string]chan struct{}{}}
}

func (st *syncState) lockOp(opID string) func() {
	st.opMu.Lock()
	for {
		ch, busy := st.inFlight[opID]
		if !busy {
			break
		}
		st.opMu.Unlock()
		<-ch
		st.opMu.Lock()
	}
	done := make(chan struct{})
	st.inFlight[opID] = done
	st.opMu.Unlock()
	return func() {
		st.opMu.Lock()
		delete(st.inFlight, opID)
		close(done)
		st.opMu.Unlock()
	}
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

func (s *api) collectSyncDocuments(since int64) ([]syncpkg.DocumentSyncItem, error) {
	if s.cfg.Documents == nil {
		return []syncpkg.DocumentSyncItem{}, nil
	}
	var shared []documents.Document
	loaded := false
	if gen, needed := s.sync.needsReconcileDocs(s.cfg.Documents); needed {
		docs, _, err := s.cfg.Documents.List(documents.Filter{})
		if err != nil {
			return nil, err
		}
		liveFPs := make(map[string]string, len(docs))
		shared = make([]documents.Document, 0, len(docs))
		for _, d := range docs {
			if d.IsLocal() {
				continue
			}
			shared = append(shared, d)
			liveFPs[d.ID] = fmt.Sprintf("%s|%s|%s|%s|%s|%d", d.Title, d.DocType, d.Folder, d.State, d.UpdatedAt, d.Version)
		}
		if _, err := s.cfg.Todos.ReconcileEntitySet("document", liveFPs); err != nil {
			return nil, err
		}
		s.sync.markDocsReconciled(s.cfg.Documents, gen)
		loaded = true
	}
	return s.buildSyncDocuments(since, shared, loaded)
}

func (s *api) buildSyncDocuments(since int64, shared []documents.Document, loaded bool) ([]syncpkg.DocumentSyncItem, error) {
	var liveRevs map[string]int64
	var deletedIDs []string
	if since > 0 {
		var err error
		liveRevs, deletedIDs, err = s.cfg.Todos.EntitiesSince("document", since)
		if err != nil {
			return nil, err
		}
		if len(liveRevs) == 0 && len(deletedIDs) == 0 {
			return []syncpkg.DocumentSyncItem{}, nil
		}
	}
	if !loaded && (since <= 0 || len(liveRevs) > 0) {
		docs, _, err := s.cfg.Documents.List(documents.Filter{})
		if err != nil {
			return nil, err
		}
		for _, d := range docs {
			if !d.IsLocal() {
				shared = append(shared, d)
			}
		}
	}
	out := []syncpkg.DocumentSyncItem{}
	for _, d := range shared {
		if since > 0 {
			if _, ok := liveRevs[d.ID]; !ok {
				continue
			}
		}
		out = append(out, syncpkg.DocumentSyncItem{
			ID: d.ID, Title: d.Title, DocType: d.DocType, Folder: d.Folder, UpdatedAt: d.UpdatedAt, State: d.State,
		})
	}
	for _, id := range deletedIDs {
		out = append(out, syncpkg.DocumentSyncItem{ID: id, Deleted: true})
	}
	return out, nil
}

func (s *api) collectSyncChats(since int64) ([]syncpkg.ChatSyncItem, error) {
	if s.cfg.Chats == nil {
		return []syncpkg.ChatSyncItem{}, nil
	}
	if gen, needed := s.sync.needsReconcileChats(s.cfg.Chats); needed {
		metas := s.cfg.Chats.List()
		liveFPs := make(map[string]string, len(metas))
		for _, m := range metas {
			liveFPs[m.ID] = m.Title + "|" + m.Updated.UTC().Format(time.RFC3339Nano)
		}
		if _, err := s.cfg.Todos.ReconcileEntitySet("chat", liveFPs); err != nil {
			return nil, err
		}
		s.sync.markChatsReconciled(s.cfg.Chats, gen)
	}
	var liveRevs map[string]int64
	var deletedIDs []string
	if since > 0 {
		var err error
		liveRevs, deletedIDs, err = s.cfg.Todos.EntitiesSince("chat", since)
		if err != nil {
			return nil, err
		}
		if len(liveRevs) == 0 && len(deletedIDs) == 0 {
			return []syncpkg.ChatSyncItem{}, nil
		}
	}
	out := []syncpkg.ChatSyncItem{}
	if since <= 0 || len(liveRevs) > 0 {
		for _, m := range s.cfg.Chats.List() {
			if since > 0 {
				if _, ok := liveRevs[m.ID]; !ok {
					continue
				}
			}
			out = append(out, syncpkg.ChatSyncItem{
				ID: m.ID, Title: m.Title, UpdatedAt: m.Updated.UTC().Format(time.RFC3339),
			})
		}
	}
	for _, id := range deletedIDs {
		out = append(out, syncpkg.ChatSyncItem{ID: id, Deleted: true})
	}
	return out, nil
}
