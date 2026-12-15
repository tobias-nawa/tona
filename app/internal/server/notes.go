// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"fmt"
	"log"
	"net/http"
	"time"

	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

// maxNoteBody: a page of notes.MaxNoteBytes can grow six-fold in JSON (\u00XX), plus the envelope. The text is
// checked again against its own limit after decoding.
const maxNoteBody = 6*notes.MaxNoteBytes + 4<<10

// notesRoutes registers the notes API. Every route sits behind the session check and the request checks of the
// guard, like the chat routes; the page path travels in the query (GET) or the JSON body, never in the URL path.
func (s *api) notesRoutes(r RouteRegistrar) {
	r.HandleScoped("GET /api/notes", s.noteTree)
	r.HandleScoped("POST /api/notes/pages", s.noteCreate)
	r.HandleScoped("GET /api/notes/page", s.noteGet)
	r.HandleScoped("PUT /api/notes/page", s.noteSave)
	r.HandleScoped("POST /api/notes/rename", s.noteRename)
	r.HandleScoped("POST /api/notes/move", s.noteMove)
	r.HandleScoped("POST /api/notes/delete", s.noteDelete)
	r.HandleScoped("GET /api/notes/versions", s.noteVersions)
	r.HandleScoped("GET /api/notes/version", s.noteVersion)
	r.HandleScoped("POST /api/notes/restore", s.noteRestore)
	r.HandleDesktop("GET /api/notes/journal", s.noteJournal)
	r.HandleDesktop("POST /api/notes/undo", s.noteUndo)
	r.HandleDesktop("POST /api/notes/trash/restore", s.noteUntrash)
	r.HandleScoped("POST /api/notes/attach-source", s.noteAttachSource)
}

func (s *api) noteTree(w http.ResponseWriter, r *http.Request) {
	tree, err := s.cfg.Notes.Tree()
	if err != nil {
		noteError(w, err)
		return
	}
	if isPairedDeviceRequest(r) {
		tree = s.filterSharedNoteTree(tree)
	}
	writeJSON(w, http.StatusOK, map[string]any{"tree": tree, "skipped": s.cfg.Notes.SkippedNames()})
}

func (s *api) filterSharedNoteTree(nodes []notes.Node) []notes.Node {
	out := make([]notes.Node, 0, len(nodes))
	for _, n := range nodes {
		if n.Scope == notes.ScopeLocal || s.cfg.Notes.IsLocal(n.Path) {
			continue
		}
		n.Children = s.filterSharedNoteTree(n.Children)
		out = append(out, n)
	}
	return out
}

func (s *api) noteGet(w http.ResponseWriter, r *http.Request) {
	pg, err := s.cfg.Notes.Page(r.URL.Query().Get("path"))
	if err == nil {
		if isPairedDeviceRequest(r) {
			if pg.Scope == notes.ScopeLocal || s.cfg.Notes.IsLocal(pg.Path) {
				noteError(w, notes.ErrNotFound)
				return
			}
			pg = s.redactPairedNotePage(pg)
		}
		s.attachNoteSyncRev(&pg)
	}
	reply(w, http.StatusOK, pg, err)
}

func (s *api) redactPairedNotePage(pg notes.Page) notes.Page {
	if len(pg.Backlinks) > 0 {
		shared := make([]notes.Ref, 0, len(pg.Backlinks))
		for _, b := range pg.Backlinks {
			if !s.cfg.Notes.IsLocal(b.Path) {
				shared = append(shared, b)
			}
		}
		pg.Backlinks = shared
	}
	if len(pg.Links) > 0 {
		links := make([]notes.LinkInfo, len(pg.Links))
		copy(links, pg.Links)
		for i := range links {
			if links[i].Path != "" && s.cfg.Notes.IsLocal(links[i].Path) {
				links[i].Exists = false
			}
		}
		pg.Links = links
	}
	return pg
}

func (s *api) noteCreate(w http.ResponseWriter, r *http.Request) {
	var b struct {
		Parent string `json:"parent"`
		Name   string `json:"name"`
		Text   string `json:"text"`
		Scope  string `json:"scope"`
	}
	if !readJSONMax(w, r, &b, maxNoteBody) {
		return
	}
	scope, err := notes.NormalizeScope(b.Scope)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_scope", "Scope must be shared or local.")
		return
	}
	if isPairedDeviceRequest(r) {
		if b.Parent != "" && s.cfg.Notes.IsLocal(b.Parent) {
			noteError(w, notes.ErrNotFound)
			return
		}
		if scope == notes.ScopeLocal || notes.HasLocalFrontmatter(b.Text) {
			writeError(w, http.StatusForbidden, "desktop_only", "Local notes can only be created on the host desktop.")
			return
		}
	}
	pg, err := s.cfg.Notes.CreateScoped(b.Parent, b.Name, b.Text, scope)
	if err == nil {
		if isPairedDeviceRequest(r) {
			pg = s.redactPairedNotePage(pg)
		}
		s.attachNoteSyncRev(&pg)
	}
	reply(w, http.StatusCreated, pg, err)
}

func (s *api) noteSave(w http.ResponseWriter, r *http.Request) {
	var b struct{ Path, Text, Rev string }
	if !readJSONMax(w, r, &b, maxNoteBody) {
		return
	}
	if isPairedDeviceRequest(r) {
		if s.cfg.Notes.IsLocal(b.Path) {
			noteError(w, notes.ErrNotFound)
			return
		}
		if notes.HasLocalFrontmatter(b.Text) {
			writeError(w, http.StatusForbidden, "desktop_only", "Local notes can only be edited on the host desktop.")
			return
		}
	}
	pg, err := s.cfg.Notes.Save(b.Path, b.Text, b.Rev)
	if err == nil {
		if pg.Scope == notes.ScopeLocal {
			s.purgeLocalNoteDerived(pg.Path)
		}
		if isPairedDeviceRequest(r) {
			pg = s.redactPairedNotePage(pg)
		}
		s.attachNoteSyncRev(&pg)
	}
	reply(w, http.StatusOK, pg, err)
}

func (s *api) purgeLocalNoteDerived(path string) {
	if s.cfg.Knowledge != nil {
		_ = s.cfg.Knowledge.PurgeNote(path)
	}
	if s.cfg.Todos != nil {
		_ = s.cfg.Todos.PurgeVirtualSource(todos.SourceNote, path)
	}
}

func (s *api) attachNoteSyncRev(pg *notes.Page) {
	if s.cfg.Sync == nil || s.cfg.Notes == nil || pg.Virtual || pg.Scope == notes.ScopeLocal {
		return
	}
	if s.sync != nil {
		s.sync.notesMu.Lock()
		defer s.sync.notesMu.Unlock()
	}
	info, isLocal, err := s.cfg.Notes.PageSyncInfo(pg.Path)
	if err != nil || isLocal {
		return
	}
	rev, err := s.cfg.Sync.SyncNoteRev(syncstore.NoteLiveState{
		Path:         info.Path,
		ContentHash:  info.ContentRev,
		VersionCount: info.VersionCount,
		UpdatedAt:    info.ModTime.UTC().Format(time.RFC3339),
	})
	if err == nil && rev > 0 {
		pg.SyncRev = rev
	}
}

func (s *api) noteRename(w http.ResponseWriter, r *http.Request) {
	var b struct{ Path, Name string }
	if !readJSONMax(w, r, &b, 4<<10) {
		return
	}
	if isPairedDeviceRequest(r) && s.cfg.Notes.IsLocal(b.Path) {
		noteError(w, notes.ErrNotFound)
		return
	}
	to, err := s.cfg.Notes.Rename(b.Path, b.Name)
	reply(w, http.StatusOK, map[string]string{"path": to}, err)
}

func (s *api) noteMove(w http.ResponseWriter, r *http.Request) {
	var b struct{ Path, Parent string }
	if !readJSONMax(w, r, &b, 4<<10) {
		return
	}
	if isPairedDeviceRequest(r) && (s.cfg.Notes.IsLocal(b.Path) || (b.Parent != "" && s.cfg.Notes.IsLocal(b.Parent))) {
		noteError(w, notes.ErrNotFound)
		return
	}
	to, err := s.cfg.Notes.Move(b.Path, b.Parent)
	reply(w, http.StatusOK, map[string]string{"path": to}, err)
}

func (s *api) noteDelete(w http.ResponseWriter, r *http.Request) {
	var b struct {
		Path     string
		Children bool
	}
	if !readJSONMax(w, r, &b, 4<<10) {
		return
	}
	if isPairedDeviceRequest(r) && s.cfg.Notes.IsLocal(b.Path) {
		noteError(w, notes.ErrNotFound)
		return
	}
	e, err := s.cfg.Notes.Delete(b.Path, b.Children)
	if err == nil && s.cfg.Knowledge != nil {
		_ = s.cfg.Knowledge.PurgeNote(b.Path)
	}
	reply(w, http.StatusOK, e, err)
}

func (s *api) noteVersions(w http.ResponseWriter, r *http.Request) {
	path := r.URL.Query().Get("path")
	if isPairedDeviceRequest(r) && s.cfg.Notes.IsLocal(path) {
		noteError(w, notes.ErrNotFound)
		return
	}
	vs, err := s.cfg.Notes.Versions(path)
	if err == nil && isPairedDeviceRequest(r) {
		filtered := make([]notes.Version, 0, len(vs))
		for _, v := range vs {
			txt, verr := s.cfg.Notes.Version(path, v.ID)
			if verr == nil && !notes.HasLocalFrontmatter(txt) {
				filtered = append(filtered, v)
			}
		}
		vs = filtered
	}
	reply(w, http.StatusOK, map[string]any{"versions": vs}, err)
}

func (s *api) noteVersion(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	path := q.Get("path")
	text, err := s.cfg.Notes.Version(path, q.Get("id"))
	if err != nil {
		noteError(w, err)
		return
	}
	isLocal := s.cfg.Notes.IsLocal(path) || notes.HasLocalFrontmatter(text)
	if isLocal && isPairedDeviceRequest(r) {
		noteError(w, notes.ErrNotFound)
		return
	}
	scope := notes.ScopeShared
	if isLocal {
		scope = notes.ScopeLocal
	}
	writeJSON(w, http.StatusOK, map[string]string{"text": text, "scope": scope})
}

func (s *api) noteRestore(w http.ResponseWriter, r *http.Request) {
	var b struct{ Path, Version string }
	if !readJSONMax(w, r, &b, 4<<10) {
		return
	}
	if isPairedDeviceRequest(r) {
		if s.cfg.Notes.IsLocal(b.Path) {
			noteError(w, notes.ErrNotFound)
			return
		}
		txt, verr := s.cfg.Notes.Version(b.Path, b.Version)
		if verr != nil {
			noteError(w, verr)
			return
		}
		if notes.HasLocalFrontmatter(txt) {
			noteError(w, notes.ErrNotFound)
			return
		}
	}
	pg, err := s.cfg.Notes.RestoreVersion(b.Path, b.Version)
	if err == nil {
		if pg.Scope == notes.ScopeLocal {
			s.purgeLocalNoteDerived(pg.Path)
		}
		if isPairedDeviceRequest(r) {
			pg = s.redactPairedNotePage(pg)
		}
		s.attachNoteSyncRev(&pg)
	}
	reply(w, http.StatusOK, pg, err)
}

func (s *api) noteJournal(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"entries": s.cfg.Notes.Journal()})
}

func (s *api) noteUndo(w http.ResponseWriter, r *http.Request) {
	var b struct{}
	if !readJSONMax(w, r, &b, 1<<10) {
		return
	}
	e, err := s.cfg.Notes.Undo()
	reply(w, http.StatusOK, e, err)
}

func (s *api) noteUntrash(w http.ResponseWriter, r *http.Request) {
	var b struct{ Entry string }
	if !readJSONMax(w, r, &b, 4<<10) {
		return
	}
	err := s.cfg.Notes.RestoreDeleted(b.Entry)
	reply(w, http.StatusOK, map[string]bool{"ok": true}, err)
}

func (s *api) loadNoteAttachTargets(w http.ResponseWriter, r *http.Request, pagePath, sourceID string) (sources.Source, notes.Page, bool) {
	src, err := s.cfg.Sources.Get(sourceID)
	if err != nil {
		sourceError(w, err)
		return sources.Source{}, notes.Page{}, false
	}
	if isPairedDeviceRequest(r) && src.IsLocal() {
		sourceError(w, sources.ErrNotFound)
		return sources.Source{}, notes.Page{}, false
	}
	pg, err := s.cfg.Notes.Page(pagePath)
	if err != nil {
		noteError(w, err)
		return sources.Source{}, notes.Page{}, false
	}
	if isPairedDeviceRequest(r) && (pg.Scope == notes.ScopeLocal || s.cfg.Notes.IsLocal(pg.Path)) {
		noteError(w, notes.ErrNotFound)
		return sources.Source{}, notes.Page{}, false
	}
	if !src.VisibleTo(pg.Path) {
		writeError(w, http.StatusForbidden, "forbidden", "This source is restricted to another scope.")
		return sources.Source{}, notes.Page{}, false
	}
	return src, pg, true
}

func (s *api) noteAttachSource(w http.ResponseWriter, r *http.Request) {
	if s.cfg.Sources == nil {
		writeError(w, http.StatusServiceUnavailable, "unavailable", "Sources are not configured.")
		return
	}
	var b struct {
		Path     string `json:"path"`
		SourceID string `json:"source_id"`
	}
	if !readJSONMax(w, r, &b, 4<<10) {
		return
	}
	src, pg, ok := s.loadNoteAttachTargets(w, r, b.Path, b.SourceID)
	if !ok {
		return
	}
	if updated, changed := notes.AppendSourceLink(pg.Text, src.Name, src.ID); changed {
		var err error
		pg, err = s.cfg.Notes.Save(b.Path, updated, pg.Rev)
		if err != nil {
			noteError(w, err)
			return
		}
	}
	noteIsLocal := pg.Scope == notes.ScopeLocal || s.cfg.Notes.IsLocal(pg.Path)
	if !noteIsLocal || src.IsLocal() {
		_ = s.cfg.Sources.RecordUse(src.ID, sources.Use{Kind: "note", Ref: pg.Path, Title: pg.Name})
	}
	if isPairedDeviceRequest(r) {
		pg = s.redactPairedNotePage(pg)
	}
	s.attachNoteSyncRev(&pg)
	writeJSON(w, http.StatusOK, pg)
}

func reply(w http.ResponseWriter, status int, v any, err error) {
	if err != nil {
		noteError(w, err)
		return
	}
	writeJSON(w, status, v)
}

// noteError maps the store's errors to answers; anything else is logged and answered without its details, which
// may hold a path.
func noteError(w http.ResponseWriter, err error) {
	var hc *notes.HasChildrenError
	switch {
	case errors.As(err, &hc):
		writeJSON(w, http.StatusConflict, map[string]any{"error": "has_children", "count": hc.Count,
			"message": fmt.Sprintf("This page has %d child pages.", hc.Count)})
	case errors.Is(err, notes.ErrNotFound):
		writeError(w, http.StatusNotFound, "not_found", "This page does not exist.")
	case errors.Is(err, notes.ErrExists):
		writeError(w, http.StatusConflict, "exists", "A page with this name is already there.")
	case errors.Is(err, notes.ErrChanged):
		writeError(w, http.StatusConflict, "changed", "The page changed since you opened it. Open it again.")
	case errors.Is(err, notes.ErrConflict):
		writeError(w, http.StatusConflict, "conflict", "That no longer fits the pages as they are now.")
	case errors.Is(err, notes.ErrTooLarge):
		writeError(w, http.StatusRequestEntityTooLarge, "too_large", "The page or the notes are too large.")
	case errors.Is(err, notes.ErrInvalid):
		writeError(w, http.StatusBadRequest, "invalid",
			"Use a name of up to 80 letters, digits, spaces and - _ . , ( ) ' signs, and text without NUL bytes.")
	case errors.Is(err, notes.ErrUnsafe):
		writeError(w, http.StatusUnprocessableEntity, "unsafe", "This entry is a link or special file, which tona-app does not follow.")
	default:
		log.Printf("notes store: %v", err)
		writeError(w, http.StatusInternalServerError, "store", "tona-app could not save the notes.")
	}
}
