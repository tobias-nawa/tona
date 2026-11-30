package server

import (
	"errors"
	"fmt"
	"log"
	"net/http"

	"github.com/tobias-nawa/tona/app/internal/notes"
)

// maxNoteBody: a page of notes.MaxNoteBytes can grow six-fold in JSON (\u00XX), plus the envelope. The text is
// checked again against its own limit after decoding.
const maxNoteBody = 6*notes.MaxNoteBytes + 4<<10

// notesRoutes registers the notes API. Every route sits behind the session check and the request checks of the
// guard, like the chat routes; the page path travels in the query (GET) or the JSON body, never in the URL path.
func (s *api) notesRoutes(mux *http.ServeMux) {
	r := s.sessions.require
	mux.HandleFunc("GET /api/notes", r(s.noteTree))
	mux.HandleFunc("POST /api/notes/pages", r(s.noteCreate))
	mux.HandleFunc("GET /api/notes/page", r(s.noteGet))
	mux.HandleFunc("PUT /api/notes/page", r(s.noteSave))
	mux.HandleFunc("POST /api/notes/rename", r(s.noteRename))
	mux.HandleFunc("POST /api/notes/move", r(s.noteMove))
	mux.HandleFunc("POST /api/notes/delete", r(s.noteDelete))
	mux.HandleFunc("POST /api/notes/links", r(s.noteLinks))
	mux.HandleFunc("GET /api/notes/versions", r(s.noteVersions))
	mux.HandleFunc("GET /api/notes/version", r(s.noteVersion))
	mux.HandleFunc("POST /api/notes/restore", r(s.noteRestore))
	mux.HandleFunc("GET /api/notes/journal", r(s.noteJournal))
	mux.HandleFunc("POST /api/notes/undo", r(s.noteUndo))
	mux.HandleFunc("POST /api/notes/trash/restore", r(s.noteUntrash))
}

func (s *api) noteTree(w http.ResponseWriter, _ *http.Request) {
	tree, err := s.cfg.Notes.Tree()
	if err != nil {
		noteError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"tree": tree, "skipped": s.cfg.Notes.SkippedNames()})
}

func (s *api) noteGet(w http.ResponseWriter, r *http.Request) {
	pg, err := s.cfg.Notes.Page(r.URL.Query().Get("path"))
	reply(w, http.StatusOK, pg, err)
}

func (s *api) noteCreate(w http.ResponseWriter, r *http.Request) {
	var b struct{ Parent, Name, Text string }
	if !readJSONMax(w, r, &b, maxNoteBody) {
		return
	}
	pg, err := s.cfg.Notes.Create(b.Parent, b.Name, b.Text)
	reply(w, http.StatusCreated, pg, err)
}

func (s *api) noteSave(w http.ResponseWriter, r *http.Request) {
	var b struct{ Path, Text, Rev string }
	if !readJSONMax(w, r, &b, maxNoteBody) {
		return
	}
	pg, err := s.cfg.Notes.Save(b.Path, b.Text, b.Rev)
	reply(w, http.StatusOK, pg, err)
}

func (s *api) noteRename(w http.ResponseWriter, r *http.Request) {
	var b struct{ Path, Name string }
	if !readJSONMax(w, r, &b, 4<<10) {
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
	e, err := s.cfg.Notes.Delete(b.Path, b.Children)
	reply(w, http.StatusOK, e, err)
}

func (s *api) noteLinks(w http.ResponseWriter, r *http.Request) {
	var b struct{ Path, Text string }
	if !readJSONMax(w, r, &b, maxNoteBody) {
		return
	}
	li, err := s.cfg.Notes.Links(b.Path, b.Text)
	reply(w, http.StatusOK, map[string]any{"links": li}, err)
}

func (s *api) noteVersions(w http.ResponseWriter, r *http.Request) {
	vs, err := s.cfg.Notes.Versions(r.URL.Query().Get("path"))
	reply(w, http.StatusOK, map[string]any{"versions": vs}, err)
}

func (s *api) noteVersion(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	text, err := s.cfg.Notes.Version(q.Get("path"), q.Get("id"))
	reply(w, http.StatusOK, map[string]string{"text": text}, err)
}

func (s *api) noteRestore(w http.ResponseWriter, r *http.Request) {
	var b struct{ Path, Version string }
	if !readJSONMax(w, r, &b, 4<<10) {
		return
	}
	pg, err := s.cfg.Notes.RestoreVersion(b.Path, b.Version)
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
