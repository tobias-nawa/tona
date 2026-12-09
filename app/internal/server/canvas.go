// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"log"
	"mime"
	"net/http"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

// maxCanvasBody caps a request that carries widget content (a long transcript is a few hundred KiB).
const maxCanvasBody = 2 << 20

func (s *api) requireCanvas(next http.HandlerFunc) http.HandlerFunc {
	return s.sessions.require(func(w http.ResponseWriter, r *http.Request) {
		if s.cfg.Canvas == nil {
			writeError(w, http.StatusServiceUnavailable, "unavailable", "Canvas is not configured.")
			return
		}
		next(w, r)
	})
}

func (s *api) canvasRoutes(mux *http.ServeMux) {
	r := s.requireCanvas
	const base = "/api/chats/{id}/canvas"
	mux.HandleFunc("GET "+base, r(s.canvasList))
	mux.HandleFunc("POST "+base, r(s.canvasAdd))
	mux.HandleFunc("PUT "+base+"/{widget}", r(s.canvasEdit))
	mux.HandleFunc("DELETE "+base+"/{widget}", r(s.canvasDelete))
	mux.HandleFunc("POST "+base+"/{widget}/move", r(s.canvasMove))
	mux.HandleFunc("POST "+base+"/{widget}/undelete", r(s.canvasUndelete))
	mux.HandleFunc("GET "+base+"/{widget}/versions", r(s.canvasVersions))
	mux.HandleFunc("POST "+base+"/{widget}/restore", r(s.canvasRestore))
	mux.HandleFunc("POST "+base+"/chart", r(s.canvasChartCreate))
	mux.HandleFunc("PUT "+base+"/{widget}/chart", r(s.canvasChartUpdate))
	mux.HandleFunc("GET "+base+"/{widget}/chart.svg", r(s.canvasChartSVG))
	mux.HandleFunc("GET "+base+"/{widget}/chart.png", r(s.canvasChartPNG))
	mux.HandleFunc("POST "+base+"/{widget}/insert-note", r(s.canvasChartInsertNote))
	mux.HandleFunc("POST "+base+"/{widget}/clock/fire", r(s.canvasClockFire))
	mux.HandleFunc("GET /api/sources/{id}/sheets", s.requireSources(s.sourceSheets))
	mux.HandleFunc("GET /media/{id}", s.requireSources(s.media))
}

// chatID returns the id of an existing chat, or answers 404.
func (s *api) chatID(w http.ResponseWriter, r *http.Request) (string, bool) {
	id := r.PathValue("id")
	if !s.cfg.Chats.Has(id) {
		writeError(w, http.StatusNotFound, "not_found", "This chat does not exist.")
		return "", false
	}
	return id, true
}

func (s *api) canvasList(w http.ResponseWriter, r *http.Request) {
	id, ok := s.chatID(w, r)
	if !ok {
		return
	}
	widgets, err := s.cfg.Canvas.List(id)
	if err != nil {
		canvasError(w, err)
		return
	}
	gone, err := s.cfg.Canvas.Deleted(id)
	if err != nil {
		canvasError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"widgets": widgets, "deleted": gone})
}

func (s *api) canvasSourceAllowed(chatID, sourceID string) bool {
	if sourceID == "" || s.cfg.Sources == nil {
		return true
	}
	src, err := s.cfg.Sources.Get(sourceID)
	if err != nil {
		return true
	}
	return src.VisibleTo(chatID)
}

func (s *api) canvasAdd(w http.ResponseWriter, r *http.Request) {
	id, ok := s.chatID(w, r)
	if !ok {
		return
	}
	var body struct {
		Type, Title, After string
		Content            canvas.Content
	}
	if !readJSONMax(w, r, &body, maxCanvasBody) {
		return
	}
	if !s.canvasSourceAllowed(id, body.Content.Source) {
		writeError(w, http.StatusForbidden, "source_restricted", "This source is restricted to another chat.")
		return
	}
	wgt, err := s.cfg.Canvas.Add(id, canvas.You, body.Type, body.Title, body.Content, body.After)
	if err != nil {
		canvasError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, wgt)
}

func (s *api) canvasEdit(w http.ResponseWriter, r *http.Request) {
	id, ok := s.chatID(w, r)
	if !ok {
		return
	}
	var body struct {
		Title   *string
		Content *canvas.Content
		Rev     int
	}
	if !readJSONMax(w, r, &body, maxCanvasBody) {
		return
	}
	if body.Content != nil && !s.canvasSourceAllowed(id, body.Content.Source) {
		writeError(w, http.StatusForbidden, "source_restricted", "This source is restricted to another chat.")
		return
	}
	wgt, err := s.cfg.Canvas.Edit(id, r.PathValue("widget"), canvas.You, body.Title, body.Content, body.Rev)
	if err != nil {
		canvasError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, wgt)
}

func (s *api) canvasDelete(w http.ResponseWriter, r *http.Request) {
	id, ok := s.chatID(w, r)
	if !ok {
		return
	}
	if err := s.cfg.Canvas.Delete(id, r.PathValue("widget"), canvas.You); err != nil {
		canvasError(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *api) canvasMove(w http.ResponseWriter, r *http.Request) {
	id, ok := s.chatID(w, r)
	if !ok {
		return
	}
	var body struct{ To int }
	if !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	if err := s.cfg.Canvas.Move(id, r.PathValue("widget"), body.To); err != nil {
		canvasError(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *api) canvasUndelete(w http.ResponseWriter, r *http.Request) {
	id, ok := s.chatID(w, r)
	if !ok {
		return
	}
	var body struct{}
	if !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	wgt, err := s.cfg.Canvas.Undelete(id, r.PathValue("widget"), canvas.You)
	if err != nil {
		canvasError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, wgt)
}

func (s *api) canvasVersions(w http.ResponseWriter, r *http.Request) {
	id, ok := s.chatID(w, r)
	if !ok {
		return
	}
	vs, err := s.cfg.Canvas.Versions(id, r.PathValue("widget"))
	if err != nil {
		canvasError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"versions": vs})
}

func (s *api) canvasRestore(w http.ResponseWriter, r *http.Request) {
	id, ok := s.chatID(w, r)
	if !ok {
		return
	}
	var body struct{ Version string }
	if !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	wgt, err := s.cfg.Canvas.Restore(id, r.PathValue("widget"), canvas.You, body.Version)
	if err != nil {
		canvasError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, wgt)
}

// media serves an image or audio source to the page's own <img> and <audio> tags, which cannot send the API header:
// the session cookie (SameSite=Strict) is the check, and the Fetch Metadata check keeps other sites from embedding
// it. Only the short list of image and audio types goes out, with the type from the file name, nosniff and a CSP that
// lets nothing run; everything else, SVG included, is refused. Ranges work, so the player can seek.
func (s *api) media(w http.ResponseWriter, r *http.Request) {
	f, src, err := s.cfg.Sources.Media(r.PathValue("id"))
	if err != nil {
		sourceError(w, err)
		return
	}
	defer f.Close()
	kind, mt := sources.MediaType(src.Name)
	if kind == "" {
		writeError(w, http.StatusUnsupportedMediaType, "not_media", "This source is not an image or audio file.")
		return
	}
	h := w.Header()
	h.Set("Content-Type", mt)
	h.Set("Content-Disposition", mime.FormatMediaType("inline", map[string]string{"filename": asciiName(src.Name)}))
	h.Set("Content-Security-Policy", "default-src 'none'; sandbox")
	http.ServeContent(w, r, "", src.Added, f)
}

// canvasError maps the store's errors to answers; anything else is logged without its details.
func canvasError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, canvas.ErrNotFound):
		writeError(w, http.StatusNotFound, "not_found", "This widget does not exist.")
	case errors.Is(err, canvas.ErrInvalid):
		writeError(w, http.StatusBadRequest, "invalid", "Give a title and content within the limits of the widget type.")
	case errors.Is(err, canvas.ErrSource):
		writeError(w, http.StatusBadRequest, "source", "Choose an image or audio file from Sources.")
	case errors.Is(err, canvas.ErrConflict):
		writeError(w, http.StatusConflict, "conflict", "The widget changed meanwhile. Reload it and try again.")
	case errors.Is(err, canvas.ErrFull):
		writeError(w, http.StatusConflict, "full", "The canvas is full. Delete some widgets first.")
	default:
		log.Printf("canvas: %v", err)
		writeError(w, http.StatusInternalServerError, "store", "tona-app could not save the canvas.")
	}
}
