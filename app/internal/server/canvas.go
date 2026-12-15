// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"log"
	"mime"
	"net/http"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

// maxCanvasBody caps a request that carries widget content (a long transcript is a few hundred KiB).
const maxCanvasBody = 2 << 20

func (s *api) requireCanvas(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if s.cfg.Canvas == nil {
			writeError(w, http.StatusServiceUnavailable, "unavailable", "Canvas is not configured.")
			return
		}
		next(w, r)
	}
}

func (s *api) canvasRoutes(r RouteRegistrar) {
	req := s.requireCanvas
	const base = "/api/chats/{id}/canvas"
	r.HandleScoped("GET "+base, req(s.canvasList))
	r.HandleScoped("POST "+base, req(s.canvasAdd))
	r.HandleScoped("PUT "+base+"/{widget}", req(s.canvasEdit))
	r.HandleScoped("DELETE "+base+"/{widget}", req(s.canvasDelete))
	r.HandleScoped("POST "+base+"/{widget}/move", req(s.canvasMove))
	r.HandleScoped("POST "+base+"/{widget}/undelete", req(s.canvasUndelete))
	r.HandleScoped("GET "+base+"/{widget}/versions", req(s.canvasVersions))
	r.HandleScoped("POST "+base+"/{widget}/restore", req(s.canvasRestore))
	r.HandleScoped("POST "+base+"/chart", req(s.canvasChartCreate))
	r.HandleScoped("PUT "+base+"/{widget}/chart", req(s.canvasChartUpdate))
	r.HandleScoped("GET "+base+"/{widget}/chart.svg", req(s.canvasChartSVG))
	r.HandleScoped("GET "+base+"/{widget}/chart.png", req(s.canvasChartPNG))
	r.HandleScoped("POST "+base+"/{widget}/insert-note", req(s.canvasChartInsertNote))
	r.HandleScoped("POST "+base+"/{widget}/clock/fire", req(s.canvasClockFire))
	r.HandleScoped("GET /api/sources/{id}/sheets", s.requireSources(s.sourceSheets))
	r.HandleScoped("GET /media/{id}", s.requireSources(s.media))
}

// chatID returns the id of an existing chat, or answers 404. Paired mobile devices cannot access all-local chats.
func (s *api) chatID(w http.ResponseWriter, r *http.Request) (string, bool) {
	id := r.PathValue("id")
	if isPairedDeviceRequest(r) {
		c, err := s.cfg.Chats.Get(id)
		if err != nil || chats.IsAllLocal(c) {
			writeError(w, http.StatusNotFound, "not_found", "This chat does not exist.")
			return "", false
		}
		return id, true
	}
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
	if isPairedDeviceRequest(r) {
		widgets = s.filterSharedWidgets(widgets)
		gone = s.filterSharedWidgets(gone)
	}
	writeJSON(w, http.StatusOK, map[string]any{"widgets": widgets, "deleted": gone})
}

func (s *api) filterSharedWidgets(in []canvas.Widget) []canvas.Widget {
	out := make([]canvas.Widget, 0, len(in))
	for _, wgt := range in {
		if s.canvasContentAllowed("", wgt.Content) {
			out = append(out, wgt)
		}
	}
	return out
}

func (s *api) canvasDocAllowed(chatID, docID string) bool {
	docID = strings.TrimSpace(docID)
	if docID == "" || s.cfg.Documents == nil {
		return true
	}
	doc, err := s.cfg.Documents.Get(docID)
	if err != nil {
		return errors.Is(err, documents.ErrNotFound)
	}
	return doc.VisibleTo(chatID)
}

func (s *api) canvasSourceAllowed(chatID, sourceRef string) bool {
	ref := strings.TrimSpace(sourceRef)
	if ref == "" {
		return true
	}
	if docID, isDoc := strings.CutPrefix(ref, "doc:"); isDoc {
		return s.canvasDocAllowed(chatID, docID)
	}
	if s.cfg.Sources != nil {
		src, err := s.cfg.Sources.Get(ref)
		if err == nil {
			return src.VisibleTo(chatID)
		}
		if !errors.Is(err, sources.ErrNotFound) {
			return false
		}
	}
	return s.canvasDocAllowed(chatID, ref)
}

func canvasScopeOwner(r *http.Request, chatID string) string {
	if isPairedDeviceRequest(r) {
		return ""
	}
	return chatID
}

func (s *api) canvasContentAllowed(chatID string, c canvas.Content) bool {
	if chatID == "" && c.Local {
		return false
	}
	if !s.canvasSourceAllowed(chatID, c.Source) {
		return false
	}
	if c.Chart != nil && !s.canvasSourceAllowed(chatID, c.Chart.Spec.Source) {
		return false
	}
	return true
}

func (s *api) loadVisibleCanvasWidget(w http.ResponseWriter, r *http.Request, chatID, widgetID string, includeDeleted bool) (canvas.Widget, bool) {
	var (
		wgt canvas.Widget
		err error
	)
	if includeDeleted {
		wgt, err = s.cfg.Canvas.GetAny(chatID, widgetID)
	} else {
		wgt, err = s.cfg.Canvas.Get(chatID, widgetID)
	}
	if err != nil {
		canvasError(w, err)
		return canvas.Widget{}, false
	}
	scopeOwner := canvasScopeOwner(r, chatID)
	if !s.canvasContentAllowed(scopeOwner, wgt.Content) {
		if isPairedDeviceRequest(r) {
			canvasError(w, canvas.ErrNotFound)
		} else {
			writeError(w, http.StatusForbidden, "source_restricted", "This source is restricted to another chat.")
		}
		return canvas.Widget{}, false
	}
	return wgt, true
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
	if !s.canvasContentAllowed(canvasScopeOwner(r, id), body.Content) {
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
	widgetID := r.PathValue("widget")
	if _, ok := s.loadVisibleCanvasWidget(w, r, id, widgetID, false); !ok {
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
	if body.Content != nil && !s.canvasContentAllowed(canvasScopeOwner(r, id), *body.Content) {
		writeError(w, http.StatusForbidden, "source_restricted", "This source is restricted to another chat.")
		return
	}
	wgt, err := s.cfg.Canvas.Edit(id, widgetID, canvas.You, body.Title, body.Content, body.Rev)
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
	widgetID := r.PathValue("widget")
	if _, ok := s.loadVisibleCanvasWidget(w, r, id, widgetID, false); !ok {
		return
	}
	if err := s.cfg.Canvas.Delete(id, widgetID, canvas.You); err != nil {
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
	widgetID := r.PathValue("widget")
	if _, ok := s.loadVisibleCanvasWidget(w, r, id, widgetID, false); !ok {
		return
	}
	var body struct{ To int }
	if !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	var visible func(canvas.Widget) bool
	if isPairedDeviceRequest(r) {
		// The phone's index counts the filtered list it was shown.
		visible = func(o canvas.Widget) bool { return s.canvasContentAllowed("", o.Content) }
	}
	if err := s.cfg.Canvas.MoveAmong(id, widgetID, body.To, visible); err != nil {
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
	widgetID := r.PathValue("widget")
	if _, ok := s.loadVisibleCanvasWidget(w, r, id, widgetID, true); !ok {
		return
	}
	wgt, err := s.cfg.Canvas.Undelete(id, widgetID, canvas.You)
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
	widgetID := r.PathValue("widget")
	if _, ok := s.loadVisibleCanvasWidget(w, r, id, widgetID, true); !ok {
		return
	}
	vs, err := s.cfg.Canvas.Versions(id, widgetID)
	if err != nil {
		canvasError(w, err)
		return
	}
	scopeOwner := canvasScopeOwner(r, id)
	if isPairedDeviceRequest(r) {
		filtered := make([]canvas.Version, 0, len(vs))
		for _, v := range vs {
			if s.canvasContentAllowed(scopeOwner, v.Content) {
				filtered = append(filtered, v)
			}
		}
		vs = filtered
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
	widgetID := r.PathValue("widget")
	if _, ok := s.loadVisibleCanvasWidget(w, r, id, widgetID, true); !ok {
		return
	}
	ver, err := s.cfg.Canvas.GetVersion(id, widgetID, body.Version)
	if err != nil {
		canvasError(w, err)
		return
	}
	if !s.canvasContentAllowed(canvasScopeOwner(r, id), ver.Content) {
		writeError(w, http.StatusForbidden, "source_restricted", "This source is restricted to another chat.")
		return
	}
	wgt, err := s.cfg.Canvas.Restore(id, widgetID, canvas.You, body.Version)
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
	if isPairedDeviceRequest(r) && src.IsLocal() {
		sourceError(w, sources.ErrNotFound)
		return
	}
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
