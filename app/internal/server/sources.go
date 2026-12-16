// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"io"
	"log"
	"mime"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/extract"
	"github.com/tobias-nawa/tona/app/internal/httpx"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

// sourceView is a source as the page shows it: the stored metadata plus what depends on the settings.
type sourceView struct {
	sources.Source
	ForgottenSoon bool `json:"forgotten_soon"`
}

func (s *api) requireSources(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if s.cfg.Sources == nil {
			writeError(w, http.StatusServiceUnavailable, "unavailable", "Sources are not configured.")
			return
		}
		next(w, r)
	}
}

func (s *api) sourceRoutes(r RouteRegistrar) {
	req := s.requireSources
	r.HandleScoped("GET /api/sources", req(s.sourceList))
	r.HandleScoped("POST /api/sources", req(s.sourceUpload))
	r.HandleDesktop("GET /api/sources/settings", req(s.sourceSettings))
	r.HandleDesktop("PUT /api/sources/settings", req(s.sourceSetSettings))
	r.HandleScoped("GET /api/sources/{id}", req(s.sourceGet))
	r.HandleScoped("DELETE /api/sources/{id}", req(s.sourceDelete))
	r.HandleScoped("GET /api/sources/{id}/text", req(s.sourceText))
	r.HandleScoped("GET /api/sources/{id}/original", req(s.sourceOriginal))
	r.HandleScoped("PUT /api/sources/{id}/keep", req(s.sourceKeep))
}

func (s *api) view(src sources.Source) sourceView {
	return sourceView{Source: src, ForgottenSoon: s.cfg.Sources.ForgottenSoon(src)}
}

func (s *api) viewForRequest(r *http.Request, src sources.Source) sourceView {
	if isPairedDeviceRequest(r) {
		src.UsedIn = s.filterSharedSourceUses(src.UsedIn)
	}
	return s.view(src)
}

func (s *api) filterSharedSourceUses(uses []sources.Use) []sources.Use {
	if len(uses) == 0 {
		return uses
	}
	out := make([]sources.Use, 0, len(uses))
	for _, u := range uses {
		switch u.Kind {
		case "note":
			if s.cfg.Notes != nil && s.cfg.Notes.IsLocal(u.Ref) {
				continue
			}
			out = append(out, u)
		case "chat":
			if s.cfg.Chats == nil {
				continue
			}
			c, err := s.cfg.Chats.Get(u.Ref)
			if err != nil || chats.IsAllLocal(c) {
				continue
			}
			u.Title = syncChatTitle(c)
			out = append(out, u)
		default:
			out = append(out, u)
		}
	}
	return out
}

func (s *api) sourceList(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	kind := q.Get("kind")
	if kind != "" && kind != sources.Uploaded && kind != sources.Fetched && kind != sources.Web {
		writeError(w, http.StatusBadRequest, "invalid", "Unknown kind.")
		return
	}
	visibleTo := q.Get("owner")
	sharedOnly := q.Get("shared") == "1"
	if isPairedDeviceRequest(r) {
		visibleTo = ""
		sharedOnly = true
	}
	list, err := s.cfg.Sources.List(sources.Filter{
		Query:      q.Get("q"),
		Kind:       kind,
		VisibleTo:  visibleTo,
		SharedOnly: sharedOnly,
	})
	if err != nil {
		sourceError(w, err)
		return
	}
	views := make([]sourceView, 0, len(list))
	for _, src := range list {
		views = append(views, s.viewForRequest(r, src))
	}
	writeJSON(w, http.StatusOK, map[string]any{"sources": views, "settings": s.cfg.Sources.Settings()})
}

// sourceUpload takes the file as the raw request body (application/octet-stream), its name in ?name=. A cross-origin
// form cannot send that type, and the X-Tona-App header is needed as for every route.
func (s *api) sourceUpload(w http.ResponseWriter, r *http.Request) {
	if mt, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type")); mt != "application/octet-stream" {
		writeError(w, http.StatusUnsupportedMediaType, "bad_request", "Send the file as application/octet-stream.")
		return
	}
	q := r.URL.Query()
	scope, err := sources.NormalizeScope(q.Get("scope"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid", "Scope must be shared or local.")
		return
	}
	if isPairedDeviceRequest(r) && scope == sources.ScopeLocal {
		writeError(w, http.StatusForbidden, "desktop_only", "Local sources can only be uploaded from the host desktop.")
		return
	}
	scopeOwner := strings.TrimSpace(q.Get("scope_owner"))
	if scope == sources.ScopeLocal && scopeOwner == "" {
		writeError(w, http.StatusBadRequest, "invalid", "Local sources require a scope_owner.")
		return
	}
	defer httpx.WithReadDeadline(w, 5*time.Minute)()
	body := http.MaxBytesReader(w, r.Body, sources.MaxFileBytes+1)
	var src sources.Source
	if scope == sources.ScopeLocal {
		src, err = s.cfg.Sources.AddScopedContext(r.Context(), sources.AddOptions{
			Name: q.Get("name"), Kind: sources.Uploaded, Origin: "Uploaded from this PC",
			Scope: scope, ScopeOwner: scopeOwner,
		}, body)
	} else {
		src, err = s.cfg.Sources.AddContext(r.Context(), q.Get("name"), sources.Uploaded, "Uploaded from this PC", body)
	}
	if httpx.IsBodyTooLarge(err) {
		err = sources.ErrTooLarge
	}
	if err != nil {
		sourceError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, s.viewForRequest(r, src))
}

func (s *api) sourceGet(w http.ResponseWriter, r *http.Request) {
	src, err := s.cfg.Sources.Get(r.PathValue("id"))
	if err != nil || (isPairedDeviceRequest(r) && src.IsLocal()) {
		if err == nil {
			err = sources.ErrNotFound
		}
		sourceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, s.viewForRequest(r, src))
}

func (s *api) sourceText(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if isPairedDeviceRequest(r) {
		if src, err := s.cfg.Sources.Get(id); err != nil || src.IsLocal() {
			if err == nil {
				err = sources.ErrNotFound
			}
			sourceError(w, err)
			return
		}
	}
	text, err := s.cfg.Sources.Text(id)
	if err != nil {
		sourceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"text": text})
}

// sourceOriginal sends the stored file as a download, never to be shown by the browser: whatever type it claims, it
// is an attachment with a neutral type, so an uploaded HTML or SVG file never runs on this origin.
func (s *api) sourceOriginal(w http.ResponseWriter, r *http.Request) {
	f, src, err := s.cfg.Sources.Original(r.PathValue("id"))
	if err != nil {
		sourceError(w, err)
		return
	}
	defer f.Close()
	if isPairedDeviceRequest(r) && src.IsLocal() {
		sourceError(w, sources.ErrNotFound)
		return
	}
	w.Header().Set("Content-Type", "application/octet-stream")
	w.Header().Set("Content-Disposition", mime.FormatMediaType("attachment", map[string]string{"filename": asciiName(src.Name)}))
	w.Header().Set("Content-Length", strconv.FormatInt(src.Size, 10))
	_, _ = io.Copy(w, f)
}

// asciiName is the download name with anything outside printable ASCII replaced, so no header trick is possible.
func asciiName(name string) string {
	out := []rune(name)
	for i, r := range out {
		if r < ' ' || r > '~' || r == '"' || r == '\\' {
			out[i] = '_'
		}
	}
	return string(out)
}

func (s *api) sourceKeep(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if isPairedDeviceRequest(r) {
		if existing, err := s.cfg.Sources.Get(id); err != nil || existing.IsLocal() {
			if err == nil {
				err = sources.ErrNotFound
			}
			sourceError(w, err)
			return
		}
	}
	var body struct{ Keep bool }
	if !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	src, err := s.cfg.Sources.SetKeep(id, body.Keep)
	if err != nil {
		sourceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, s.viewForRequest(r, src))
}

func (s *api) sourceDelete(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if isPairedDeviceRequest(r) {
		if existing, err := s.cfg.Sources.Get(id); err != nil || existing.IsLocal() {
			if err == nil {
				err = sources.ErrNotFound
			}
			sourceError(w, err)
			return
		}
	}
	if err := s.cfg.Sources.Delete(id); err != nil {
		sourceError(w, err)
		return
	}
	if s.cfg.Knowledge != nil {
		_ = s.cfg.Knowledge.PurgeSourceItem(id)
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *api) sourceSettings(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.cfg.Sources.Settings())
}

func (s *api) sourceSetSettings(w http.ResponseWriter, r *http.Request) {
	var body struct {
		ForgetDays int `json:"forget_days"`
	}
	if !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	if err := s.cfg.Sources.SetSettings(sources.Settings{ForgetDays: body.ForgetDays}); err != nil {
		sourceError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, s.cfg.Sources.Settings())
}

// sourceError maps the store's errors to answers; anything else is logged and answered without its details.
func sourceError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, sources.ErrNotFound):
		writeError(w, http.StatusNotFound, "not_found", "This source does not exist.")
	case errors.Is(err, sources.ErrInvalid):
		writeError(w, http.StatusBadRequest, "invalid", "Give a file name, or 0 or 90 days.")
	case errors.Is(err, sources.ErrTooLarge):
		writeError(w, http.StatusRequestEntityTooLarge, "too_large", "A file can be 50 MiB at most.")
	case errors.Is(err, sources.ErrFull):
		writeError(w, http.StatusConflict, "full", "There are 2000 sources. Delete some first.")
	case errors.Is(err, sources.ErrUnsupportedSettingsVersion):
		writeError(w, http.StatusConflict, "unsupported_settings_version", "Sources settings file uses a newer schema version and cannot be overwritten.")
	case errors.Is(err, extract.ErrPasswordProtected):
		writeError(w, http.StatusBadRequest, "password_protected", "Password-protected file.")
	case errors.Is(err, extract.ErrZipBomb):
		writeError(w, http.StatusBadRequest, "unsafe_archive", "Archive exceeds safe decompression limits.")
	default:
		log.Printf("sources: %v", err)
		writeError(w, http.StatusInternalServerError, "store", "tona-app could not save the source.")
	}
}
