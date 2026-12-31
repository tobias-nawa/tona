// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"log"
	"net/http"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func (s *api) chatRoutes(r RouteRegistrar) {
	r.HandleScoped("GET /api/chats", s.listChats)
	r.HandleScoped("POST /api/chats", s.createChat)
	r.HandleScoped("GET /api/chats/{id}", s.getChat)
	r.HandleScoped("PATCH /api/chats/{id}", s.renameChat)
	r.HandleScoped("DELETE /api/chats/{id}", s.deleteChat)
	r.HandleScopedStream("POST /api/chats/{id}/messages", s.sendMessage)
	r.HandleScopedStream("POST /api/chats/{id}/compact", s.compactChat)
}

func (s *api) listChats(w http.ResponseWriter, r *http.Request) {
	metas := s.cfg.Chats.List()
	if !isPairedDeviceRequest(r) {
		writeJSON(w, http.StatusOK, map[string]any{"chats": metas})
		return
	}
	filtered := make([]chats.Meta, 0, len(metas))
	for _, m := range metas {
		c, err := s.cfg.Chats.Get(m.ID)
		if err != nil || chats.IsAllLocal(c) {
			continue
		}
		m.Title = syncChatTitle(c)
		filtered = append(filtered, m)
	}
	writeJSON(w, http.StatusOK, map[string]any{"chats": filtered})
}

func (s *api) createChat(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Title string `json:"title"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	c, err := s.cfg.Chats.Create(body.Title)
	if err != nil {
		storeError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, c)
}

func (s *api) getChat(w http.ResponseWriter, r *http.Request) {
	c, err := s.cfg.Chats.Get(r.PathValue("id"))
	if err != nil {
		storeError(w, err)
		return
	}
	if isPairedDeviceRequest(r) {
		if chats.IsAllLocal(c) {
			storeError(w, chats.ErrNotFound)
			return
		}
		c = s.filterChatForPairedDevice(c)
	}
	writeJSON(w, http.StatusOK, c)
}

func (s *api) attachmentIsLocal(att chats.Attachment) bool {
	if att.Scope == chats.ScopeLocal {
		return true
	}
	if att.SourceID == "" || s.cfg.Sources == nil {
		return false
	}
	src, err := s.cfg.Sources.Get(att.SourceID)
	return err == nil && src.IsLocal()
}

// citationIsLocal reports whether a citation's document or note is local now. The check is live because a scope
// transition does not rewrite stored chats; an unreadable target counts as local so nothing leaks on a store error.
func (s *api) citationIsLocal(c chats.Citation) bool {
	switch c.Kind {
	case "document":
		if s.cfg.Documents == nil {
			return false
		}
		doc, err := s.cfg.Documents.Get(c.ID)
		if err != nil {
			return !errors.Is(err, documents.ErrNotFound)
		}
		return doc.IsLocal()
	case "note":
		return s.cfg.Notes != nil && s.cfg.Notes.IsLocal(c.ID)
	}
	return false
}

// webSourceIsLocal is the live check for a stored web source id.
func (s *api) webSourceIsLocal(ws chats.WebSource) bool {
	if ws.ID == "" || s.cfg.Sources == nil {
		return false
	}
	src, err := s.cfg.Sources.Get(ws.ID)
	if err != nil {
		return !errors.Is(err, sources.ErrNotFound)
	}
	return src.IsLocal()
}

func (s *api) filterChatForPairedDevice(c chats.Chat) chats.Chat {
	c.Title = syncChatTitle(c)
	msgs := make([]chats.Message, 0, len(c.Messages))
	seenLocal := false
	for _, m := range c.Messages {
		if m.IsLocal() {
			seenLocal = true
			continue
		}
		if m.Role == chats.RoleCompact && seenLocal {
			continue
		}
		if len(m.Attachments) > 0 {
			atts := make([]chats.Attachment, 0, len(m.Attachments))
			for _, att := range m.Attachments {
				if s.attachmentIsLocal(att) {
					seenLocal = true
					continue
				}
				atts = append(atts, att)
			}
			m.Attachments = atts
		}
		m.Citations = dropMatching(m.Citations, s.citationIsLocal)
		m.Sources = dropMatching(m.Sources, s.webSourceIsLocal)
		msgs = append(msgs, m)
	}
	c.Messages = msgs
	return c
}

// dropMatching returns the entries for which drop is false; an empty result is nil so the wire shape omits it.
func dropMatching[T any](in []T, drop func(T) bool) []T {
	var out []T
	for _, v := range in {
		if !drop(v) {
			out = append(out, v)
		}
	}
	return out
}

func (s *api) rejectAllLocalChatForPaired(w http.ResponseWriter, r *http.Request, id string) bool {
	if !isPairedDeviceRequest(r) {
		return false
	}
	c, err := s.cfg.Chats.Get(id)
	if err != nil {
		storeError(w, err)
		return true
	}
	if chats.IsAllLocal(c) {
		storeError(w, chats.ErrNotFound)
		return true
	}
	return false
}

func (s *api) renameChat(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if s.rejectAllLocalChatForPaired(w, r, id) {
		return
	}
	var body struct {
		Title string `json:"title"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	m, err := s.cfg.Chats.Rename(id, body.Title)
	if err != nil {
		storeError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, m)
}

// canvasHasHiddenWidget reports whether the chat's canvas holds a widget (live or deleted) that paired devices
// must not see, so deleting the chat from a paired device would destroy host-only content.
func (s *api) canvasHasHiddenWidget(chatID string) bool {
	if s.cfg.Canvas == nil {
		return false
	}
	live, err := s.cfg.Canvas.List(chatID)
	if err != nil {
		return true
	}
	gone, err := s.cfg.Canvas.Deleted(chatID)
	if err != nil {
		return true
	}
	return len(s.filterSharedWidgets(live)) != len(live) || len(s.filterSharedWidgets(gone)) != len(gone)
}

// rejectMixedChatForPaired answers 403 when a paired device would destroy local content by deleting the chat.
func (s *api) rejectMixedChatForPaired(w http.ResponseWriter, r *http.Request, id string) bool {
	if !isPairedDeviceRequest(r) {
		return false
	}
	c, err := s.cfg.Chats.Get(id)
	if err != nil {
		storeError(w, err)
		return true
	}
	if chatContainsLocal(c, s.cfg.Sources) || s.canvasHasHiddenWidget(id) {
		writeError(w, http.StatusForbidden, "desktop_only", "Chats containing local content can only be deleted on the host desktop.")
		return true
	}
	return false
}

func (s *api) deleteChat(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if s.rejectAllLocalChatForPaired(w, r, id) || s.rejectMixedChatForPaired(w, r, id) {
		return
	}
	if err := s.cfg.Chats.Delete(id); err != nil {
		storeError(w, err)
		return
	}
	if s.cfg.Canvas != nil {
		if err := s.cfg.Canvas.DeleteChat(id); err != nil {
			log.Printf("canvas: %v", err) // the chat is gone; its canvas file stays harmlessly
		}
	}
	if s.cfg.Knowledge != nil {
		_ = s.cfg.Knowledge.PurgeChat(id)
	}
	if notice := s.forgetStoredChat(r.Context(), id); notice != "" {
		writeJSON(w, http.StatusOK, map[string]string{"notice": notice})
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// storeError maps the store's errors to answers; anything else is logged and answered without its details, which
// may hold a path.
func storeError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, chats.ErrNotFound):
		writeError(w, http.StatusNotFound, "not_found", "This chat does not exist.")
	case errors.Is(err, chats.ErrTooLarge):
		writeError(w, http.StatusRequestEntityTooLarge, "too_large", "The message or the chat is too long.")
	case errors.Is(err, chats.ErrInvalid):
		writeError(w, http.StatusBadRequest, "invalid", "Give a title of 1 to 120 characters.")
	default:
		log.Printf("chat store: %v", err)
		writeError(w, http.StatusInternalServerError, "store", "tona-app could not save the chat.")
	}
}
