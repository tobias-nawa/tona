// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"log"
	"net/http"

	"github.com/tobias-nawa/tona/app/internal/chats"
)

func (s *api) chatRoutes(r RouteRegistrar) {
	r.Handle("GET /api/chats", s.listChats)
	r.Handle("POST /api/chats", s.createChat)
	r.Handle("GET /api/chats/{id}", s.getChat)
	r.Handle("PATCH /api/chats/{id}", s.renameChat)
	r.Handle("DELETE /api/chats/{id}", s.deleteChat)
	r.HandleStream("POST /api/chats/{id}/messages", s.sendMessage)
	r.HandleStream("POST /api/chats/{id}/compact", s.compactChat)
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
		c = filterChatForPairedDevice(c)
	}
	writeJSON(w, http.StatusOK, c)
}

func filterChatForPairedDevice(c chats.Chat) chats.Chat {
	c.Title = syncChatTitle(c)
	msgs := make([]chats.Message, 0, len(c.Messages))
	for _, m := range c.Messages {
		if m.IsLocal() {
			continue
		}
		if len(m.Attachments) > 0 {
			atts := make([]chats.Attachment, 0, len(m.Attachments))
			for _, att := range m.Attachments {
				if att.Scope != chats.ScopeLocal {
					atts = append(atts, att)
				}
			}
			m.Attachments = atts
		}
		msgs = append(msgs, m)
	}
	c.Messages = msgs
	return c
}

func (s *api) renameChat(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Title string `json:"title"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	m, err := s.cfg.Chats.Rename(r.PathValue("id"), body.Title)
	if err != nil {
		storeError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, m)
}

func (s *api) deleteChat(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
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
