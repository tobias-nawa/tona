// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

func (s *api) scopeRoutes(r RouteRegistrar) {
	r.HandleDesktop("PATCH /api/chats/{id}/messages/{index}/scope", s.setChatMessageScope)
	r.HandleDesktop("PATCH /api/sources/{id}/scope", s.requireSources(s.setSourceScope))
	r.HandleDesktop("PATCH /api/documents/{id}/scope", s.setDocumentScope)
	r.HandleDesktop("PATCH /api/notes/scope", s.setNoteScope)
}

func (s *api) setChatMessageScope(w http.ResponseWriter, r *http.Request) {
	chatID := r.PathValue("id")
	idx, err := strconv.Atoi(r.PathValue("index"))
	if err != nil || idx < 0 {
		writeError(w, http.StatusBadRequest, "invalid", "Give a valid message index.")
		return
	}
	var body struct {
		Scope           string `json:"scope"`
		AttachmentIndex *int   `json:"attachment_index,omitempty"`
		// Expect pins the message the client rendered; without it the index alone decides (older clients).
		Expect *struct {
			Role string `json:"role"`
			Time string `json:"time"`
		} `json:"expect,omitempty"`
	}
	if !readJSONMax(w, r, &body, 2<<10) {
		return
	}
	var expect *chats.Identity
	if body.Expect != nil {
		ts, perr := time.Parse(time.RFC3339Nano, body.Expect.Time)
		if perr != nil || body.Expect.Role == "" {
			writeError(w, http.StatusBadRequest, "invalid", "Give expect.role and expect.time (RFC 3339).")
			return
		}
		expect = &chats.Identity{Role: body.Expect.Role, Time: ts}
	}
	if body.AttachmentIndex != nil {
		s.setChatAttachmentScope(w, chatID, idx, *body.AttachmentIndex, body.Scope, expect)
		return
	}
	msg, err := s.cfg.Chats.SetMessageScopeIf(chatID, idx, body.Scope, expect)
	if err != nil {
		scopeChatError(w, err)
		return
	}
	if msg.Scope == chats.ScopeLocal {
		msg = s.localizeMessageAttachments(chatID, idx, msg)
	}
	if s.cfg.Knowledge != nil {
		_ = s.cfg.Knowledge.SyncChat(chatID)
	}
	writeJSON(w, http.StatusOK, map[string]any{"message": msg, "scope": msg.EffectiveScope()})
}

// localizeMessageAttachments carries a message's local scope to its attachments and their sources, so an inline
// image stays out of the shared source list, /media, and the agent tools that a paired device reaches.
func (s *api) localizeMessageAttachments(chatID string, msgIdx int, msg chats.Message) chats.Message {
	for i := range msg.Attachments {
		updated, err := s.cfg.Chats.SetAttachmentScopeIf(chatID, msgIdx, i, chats.ScopeLocal, &chats.Identity{Role: msg.Role, Time: msg.Time})
		if err != nil {
			continue
		}
		msg.Attachments[i] = updated
		s.localizeAttachmentSource(chatID, updated)
	}
	return msg
}

// localizeAttachmentSource makes a chat's source local unless a note or another chat also uses it.
func (s *api) localizeAttachmentSource(chatID string, att chats.Attachment) {
	if att.SourceID == "" || s.cfg.Sources == nil {
		return
	}
	src, err := s.cfg.Sources.Get(att.SourceID)
	if err != nil || !src.VisibleTo(chatID) || src.IsLocal() {
		return
	}
	for _, u := range src.UsedIn {
		if u.Kind != "chat" || u.Ref != chatID {
			return
		}
	}
	if _, err := s.cfg.Sources.SetScope(att.SourceID, sources.ScopeLocal, chatID); err != nil {
		return
	}
	if s.cfg.Knowledge != nil {
		_ = s.cfg.Knowledge.PurgeSourceItem(att.SourceID)
	}
}

func (s *api) setChatAttachmentScope(w http.ResponseWriter, chatID string, msgIdx, attIdx int, scope string, expect *chats.Identity) {
	att, err := s.cfg.Chats.SetAttachmentScopeIf(chatID, msgIdx, attIdx, scope, expect)
	if err != nil {
		scopeChatError(w, err)
		return
	}
	if att.SourceID != "" && s.cfg.Sources != nil {
		if src, err := s.cfg.Sources.Get(att.SourceID); err == nil && src.VisibleTo(chatID) {
			_, _ = s.cfg.Sources.SetScope(att.SourceID, att.Scope, chatID)
			if att.Scope == sources.ScopeLocal && s.cfg.Knowledge != nil {
				_ = s.cfg.Knowledge.PurgeSourceItem(att.SourceID)
			}
		}
	}
	if s.cfg.Knowledge != nil {
		_ = s.cfg.Knowledge.SyncChat(chatID)
	}
	writeJSON(w, http.StatusOK, map[string]any{"attachment": att, "scope": att.Scope})
}

func scopeChatError(w http.ResponseWriter, err error) {
	if errors.Is(err, chats.ErrMessageChanged) {
		writeError(w, http.StatusConflict, "message_changed", "The chat changed. Reload it and try again.")
		return
	}
	if errors.Is(err, chats.ErrInvalid) {
		writeError(w, http.StatusBadRequest, "invalid", "Scope must be shared or local.")
		return
	}
	storeError(w, err)
}

func (s *api) setSourceScope(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Scope      string `json:"scope"`
		ScopeOwner string `json:"scope_owner,omitempty"`
	}
	if !readJSONMax(w, r, &body, 2<<10) {
		return
	}
	src, err := s.cfg.Sources.SetScope(r.PathValue("id"), body.Scope, body.ScopeOwner)
	if err != nil {
		if errors.Is(err, sources.ErrInvalid) {
			writeError(w, http.StatusBadRequest, "invalid", "Scope must be shared or local.")
			return
		}
		sourceError(w, err)
		return
	}
	if src.IsLocal() && s.cfg.Knowledge != nil {
		_ = s.cfg.Knowledge.PurgeSourceItem(src.ID)
	}
	writeJSON(w, http.StatusOK, s.view(src))
}

func (s *api) setDocumentScope(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	var body struct {
		Scope      string `json:"scope"`
		ScopeOwner string `json:"scope_owner,omitempty"`
	}
	if !readJSONMax(w, r, &body, 2<<10) {
		return
	}
	doc, err := s.cfg.Documents.SetScope(r.PathValue("id"), body.Scope, body.ScopeOwner)
	if err != nil {
		if errors.Is(err, documents.ErrInvalidScope) {
			writeError(w, http.StatusBadRequest, "invalid", "Scope must be shared or local.")
			return
		}
		writeDocError(w, err)
		return
	}
	if doc.IsLocal() {
		if s.cfg.Schedule != nil {
			_ = s.cfg.Schedule.DeleteDocumentDeadline("doc:" + doc.ID)
		}
		if s.cfg.Knowledge != nil {
			_ = s.cfg.Knowledge.PurgeDocument(doc.ID)
		}
		if s.cfg.Todos != nil {
			_ = s.cfg.Todos.PurgeVirtualSource(todos.SourceDoc, doc.ID)
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"document": doc})
}

func (s *api) setNoteScope(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Path  string `json:"path,omitempty"`
		Scope string `json:"scope"`
	}
	if !readJSONMax(w, r, &body, 4<<10) {
		return
	}
	path := strings.TrimSpace(r.URL.Query().Get("path"))
	if path == "" {
		path = strings.TrimSpace(body.Path)
	}
	pg, err := s.cfg.Notes.SetScope(path, body.Scope)
	if err == nil && pg.Scope == "local" {
		if s.cfg.Knowledge != nil {
			_ = s.cfg.Knowledge.PurgeNote(pg.Path)
		}
		if s.cfg.Todos != nil {
			_ = s.cfg.Todos.PurgeVirtualSource(todos.SourceNote, pg.Path)
		}
	}
	reply(w, http.StatusOK, pg, err)
}

// filterLocalLedger excludes local-scoped sessions, entries, and references to local sources, documents, or notes from the shared graph (#606, #1077).
func (s *api) filterLocalLedger(resp engine.LedgerResponse) engine.LedgerResponse {
	blocked := s.collectLocalRefs()
	blockedSessions, blockedPrefixes := s.collectLocalSessions()
	out := resp
	out.Sessions = make([]engine.LedgerSession, 0, len(resp.Sessions))
	for _, sess := range resp.Sessions {
		if isBlockedSessionID(strings.TrimSpace(sess.SessionID), blockedSessions, blockedPrefixes) {
			continue
		}
		filtered := make([]engine.LedgerEntry, 0, len(sess.Entries))
		for _, e := range sess.Entries {
			if isEntryLocalOrBlocked(e, blocked) {
				continue
			}
			filtered = append(filtered, e)
		}
		if len(filtered) > 0 || len(sess.Entries) == 0 {
			sess.Entries = filtered
			out.Sessions = append(out.Sessions, sess)
		}
	}
	return out
}

func isBlockedSessionID(id string, exact map[string]bool, prefixes []string) bool {
	if exact[id] {
		return true
	}
	for _, p := range prefixes {
		if strings.HasPrefix(id, p) {
			return true
		}
	}
	return false
}

func (s *api) collectLocalSessions() (map[string]bool, []string) {
	blocked := map[string]bool{}
	var prefixes []string
	if s.cfg.Chats != nil {
		for _, meta := range s.cfg.Chats.List() {
			if c, err := s.cfg.Chats.Get(meta.ID); err == nil && chatContainsLocal(c, s.cfg.Sources) {
				blocked["tona-chat-"+meta.ID] = true
				blocked["tona-doc-"+meta.ID] = true
			}
		}
	}
	if s.cfg.Notes != nil {
		for _, p := range s.cfg.Notes.LocalPaths() {
			sid := agent.NotesSessionID(p)
			blocked[sid] = true
			blocked["tona-todos-"+sid] = true
			prefixes = append(prefixes, "tona-todos-"+sid+"-")
		}
	}
	if s.cfg.Documents != nil {
		for _, id := range s.cfg.Documents.LocalIDs() {
			blocked["tona-doc-"+id] = true
			blocked["tona-todos-doc:"+id] = true
		}
	}
	if s.cfg.Todos != nil {
		for _, id := range s.cfg.Todos.LocalIDs() {
			blocked["tona-todos-"+id] = true
		}
	}
	return blocked, prefixes
}

func (s *api) collectLocalRefs() map[string]bool {
	blocked := map[string]bool{}
	add := func(v string) {
		v = strings.ToLower(strings.TrimSpace(strings.ReplaceAll(v, "\\", "/")))
		if v != "" {
			blocked[v] = true
			blocked[strings.ToLower(filepath.Base(v))] = true
		}
	}
	if s.cfg.Sources != nil {
		for _, ref := range s.cfg.Sources.LocalNames() {
			add(ref)
		}
	}
	if s.cfg.Documents != nil {
		for _, ref := range s.cfg.Documents.LocalIdentifiers() {
			add(ref)
		}
	}
	if s.cfg.Notes != nil {
		for _, p := range s.cfg.Notes.LocalPaths() {
			add(p)
			add(p + ".md")
		}
	}
	return blocked
}

func isEntryLocalOrBlocked(e engine.LedgerEntry, blocked map[string]bool) bool {
	if strings.EqualFold(strings.TrimSpace(e.Scope), "local") {
		return true
	}
	if len(blocked) == 0 {
		return false
	}
	for _, f := range collectEntryFiles(e) {
		norm := strings.ToLower(strings.ReplaceAll(f, "\\", "/"))
		if blocked[norm] || blocked[strings.ToLower(filepath.Base(norm))] {
			return true
		}
	}
	return false
}
