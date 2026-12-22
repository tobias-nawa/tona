// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

// memoryBodyMax bounds one request body of the project memory routes; the engine applies the real limit of an entry.
const memoryBodyMax = 64 << 10

var (
	memoryKeyRe  = regexp.MustCompile(`^[A-Za-z0-9_-]{1,128}$`)
	memoryKinds  = map[string]bool{"rule": true, "decision": true, "fact": true, "dead_end": true}
	memoryReason = map[string]bool{"secret": true, "too_long": true, "empty": true}
)

func (s *api) memoryRoutes(r RouteRegistrar) {
	r.HandleDesktop("GET /api/memory/projects", s.getMemoryProjects)
	r.HandleDesktop("PUT /api/memory/default", s.putMemoryDefault)
	r.HandleDesktop("GET /api/memory/projects/{key}", s.getMemoryProject)
	r.HandleDesktop("PUT /api/memory/projects/{key}", s.putMemoryProject)
	r.HandleDesktop("DELETE /api/memory/projects/{key}", s.deleteMemoryProject)
	r.HandleDesktop("POST /api/memory/projects/{key}/entries", s.postMemoryEntry)
	r.HandleDesktop("PATCH /api/memory/projects/{key}/entries/{id}", s.patchMemoryEntry)
	r.HandleDesktop("DELETE /api/memory/projects/{key}/entries/{id}", s.deleteMemoryEntry)
	r.HandleDesktop("POST /api/memory/projects/{key}/preview", s.postMemoryPreview)
	r.HandleDesktop("POST /api/memory/projects/{key}/adopt", s.postMemoryAdopt)
}

// memoryTarget checks the engine and the project key of a request. Entries are user data: the key never reaches the
// engine unless it is plain, so a path cannot be bent.
func (s *api) memoryTarget(w http.ResponseWriter, r *http.Request, needKey bool) (string, bool) {
	if s.cfg.Engine == nil {
		writeError(w, http.StatusServiceUnavailable, "engine_offline", "Start the Tona engine to see the project memory.")
		return "", false
	}
	if !needKey {
		return "", true
	}
	key := r.PathValue("key")
	if !memoryKeyRe.MatchString(key) || key == "default" {
		writeError(w, http.StatusBadRequest, "invalid_request", "This project is not known.")
		return "", false
	}
	return key, true
}

func memoryEntryID(w http.ResponseWriter, r *http.Request) (string, bool) {
	id := r.PathValue("id")
	if !memoryKeyRe.MatchString(id) {
		writeError(w, http.StatusBadRequest, "invalid_request", "This entry is not known.")
		return "", false
	}
	return id, true
}

// writeMemoryError turns an engine failure into the answer the page acts on. A 422 carries the reason the engine gave.
func writeMemoryError(w http.ResponseWriter, err error) {
	var me *engine.MemoryError
	switch {
	case errors.Is(err, engine.ErrNotRunning):
		writeError(w, http.StatusServiceUnavailable, "engine_offline", "The Tona engine is not running.")
	case errors.Is(err, engine.ErrBusy):
		writeError(w, http.StatusServiceUnavailable, "engine_busy", "The Tona engine is busy right now.")
	case errors.As(err, &me):
		writeMemoryStatus(w, me)
	default:
		writeError(w, http.StatusBadGateway, "engine_error", "The project memory could not be reached.")
	}
}

func writeMemoryStatus(w http.ResponseWriter, me *engine.MemoryError) {
	switch me.Status {
	case http.StatusUnprocessableEntity:
		reason := me.Reason
		if !memoryReason[reason] {
			reason = "refused"
		}
		writeJSON(w, http.StatusUnprocessableEntity, map[string]string{
			"error": "entry_refused", "reason": reason, "message": "This entry was not saved.",
		})
	case http.StatusNotFound:
		writeError(w, http.StatusNotFound, "not_found", "This project or entry no longer exists.")
	case http.StatusMethodNotAllowed, http.StatusNotImplemented:
		writeError(w, http.StatusNotImplemented, "memory_unavailable", "This engine has no project memory yet. Update Tona.")
	case http.StatusServiceUnavailable:
		writeError(w, http.StatusServiceUnavailable, "engine_loading", "The Tona engine is still loading.")
	case http.StatusBadRequest, http.StatusConflict, http.StatusRequestEntityTooLarge:
		writeError(w, me.Status, "memory_rejected", "The project memory did not accept this change.")
	default:
		writeError(w, http.StatusBadGateway, "engine_error", "The project memory could not be reached.")
	}
}

func (s *api) getMemoryProjects(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.memoryTarget(w, r, false); !ok {
		return
	}
	list, err := s.cfg.Engine.MemoryProjects(r.Context())
	if err != nil {
		if engine.IsMemoryStatus(err, http.StatusNotFound) {
			writeError(w, http.StatusNotImplemented, "memory_unavailable", "This engine has no project memory yet. Update Tona.")
			return
		}
		writeMemoryError(w, err)
		return
	}
	rows := make([]memoryProjectRow, 0, len(list.Projects))
	for _, p := range list.Projects {
		rows = append(rows, memoryProjectRow{MemoryProject: p, FolderMissing: folderMissing(p.Path)})
	}
	out := map[string]any{"default_enabled": list.DefaultEnabled, "projects": rows}
	if list.LookbackEnabled != nil {
		out["lookback_enabled"] = *list.LookbackEnabled
	}
	writeJSON(w, http.StatusOK, out)
}

func (s *api) putMemoryDefault(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.memoryTarget(w, r, false); !ok {
		return
	}
	var req struct {
		Enabled *bool `json:"enabled"`
	}
	if !readJSONMax(w, r, &req, memoryBodyMax) {
		return
	}
	if req.Enabled == nil {
		writeError(w, http.StatusBadRequest, "invalid_request", "Say whether the memory is on or off.")
		return
	}
	if err := s.cfg.Engine.MemorySetDefault(r.Context(), *req.Enabled); err != nil {
		writeMemoryError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"default_enabled": *req.Enabled})
}

// memoryProjectRow adds what only this computer can tell: the folder of the project is gone (moved or renamed).
type memoryProjectRow struct {
	engine.MemoryProject
	FolderMissing bool `json:"folder_missing"`
}

// folderMissing is true only for an absolute path that stat reports as not existing; a path that cannot be told
// (no path, a permission error) is not called missing, so nothing is offered for a project that may still be there.
func folderMissing(p string) bool {
	if p == "" || !filepath.IsAbs(p) {
		return false
	}
	_, err := os.Stat(p)
	return errors.Is(err, os.ErrNotExist)
}

func (s *api) getMemoryProject(w http.ResponseWriter, r *http.Request) {
	key, ok := s.memoryTarget(w, r, true)
	if !ok {
		return
	}
	detail, err := s.cfg.Engine.MemoryGet(r.Context(), key)
	if err != nil {
		writeMemoryError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *api) putMemoryProject(w http.ResponseWriter, r *http.Request) {
	key, ok := s.memoryTarget(w, r, true)
	if !ok {
		return
	}
	var req struct {
		Enabled *bool `json:"enabled"`
	}
	if !readJSONMax(w, r, &req, memoryBodyMax) {
		return
	}
	if req.Enabled == nil {
		writeError(w, http.StatusBadRequest, "invalid_request", "Say whether the memory is on or off.")
		return
	}
	if err := s.cfg.Engine.MemorySetEnabled(r.Context(), key, *req.Enabled); err != nil {
		writeMemoryError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"enabled": *req.Enabled})
}

func (s *api) deleteMemoryProject(w http.ResponseWriter, r *http.Request) {
	key, ok := s.memoryTarget(w, r, true)
	if !ok {
		return
	}
	if err := s.cfg.Engine.MemoryDeleteAll(r.Context(), key); err != nil {
		writeMemoryError(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *api) postMemoryEntry(w http.ResponseWriter, r *http.Request) {
	key, ok := s.memoryTarget(w, r, true)
	if !ok {
		return
	}
	var req struct {
		Kind string `json:"kind"`
		Text string `json:"text"`
	}
	if !readJSONMax(w, r, &req, memoryBodyMax) {
		return
	}
	req.Text = strings.TrimSpace(req.Text)
	if !memoryKinds[req.Kind] {
		writeError(w, http.StatusBadRequest, "invalid_request", "Pick rule, decision, fact, or dead end.")
		return
	}
	if req.Text == "" {
		writeMemoryStatus(w, &engine.MemoryError{Status: http.StatusUnprocessableEntity, Reason: "empty"})
		return
	}
	if err := s.cfg.Engine.MemoryAdd(r.Context(), key, req.Kind, req.Text); err != nil {
		writeMemoryError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, map[string]bool{"ok": true})
}

func (s *api) patchMemoryEntry(w http.ResponseWriter, r *http.Request) {
	key, ok := s.memoryTarget(w, r, true)
	if !ok {
		return
	}
	id, ok := memoryEntryID(w, r)
	if !ok {
		return
	}
	var req struct {
		Text     *string `json:"text"`
		Strength string  `json:"strength"`
	}
	if !readJSONMax(w, r, &req, memoryBodyMax) {
		return
	}
	var err error
	switch {
	case req.Text != nil && req.Strength == "":
		text := strings.TrimSpace(*req.Text)
		if text == "" {
			writeMemoryStatus(w, &engine.MemoryError{Status: http.StatusUnprocessableEntity, Reason: "empty"})
			return
		}
		err = s.cfg.Engine.MemoryEditText(r.Context(), key, id, text)
	case req.Text == nil && req.Strength == "sure":
		err = s.cfg.Engine.MemoryMakeSure(r.Context(), key, id)
	default:
		writeError(w, http.StatusBadRequest, "invalid_request", "Send a new text, or make the entry firm.")
		return
	}
	if err != nil {
		writeMemoryError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *api) deleteMemoryEntry(w http.ResponseWriter, r *http.Request) {
	key, ok := s.memoryTarget(w, r, true)
	if !ok {
		return
	}
	id, ok := memoryEntryID(w, r)
	if !ok {
		return
	}
	if err := s.cfg.Engine.MemoryDelete(r.Context(), key, id); err != nil {
		writeMemoryError(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *api) postMemoryPreview(w http.ResponseWriter, r *http.Request) {
	key, ok := s.memoryTarget(w, r, true)
	if !ok {
		return
	}
	var req struct {
		Text string `json:"text"`
	}
	if !readJSONMax(w, r, &req, memoryBodyMax) {
		return
	}
	res, err := s.cfg.Engine.MemoryPreviewFor(r.Context(), key, strings.TrimSpace(req.Text))
	if err != nil {
		writeMemoryError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *api) postMemoryAdopt(w http.ResponseWriter, r *http.Request) {
	key, ok := s.memoryTarget(w, r, true)
	if !ok {
		return
	}
	var req struct {
		From string `json:"from"`
	}
	if !readJSONMax(w, r, &req, memoryBodyMax) {
		return
	}
	if !memoryKeyRe.MatchString(req.From) || req.From == key {
		writeError(w, http.StatusBadRequest, "invalid_request", "Pick another project to take over.")
		return
	}
	if err := s.cfg.Engine.MemoryAdopt(r.Context(), key, req.From); err != nil {
		writeMemoryError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}
