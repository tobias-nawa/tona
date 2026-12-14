// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/httpx"
)

func (s *api) createDocumentFolder(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	var body struct {
		Path string `json:"path"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	clean, err := s.cfg.Documents.CreateFolder(body.Path)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", err.Error())
		return
	}
	folders, _ := s.cfg.Documents.Folders()
	writeJSON(w, http.StatusCreated, map[string]any{"path": clean, "folders": folders})
}

func (s *api) deleteDocumentFolder(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	path := strings.TrimSpace(r.URL.Query().Get("path"))
	if path == "" {
		var body struct {
			Path string `json:"path"`
		}
		if !httpx.ReadOptionalJSON(w, r, &body, maxBody) {
			return
		}
		path = body.Path
	}
	if err := s.cfg.Documents.DeleteFolder(path); err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", err.Error())
		return
	}
	folders, _ := s.cfg.Documents.Folders()
	writeJSON(w, http.StatusOK, map[string]any{"folders": folders})
}

func (s *api) proposeDocumentReorganize(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	var body struct {
		Instruction string   `json:"instruction"`
		History     []string `json:"history"`
	}
	if !httpx.ReadOptionalJSON(w, r, &body, maxBody) {
		return
	}
	prop, err := s.cfg.Documents.ProposeReorganize(engine.WithScopedSessionID(r.Context(), "tona-doc-reorg", false), body.Instruction, body.History)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not propose folder reorganization.")
		return
	}
	writeJSON(w, http.StatusOK, prop)
}

func (s *api) applyDocumentReorganize(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	var body struct {
		Moves       []documents.ReorgMove `json:"moves"`
		Preferences string                `json:"preferences"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	res, err := s.cfg.Documents.ApplyReorganize(body.Moves, body.Preferences)
	if err != nil {
		writeDocError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *api) undoDocumentReorganize(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	var body struct {
		BatchID string `json:"batch_id"`
	}
	if !httpx.ReadOptionalJSON(w, r, &body, maxBody) {
		return
	}
	res, err := s.cfg.Documents.UndoReorganize(body.BatchID)
	if err != nil {
		writeDocError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}
