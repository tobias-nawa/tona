// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"errors"
	"log"
	"net/http"
	"regexp"

	"github.com/tobias-nawa/tona/app/internal/modelctl"
)

var taskPattern = regexp.MustCompile(`^[a-z0-9_-]{0,40}$`)

func (s *api) modelRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/models", s.sessions.require(s.modelList))
	mux.HandleFunc("GET /api/models/recommend", s.sessions.require(s.modelRecommend))
	mux.HandleFunc("GET /api/models/install", s.sessions.require(s.modelJob))
	mux.HandleFunc("POST /api/models/install", s.sessions.require(s.modelInstall))
	mux.HandleFunc("POST /api/models/use", s.sessions.require(s.modelUse))
}

// controlOff answers when this tona-app was started without a tona program: the CLI is the way then.
func (s *api) models(w http.ResponseWriter) *modelctl.Controller {
	if s.cfg.Models == nil {
		writeError(w, http.StatusNotFound, "control_off",
			"This tona-app was started without control of the engine. Use: tona models get <model>")
	}
	return s.cfg.Models
}

func (s *api) modelList(w http.ResponseWriter, r *http.Request) {
	c := s.models(w)
	if c == nil {
		return
	}
	list, err := c.List(r.Context())
	if err != nil {
		log.Printf("models: %v", err)
		writeError(w, http.StatusBadGateway, "models", "tona could not list the models.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"models": list, "job": c.Job()})
}

func (s *api) modelRecommend(w http.ResponseWriter, r *http.Request) {
	c := s.models(w)
	if c == nil {
		return
	}
	task := r.URL.Query().Get("task")
	if !taskPattern.MatchString(task) {
		writeError(w, http.StatusBadRequest, "bad_task", "That is not a task name.")
		return
	}
	list, err := c.List(r.Context())
	if err != nil {
		log.Printf("models: %v", err)
		writeError(w, http.StatusBadGateway, "models", "tona could not list the models.")
		return
	}
	m, missing := modelctl.RecommendMissing(list, task)
	resp := map[string]any{"missing": missing, "task": task, "job": c.Job()}
	if missing {
		resp["model"] = m
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *api) missingModel(ctx context.Context, task string) (modelctl.Model, bool) {
	if s.cfg.Models == nil {
		return modelctl.Model{}, false
	}
	list, err := s.cfg.Models.List(ctx)
	if err != nil {
		return modelctl.Model{}, false
	}
	return modelctl.RecommendMissing(list, task)
}

func (s *api) modelJob(w http.ResponseWriter, _ *http.Request) {
	if c := s.models(w); c != nil {
		writeJSON(w, http.StatusOK, map[string]any{"job": c.Job()})
	}
}

// modelInstall without "confirm" shows the licence and size of a model (the job ends in needs_confirm); with
// "confirm": true it downloads. The id must be one that tona lists as still to download.
func (s *api) modelInstall(w http.ResponseWriter, r *http.Request) {
	c := s.models(w)
	if c == nil {
		return
	}
	var body struct {
		ID      string `json:"id"`
		Confirm bool   `json:"confirm"`
	}
	if !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	job, err := c.Begin(r.Context(), body.ID, body.Confirm)
	switch {
	case errors.Is(err, modelctl.ErrBusy):
		writeError(w, http.StatusConflict, "busy", "Another model job is still running.")
	case errors.Is(err, modelctl.ErrLicenceFirst):
		writeError(w, http.StatusConflict, "licence_first", "Show the licence first, then confirm within 15 minutes.")
	case errors.Is(err, modelctl.ErrLicenceChanged):
		writeError(w, http.StatusConflict, "licence_changed", "The licence or size changed. Look at it again.")
	case errors.Is(err, modelctl.ErrID):
		writeError(w, http.StatusBadRequest, "bad_id", "That is not a model id.")
	case errors.Is(err, modelctl.ErrUnknown):
		writeError(w, http.StatusNotFound, "unknown_model", "No such model to download.")
	case err != nil:
		log.Printf("models get %q: %v", body.ID, err)
		writeError(w, http.StatusInternalServerError, "control", "tona-app could not run tona.")
	default:
		writeJSON(w, http.StatusAccepted, job)
	}
}

// modelUse switches the engine to an already-installed model via `tona use <id> --yes`.
func (s *api) modelUse(w http.ResponseWriter, r *http.Request) {
	c := s.models(w)
	if c == nil {
		return
	}
	var body struct {
		ID string `json:"id"`
	}
	if !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	job, err := c.Use(r.Context(), body.ID)
	switch {
	case errors.Is(err, modelctl.ErrBusy):
		writeError(w, http.StatusConflict, "busy", "Another model job is still running.")
	case errors.Is(err, modelctl.ErrID):
		writeError(w, http.StatusBadRequest, "bad_id", "That is not a model id.")
	case errors.Is(err, modelctl.ErrNotInstalled):
		writeError(w, http.StatusNotFound, "not_installed", "That model is not installed on this PC.")
	case err != nil:
		log.Printf("models use %q: %v", body.ID, err)
		writeError(w, http.StatusInternalServerError, "control", "tona-app could not run tona.")
	default:
		writeJSON(w, http.StatusAccepted, job)
	}
}
