// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"errors"
	"log"
	"net/http"
	"regexp"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/modelctl"
)

var (
	taskPattern  = regexp.MustCompile(`^[a-z0-9_-]{0,40}$`)
	modelPattern = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{0,79}$`)
)

func (s *api) modelRoutes(r RouteRegistrar) {
	r.HandleScoped("GET /api/models", s.modelList)
	r.HandleDesktop("GET /api/models/recommend", s.modelRecommend)
	r.HandleDesktop("GET /api/models/install", s.modelJob)
	r.HandleDesktop("POST /api/models/install", s.modelInstall)
	r.HandleScoped("POST /api/models/use", s.modelUse)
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
	if s.cfg.Models == nil {
		writeJSON(w, http.StatusOK, map[string]any{
			"control": false,
			"models":  s.engineLoadedModels(r.Context()),
		})
		return
	}
	if r.URL.Query().Get("fresh") == "1" {
		// Which model is loaded changes when the engine starts or stops; a list cached before shows the old state.
		s.cfg.Models.InvalidateCache()
	}
	list, err := s.cfg.Models.List(r.Context())
	if err != nil {
		log.Printf("models: %v", err)
		writeError(w, http.StatusBadGateway, "models", "tona could not list the models.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"control": true, "models": chatModels(list), "job": s.cfg.Models.Job()})
}

// chatModels keeps the rows the composer can chat with. The same list serves the install cards, which need every row
// (modelRecommend reads the controller directly), so only this response is filtered.
func chatModels(list []modelctl.Model) []modelctl.Model {
	out := make([]modelctl.Model, 0, len(list))
	for _, m := range list {
		if m.Chat() {
			out = append(out, m)
		}
	}
	return out
}

func (s *api) engineLoadedModels(ctx context.Context) []modelctl.Model {
	if s.cfg.Engine == nil {
		return []modelctl.Model{}
	}
	if listed, err := s.cfg.Engine.ListModels(ctx); err == nil {
		out := make([]modelctl.Model, 0, len(listed))
		for _, m := range listed {
			if m.ID == "" {
				continue
			}
			state := "installed"
			if m.Loaded || m.Active || m.State == "loaded" {
				state = "loaded"
			}
			name := m.DisplayName
			if name == "" {
				name = m.ID
			}
			out = append(out, modelctl.Model{ID: m.ID, Name: name, State: state})
		}
		if len(out) > 0 {
			return out
		}
	}
	if st := s.cfg.Engine.StatusInfo(ctx); st.Model != "" {
		return []modelctl.Model{{ID: st.Model, Name: st.Model, State: "loaded"}}
	}
	return []modelctl.Model{}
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

// modelUse switches the active model in-process via POST /admin/switch when supported (returning 409 coding_active
// if a coding agent is active and force is false) and persists the setting with `tona use <id> --no-restart`,
// falling back to `tona use <id> --yes` on older servers or when the server is not running.
func (s *api) modelUse(w http.ResponseWriter, r *http.Request) {
	var body struct {
		ID    string `json:"id"`
		Model string `json:"model"`
		Force bool   `json:"force"`
	}
	if !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	id := body.ID
	if id == "" {
		id = body.Model
	}
	if !modelPattern.MatchString(id) {
		if s.cfg.Models == nil && s.cfg.Engine == nil {
			s.models(w)
			return
		}
		writeError(w, http.StatusBadRequest, "bad_id", "That is not a model id.")
		return
	}
	if s.cfg.Models != nil {
		if handled := s.checkInstalled(w, r, id); handled {
			return
		}
	}
	if s.cfg.Engine != nil {
		if handled := s.tryLiveSwitch(w, r, id, body.Force); handled {
			return
		}
	}
	c := s.models(w)
	if c == nil {
		return
	}
	s.finishUseCLI(w, r, c, id)
}

func (s *api) checkInstalled(w http.ResponseWriter, r *http.Request, id string) bool {
	list, err := s.cfg.Models.List(r.Context())
	if err != nil {
		return false
	}
	for _, m := range list {
		if m.ID == id {
			if m.State == "loaded" || m.State == "installed" {
				return false
			}
			writeError(w, http.StatusNotFound, "not_installed", "That model is not installed on this PC.")
			return true
		}
	}
	writeError(w, http.StatusNotFound, "not_installed", "That model is not installed on this PC.")
	return true
}

func (s *api) tryLiveSwitch(w http.ResponseWriter, r *http.Request, id string, force bool) bool {
	err := s.cfg.Engine.SwitchModel(r.Context(), id, force)
	var ce *engine.CodingActiveError
	var he *engine.HTTPError
	switch {
	case err == nil:
		if s.cfg.Models != nil {
			if perr := s.cfg.Models.PersistUse(r.Context(), id); perr != nil {
				log.Printf("models use persist %q: %v", id, perr)
			}
		}
		writeJSON(w, http.StatusAccepted, map[string]any{
			"action": "use",
			"id":     id,
			"model":  id,
			"state":  "ok",
			"live":   true,
		})
		return true
	case errors.As(err, &ce):
		resp := map[string]any{
			"error":         "coding_active",
			"message":       "A coding agent is active. Wait for it to finish, or switch now?",
			"coding_active": true,
		}
		if ce.Model != "" {
			resp["coding_model"] = ce.Model
		}
		if ce.Project != "" {
			resp["coding_project"] = ce.Project
		}
		writeJSON(w, http.StatusConflict, resp)
		return true
	case errors.Is(err, engine.ErrSwitchUnsupported), errors.Is(err, engine.ErrNotRunning):
		return false
	case errors.As(err, &he) && he.Status == http.StatusServiceUnavailable:
		log.Printf("live switch %q: %v", id, err)
		writeError(w, http.StatusServiceUnavailable, "switch_failed", he.Message)
		return true
	default:
		log.Printf("live switch %q: %v", id, err)
		return false
	}
}

func (s *api) finishUseCLI(w http.ResponseWriter, r *http.Request, c *modelctl.Controller, id string) {
	job, err := c.Use(r.Context(), id)
	switch {
	case errors.Is(err, modelctl.ErrBusy):
		writeError(w, http.StatusConflict, "busy", "Another model job is still running.")
	case errors.Is(err, modelctl.ErrID):
		writeError(w, http.StatusBadRequest, "bad_id", "That is not a model id.")
	case errors.Is(err, modelctl.ErrNotInstalled):
		writeError(w, http.StatusNotFound, "not_installed", "That model is not installed on this PC.")
	case err != nil:
		log.Printf("models use %q: %v", id, err)
		writeError(w, http.StatusInternalServerError, "control", "tona-app could not run tona.")
	default:
		writeJSON(w, http.StatusAccepted, job)
	}
}
