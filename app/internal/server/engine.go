// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"log"
	"net/http"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/enginectl"
)

func (s *api) engineRoutes(r RouteRegistrar) {
	r.HandleDesktop("GET /api/engine", s.engineStatus)
	r.HandleDesktop("GET /api/status", s.engineStatus)
	r.HandleScoped("GET /api/engine/state", s.engineState)
	r.HandleDesktop("POST /api/engine/start", s.engineStart)
	r.HandleDesktop("POST /api/engine/stop", s.engineStop)
	r.HandleDesktop("POST /api/engine/yield", s.engineYield)
}

// engineStatus answers the engine's health/status (including coding_active and scheduler state) and, when available, the last job.
func (s *api) engineStatus(w http.ResponseWriter, r *http.Request) {
	st := s.cfg.Engine.StatusInfo(r.Context())
	out := map[string]any{
		"url":           s.cfg.Engine.URL(),
		"status":        st,
		"coding_active": st.CodingActive,
		"control":       false,
	}
	if st.CodingModel != "" {
		out["coding_model"] = st.CodingModel
	}
	if st.CodingProject != "" {
		out["coding_project"] = st.CodingProject
	}
	if st.Scheduler != nil {
		out["scheduler"] = st.Scheduler
	}
	if c := s.cfg.Control; c != nil {
		out["control"] = true
		out["job"] = c.Job()
	}
	writeJSON(w, http.StatusOK, out)
}

// engineState tells a paired device whether the engine on the computer runs. It carries no URL, model, or control
// data: the device only needs to say "not running" in the chat.
func (s *api) engineState(w http.ResponseWriter, r *http.Request) {
	st := s.cfg.Engine.StatusInfo(r.Context())
	writeJSON(w, http.StatusOK, map[string]any{
		"status":  map[string]any{"running": st.Running, "loading": st.Loading},
		"control": false,
	})
}

// engineYield hands GPU ownership back to a waiting coding agent via POST /admin/yield (#67).
func (s *api) engineYield(w http.ResponseWriter, r *http.Request) {
	var body struct{}
	if !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	if s.cfg.Engine == nil {
		writeError(w, http.StatusServiceUnavailable, "engine_down", "The Tona engine is not running.")
		return
	}
	err := s.cfg.Engine.YieldGPU(r.Context())
	switch {
	case err == nil:
		writeJSON(w, http.StatusOK, map[string]any{"status": "yielded"})
	case errors.Is(err, engine.ErrNotRunning):
		writeError(w, http.StatusServiceUnavailable, "engine_down", "The Tona engine is not running.")
	case errors.Is(err, engine.ErrSwitchUnsupported):
		writeError(w, http.StatusNotImplemented, "yield_unsupported", "This engine does not support GPU yield.")
	default:
		log.Printf("engine yield: %v", err)
		writeError(w, http.StatusBadGateway, "engine_error", "Could not return the GPU to the coding agent.")
	}
}

func (s *api) engineStart(w http.ResponseWriter, r *http.Request) {
	var body struct{}
	if readJSONMax(w, r, &body, 1<<10) {
		s.begin(w, "start")
	}
}

// engineStop needs "confirm": true, so that a request that was built by accident does not end running answers.
func (s *api) engineStop(w http.ResponseWriter, r *http.Request) {
	var body struct{ Confirm bool }
	if !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	if !body.Confirm {
		writeError(w, http.StatusBadRequest, "confirm", "Stopping the engine ends running answers. Confirm it.")
		return
	}
	s.begin(w, "stop")
}

func (s *api) begin(w http.ResponseWriter, action string) {
	c := s.cfg.Control
	if c == nil {
		writeError(w, http.StatusNotFound, "control_off",
			"This tona-app was started without control of the engine. Use: tona "+action)
		return
	}
	job, err := c.Begin(action)
	switch {
	case errors.Is(err, enginectl.ErrBusy):
		writeError(w, http.StatusConflict, "busy", "A start or stop is still running.")
	case err != nil:
		log.Printf("engine %s: %v", action, err)
		writeError(w, http.StatusInternalServerError, "control", "tona-app could not run tona "+action+".")
	default:
		writeJSON(w, http.StatusAccepted, job)
	}
}
