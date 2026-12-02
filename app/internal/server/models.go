package server

import (
	"errors"
	"log"
	"net/http"

	"github.com/tobias-nawa/tona/app/internal/modelctl"
)

func (s *api) modelRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/models", s.sessions.require(s.modelList))
	mux.HandleFunc("GET /api/models/install", s.sessions.require(s.modelJob))
	mux.HandleFunc("POST /api/models/install", s.sessions.require(s.modelInstall))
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
