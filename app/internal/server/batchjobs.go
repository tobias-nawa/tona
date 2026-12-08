// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"net/http"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/batchjobs"
	"github.com/tobias-nawa/tona/app/internal/engine"
)

func (s *api) batchJobRoutes(mux *http.ServeMux) {
	mux.HandleFunc("POST /api/batch-jobs/preview", s.sessions.require(s.previewBatchJob))
	mux.HandleFunc("GET /api/batch-jobs", s.sessions.require(s.listBatchJobs))
	mux.HandleFunc("POST /api/batch-jobs", s.sessions.require(s.createBatchJob))
	mux.HandleFunc("GET /api/batch-jobs/{id}", s.sessions.require(s.getBatchJob))
	mux.HandleFunc("POST /api/batch-jobs/{id}/pause", s.sessions.require(s.pauseBatchJob))
	mux.HandleFunc("POST /api/batch-jobs/{id}/resume", s.sessions.require(s.resumeBatchJob))
	mux.HandleFunc("POST /api/batch-jobs/{id}/cancel", s.sessions.require(s.cancelBatchJob))
	mux.HandleFunc("POST /api/batch-jobs/{id}/retry", s.sessions.require(s.retryBatchJob))
	mux.HandleFunc("DELETE /api/batch-jobs/{id}", s.sessions.require(s.deleteBatchJob))
}

func (s *api) requireBatchJobs(w http.ResponseWriter) bool {
	if s.cfg.BatchJobs == nil {
		writeError(w, http.StatusServiceUnavailable, "unavailable", "Folder batch jobs are not available.")
		return false
	}
	return true
}

func (s *api) batchProcessor() *batchjobs.Processor {
	if s.cfg.BatchProcessor != nil {
		return s.cfg.BatchProcessor
	}
	if s.cfg.BatchRunner != nil && s.cfg.BatchRunner.Processor != nil {
		return s.cfg.BatchRunner.Processor
	}
	return &batchjobs.Processor{Engine: s.cfg.Engine, Parser: s.cfg.Parser}
}

func (s *api) previewBatchJob(w http.ResponseWriter, r *http.Request) {
	if !s.requireBatchJobs(w) {
		return
	}
	var req batchjobs.PreviewRequest
	if !readJSON(w, r, &req) {
		return
	}
	res, err := s.batchProcessor().Preview(r.Context(), req)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *api) listBatchJobs(w http.ResponseWriter, _ *http.Request) {
	if !s.requireBatchJobs(w) {
		return
	}
	jobs, err := s.cfg.BatchJobs.ListJobs()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store", "Could not load batch jobs.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"jobs": jobs})
}

func (s *api) createBatchJob(w http.ResponseWriter, r *http.Request) {
	if !s.requireBatchJobs(w) {
		return
	}
	var req batchjobs.CreateRequest
	if !readJSON(w, r, &req) {
		return
	}
	job, err := s.cfg.BatchJobs.CreateJob(req)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", err.Error())
		return
	}
	s.cfg.BatchRunner.Wake()
	writeJSON(w, http.StatusCreated, map[string]any{"job": job})
}

func (s *api) getBatchJob(w http.ResponseWriter, r *http.Request) {
	if !s.requireBatchJobs(w) {
		return
	}
	id := strings.TrimSpace(r.PathValue("id"))
	job, err := s.cfg.BatchJobs.GetJob(id)
	if err != nil {
		writeBatchJobErr(w, err)
		return
	}
	statusFilter := strings.TrimSpace(r.URL.Query().Get("status"))
	items, err := s.cfg.BatchJobs.ListItems(id, statusFilter)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store", "Could not load job items.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"job": job, "items": items})
}

func (s *api) pauseBatchJob(w http.ResponseWriter, r *http.Request) {
	if !s.requireBatchJobs(w) {
		return
	}
	job, err := s.cfg.BatchJobs.Pause(strings.TrimSpace(r.PathValue("id")))
	if err != nil {
		writeBatchJobErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"job": job})
}

func (s *api) resumeBatchJob(w http.ResponseWriter, r *http.Request) {
	if !s.requireBatchJobs(w) {
		return
	}
	job, err := s.cfg.BatchJobs.Resume(strings.TrimSpace(r.PathValue("id")))
	if err != nil {
		writeBatchJobErr(w, err)
		return
	}
	s.cfg.BatchRunner.Wake()
	writeJSON(w, http.StatusOK, map[string]any{"job": job})
}

func (s *api) cancelBatchJob(w http.ResponseWriter, r *http.Request) {
	if !s.requireBatchJobs(w) {
		return
	}
	id := strings.TrimSpace(r.PathValue("id"))
	job, err := s.cfg.BatchJobs.Cancel(id)
	if err != nil {
		writeBatchJobErr(w, err)
		return
	}
	if job.EngineJobID != "" && s.cfg.Engine != nil {
		_ = s.cfg.Engine.CancelJob(engine.WithBackgroundContext(r.Context()), job.EngineJobID)
	}
	writeJSON(w, http.StatusOK, map[string]any{"job": job})
}

func (s *api) retryBatchJob(w http.ResponseWriter, r *http.Request) {
	if !s.requireBatchJobs(w) {
		return
	}
	job, err := s.cfg.BatchJobs.RetryFailed(strings.TrimSpace(r.PathValue("id")))
	if err != nil {
		writeBatchJobErr(w, err)
		return
	}
	s.cfg.BatchRunner.Wake()
	writeJSON(w, http.StatusOK, map[string]any{"job": job})
}

func (s *api) deleteBatchJob(w http.ResponseWriter, r *http.Request) {
	if !s.requireBatchJobs(w) {
		return
	}
	id := strings.TrimSpace(r.PathValue("id"))
	if existing, err := s.cfg.BatchJobs.GetJob(id); err == nil && existing.EngineJobID != "" && s.cfg.Engine != nil {
		_ = s.cfg.Engine.CancelJob(engine.WithBackgroundContext(r.Context()), existing.EngineJobID)
	}
	if err := s.cfg.BatchJobs.DeleteJob(id); err != nil {
		writeBatchJobErr(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func writeBatchJobErr(w http.ResponseWriter, err error) {
	if errors.Is(err, batchjobs.ErrNotFound) {
		writeError(w, http.StatusNotFound, "not_found", "Batch job not found.")
		return
	}
	writeError(w, http.StatusInternalServerError, "store", "Batch job store failed.")
}
