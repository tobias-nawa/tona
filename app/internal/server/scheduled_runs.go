// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"net/http"
	"time"

	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/schedule"
)

func (s *api) scheduledRunRoutes(r RouteRegistrar) {
	r.HandleDesktop("POST /api/scheduled/approval", s.resolveScheduleApproval)
	r.HandleDesktop("GET /api/scheduled/{id}/runs", s.listScheduleRuns)
	// A run is a long model request: streaming registration clears the write deadline and makes a restore answer 409.
	r.HandleDesktopStream("POST /api/scheduled/{id}/run", s.runScheduledJobNow)
	r.HandleDesktop("POST /api/scheduled/{id}/runs/{run_id}/undo", s.undoScheduledRun)
}

type runRecordDTO struct {
	RunID        string `json:"run_id"`
	JobID        string `json:"job_id"`
	StartedAt    string `json:"started_at"`
	StartedLabel string `json:"started_label"`
	FinishedAt   string `json:"finished_at"`
	Model        string `json:"model,omitempty"`
	DurationMS   int64  `json:"duration_ms"`
	Status       string `json:"status"`
	Summary      string `json:"summary"`
	ResultRef    string `json:"result_ref,omitempty"`
	UndoneAt     string `json:"undone_at,omitempty"`
	CanUndo      bool   `json:"can_undo"`
}

func toRunDTO(r schedule.RunRecord, now time.Time) runRecordDTO {
	local := r.StartedAt.In(now.Location())
	dto := runRecordDTO{
		RunID:        r.RunID,
		JobID:        r.JobID,
		StartedAt:    r.StartedAt.UTC().Format(time.RFC3339),
		StartedLabel: schedule.FormatWhenDate(local, now) + ", " + local.Format("15:04"),
		FinishedAt:   r.FinishedAt.UTC().Format(time.RFC3339),
		Model:        r.Model,
		DurationMS:   r.DurationMS,
		Status:       r.Status,
		Summary:      r.Summary,
		ResultRef:    r.ResultRef,
		CanUndo:      r.CanUndo,
	}
	if !r.UndoneAt.IsZero() {
		dto.UndoneAt = r.UndoneAt.UTC().Format(time.RFC3339)
	}
	return dto
}

func (s *api) resolveScheduleApproval(w http.ResponseWriter, r *http.Request) {
	var body struct {
		ID    string `json:"id"`
		Allow bool   `json:"allow"`
	}
	if !readJSONMax(w, r, &body, 2<<10) {
		return
	}
	if s.cfg.ScheduleApprovals == nil || !s.cfg.ScheduleApprovals.Resolve(body.ID, body.Allow) {
		writeError(w, http.StatusNotFound, "not_found", "This schedule approval is no longer open.")
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *api) listScheduleRuns(w http.ResponseWriter, r *http.Request) {
	if !s.requireSchedule(w) {
		return
	}
	runs, err := s.cfg.Schedule.ListRuns(r.PathValue("id"), 50)
	if err != nil {
		writeScheduleError(w, err)
		return
	}
	now := time.Now()
	out := make([]runRecordDTO, 0, len(runs))
	for _, rec := range runs {
		out = append(out, toRunDTO(rec, now))
	}
	used, _ := s.cfg.Schedule.CountAgentRunsOnDay(now)
	writeJSON(w, http.StatusOK, map[string]any{
		"runs":             out,
		"daily_runs_used":  used,
		"daily_runs_limit": schedule.MaxAgentRunsPerDay,
	})
}

func (s *api) runScheduledJobNow(w http.ResponseWriter, r *http.Request) {
	if !s.requireSchedule(w) {
		return
	}
	if s.cfg.JobExecutor == nil {
		writeError(w, http.StatusServiceUnavailable, "unavailable", "Agent job execution is not configured.")
		return
	}
	job, err := s.cfg.Schedule.Get(r.PathValue("id"))
	if err != nil {
		writeScheduleError(w, err)
		return
	}
	updated, rec, err := s.cfg.JobExecutor.RunJob(r.Context(), job)
	if errors.Is(err, schedule.ErrDailyCap) {
		writeError(w, http.StatusTooManyRequests, "daily_cap", "Daily limit of 20 agent job runs reached.")
		return
	}
	if err != nil {
		writeScheduleError(w, err)
		return
	}
	now := time.Now()
	writeJSON(w, http.StatusOK, map[string]any{
		"item": toScheduledDTO(updated, now),
		"run":  toRunDTO(rec, now),
	})
}

func (s *api) undoScheduledRun(w http.ResponseWriter, r *http.Request) {
	if !s.requireSchedule(w) {
		return
	}
	rec, err := s.cfg.Schedule.UndoRun(r.PathValue("id"), r.PathValue("run_id"), func(snap schedule.UndoSnapshot) error {
		return schedule.UndoNoteChanges(s.cfg.Notes, snap)
	})
	if err != nil {
		switch {
		case errors.Is(err, schedule.ErrAlreadyUndone):
			writeError(w, http.StatusConflict, "already_undone", "This run was already undone.")
		case errors.Is(err, notes.ErrConflict):
			writeError(w, http.StatusConflict, "changed_since_run", "Notes changed since this run, so it cannot be undone.")
		case errors.Is(err, schedule.ErrNotUndoable):
			writeError(w, http.StatusBadRequest, "not_undoable", "This run has no recorded changes to undo.")
		default:
			writeScheduleError(w, err)
		}
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"run": toRunDTO(rec, time.Now())})
}
