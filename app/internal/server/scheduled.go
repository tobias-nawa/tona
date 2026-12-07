// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/schedule"
)

func (s *api) scheduledRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/scheduled", s.sessions.require(s.listScheduled))
	mux.HandleFunc("POST /api/scheduled/parse", s.sessions.require(s.parseScheduled))
	mux.HandleFunc("POST /api/scheduled", s.sessions.require(s.createScheduled))
	mux.HandleFunc("PATCH /api/scheduled/{id}", s.sessions.require(s.updateScheduled))
	mux.HandleFunc("DELETE /api/scheduled/{id}", s.sessions.require(s.deleteScheduled))
	mux.HandleFunc("POST /api/scheduled/{id}/done", s.sessions.require(s.doneScheduled))
	mux.HandleFunc("POST /api/scheduled/{id}/later", s.sessions.require(s.laterScheduled))
	mux.HandleFunc("POST /api/scheduled/{id}/pause", s.sessions.require(s.pauseScheduled))
	mux.HandleFunc("POST /api/scheduled/catch-up/dismiss", s.sessions.require(s.dismissCatchUp))
	s.scheduledRunRoutes(mux)
}

type scheduledItemDTO struct {
	ID                string `json:"id"`
	Title             string `json:"title"`
	Details           string `json:"details,omitempty"`
	Kind              string `json:"kind"`
	Creator           string `json:"creator"`
	CreatorLabel      string `json:"creator_label"`
	RRule             string `json:"rrule,omitempty"`
	WhenLabel         string `json:"when_label"`
	WhenSub           string `json:"when_sub"`
	DueAt             string `json:"due_at,omitempty"`
	DueNow            bool   `json:"due_now"`
	MissedPolicy      string `json:"missed_policy"`
	Paused            bool   `json:"paused"`
	SnoozedUntil      string `json:"snoozed_until,omitempty"`
	LastRunAt         string `json:"last_run_at,omitempty"`
	LastRunLabel      string `json:"last_run_label,omitempty"`
	LastRunSummary    string `json:"last_run_summary,omitempty"`
	LastRunDurationMS int64  `json:"last_run_duration_ms,omitempty"`
	LastRunResultRef  string `json:"last_run_result_ref,omitempty"`
	LastRunStatus     string `json:"last_run_status,omitempty"`
	SourceRef         string `json:"source_ref,omitempty"`
	Model             string `json:"model,omitempty"`
	Reads             string `json:"reads,omitempty"`
	Writes            string `json:"writes,omitempty"`
}

func toScheduledDTO(j schedule.Job, now time.Time) scheduledItemDTO {
	dueLocal := j.DueAt.In(now.Location())
	whenLabel := schedule.FormatWhenDate(dueLocal, now)
	whenSub := fmt.Sprintf("%d:%02d", dueLocal.Hour(), dueLocal.Minute())
	if j.RRule != "" {
		if r, err := schedule.ParseRule(j.RRule); err == nil {
			whenSub = schedule.FormatRule(r, dueLocal)
		}
	}
	dto := scheduledItemDTO{
		ID:                j.ID,
		Title:             j.Title,
		Details:           j.Details,
		Kind:              j.Kind,
		Creator:           j.Creator,
		CreatorLabel:      j.CreatorLabel(),
		RRule:             j.RRule,
		WhenLabel:         whenLabel,
		WhenSub:           whenSub,
		DueNow:            j.IsDue(now),
		MissedPolicy:      j.MissedPolicy,
		Paused:            j.Paused,
		LastRunSummary:    j.LastRunSummary,
		LastRunDurationMS: j.LastRunDurationMS,
		LastRunResultRef:  j.LastRunResultRef,
		LastRunStatus:     j.LastRunStatus,
		SourceRef:         j.SourceRef,
		Model:             j.Model,
		Reads:             j.Permissions.ReadsSummary(),
		Writes:            j.Permissions.WritesSummary(),
	}
	if !j.DueAt.IsZero() {
		dto.DueAt = j.DueAt.UTC().Format(time.RFC3339)
	}
	if !j.SnoozedUntil.IsZero() {
		dto.SnoozedUntil = j.SnoozedUntil.UTC().Format(time.RFC3339)
	}
	if !j.LastRunAt.IsZero() {
		dto.LastRunAt = j.LastRunAt.UTC().Format(time.RFC3339)
		dto.LastRunLabel = schedule.FormatWhenDate(j.LastRunAt.In(now.Location()), now)
	}
	return dto
}

func (s *api) requireSchedule(w http.ResponseWriter) bool {
	if s.cfg.Schedule == nil {
		writeError(w, http.StatusServiceUnavailable, "unavailable", "Scheduled reminders are not available.")
		return false
	}
	return true
}

func (s *api) listScheduled(w http.ResponseWriter, _ *http.Request) {
	if !s.requireSchedule(w) {
		return
	}
	jobs, err := s.cfg.Schedule.List()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read the scheduled list.")
		return
	}
	now := time.Now()
	items := make([]scheduledItemDTO, 0, len(jobs))
	due := make([]scheduledItemDTO, 0)
	activeCount := 0
	for _, j := range jobs {
		dto := toScheduledDTO(j, now)
		items = append(items, dto)
		if !j.Paused {
			activeCount++
		}
		if dto.DueNow {
			due = append(due, dto)
		}
	}
	var catchUp *schedule.CatchUpSummary
	if s.cfg.Clock != nil {
		catchUp = s.cfg.Clock.CatchUpSummary()
	}
	usedToday, _ := s.cfg.Schedule.CountAgentRunsOnDay(now)
	writeJSON(w, http.StatusOK, map[string]any{
		"items":            items,
		"due":              due,
		"due_count":        len(due),
		"active_count":     activeCount,
		"catch_up":         catchUp,
		"daily_runs_used":  usedToday,
		"daily_runs_limit": schedule.MaxAgentRunsPerDay,
	})
}

func (s *api) parseScheduled(w http.ResponseWriter, r *http.Request) {
	if !s.requireSchedule(w) {
		return
	}
	var body struct {
		Text string `json:"text"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	parsed, err := schedule.ParseWhen(body.Text, time.Now())
	if err != nil {
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":   false,
			"hint": `Try "tomorrow 9:00", "every Friday 8:00", or "every first Monday 9:00".`,
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":         true,
		"due_at":     parsed.DueAt.UTC().Format(time.RFC3339),
		"rrule":      parsed.RRule,
		"summary":    parsed.Summary,
		"next_label": parsed.NextLabel,
	})
}

func (s *api) createScheduled(w http.ResponseWriter, r *http.Request) {
	if !s.requireSchedule(w) {
		return
	}
	var body struct {
		Title        string `json:"title"`
		Details      string `json:"details"`
		When         string `json:"when"`
		DueAt        string `json:"due_at"`
		RRule        string `json:"rrule"`
		Kind         string `json:"kind"`
		MissedPolicy string `json:"missed_policy"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	dueAt, dtstart, rrule, ok := resolveWhen(w, body.When, body.DueAt, body.RRule)
	if !ok {
		return
	}
	kind := body.Kind
	if kind == "" {
		kind = schedule.KindReminder
	}
	creator := schedule.CreatorYou
	if kind == schedule.KindAgent {
		creator = schedule.CreatorAgent
	} else if kind == schedule.KindDocument {
		creator = schedule.CreatorDocument
	}
	j, err := s.cfg.Schedule.Create(schedule.CreateInput{
		Title:        body.Title,
		Details:      body.Details,
		Kind:         kind,
		Creator:      creator,
		RRule:        rrule,
		DTStart:      dtstart,
		DueAt:        dueAt,
		MissedPolicy: body.MissedPolicy,
	})
	if err != nil {
		writeScheduleError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, toScheduledDTO(j, time.Now()))
}

func (s *api) updateScheduled(w http.ResponseWriter, r *http.Request) {
	if !s.requireSchedule(w) {
		return
	}
	var body struct {
		Title        *string `json:"title"`
		Details      *string `json:"details"`
		When         *string `json:"when"`
		MissedPolicy *string `json:"missed_policy"`
		Paused       *bool   `json:"paused"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	in := schedule.UpdateInput{
		Title:        body.Title,
		Details:      body.Details,
		MissedPolicy: body.MissedPolicy,
		Paused:       body.Paused,
	}
	if body.When != nil && strings.TrimSpace(*body.When) != "" {
		parsed, err := schedule.ParseWhen(*body.When, time.Now())
		if err != nil {
			writeError(w, http.StatusBadRequest, "bad_schedule", "Could not understand that schedule.")
			return
		}
		in.DueAt = &parsed.DueAt
		in.DTStart = &parsed.DTStart
		in.RRule = &parsed.RRule
	}
	j, err := s.cfg.Schedule.Update(r.PathValue("id"), in)
	if err != nil {
		writeScheduleError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, toScheduledDTO(j, time.Now()))
}

func (s *api) deleteScheduled(w http.ResponseWriter, r *http.Request) {
	if !s.requireSchedule(w) {
		return
	}
	if err := s.cfg.Schedule.Delete(r.PathValue("id")); err != nil {
		writeScheduleError(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *api) doneScheduled(w http.ResponseWriter, r *http.Request) {
	if !s.requireSchedule(w) {
		return
	}
	j, err := s.cfg.Schedule.MarkDone(r.PathValue("id"), time.Now())
	if err != nil {
		writeScheduleError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, toScheduledDTO(j, time.Now()))
}

func (s *api) laterScheduled(w http.ResponseWriter, r *http.Request) {
	if !s.requireSchedule(w) {
		return
	}
	var body struct {
		Minutes int `json:"minutes"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	mins := body.Minutes
	if mins <= 0 {
		mins = 60
	}
	if mins < 5 || mins > 1440 {
		writeError(w, http.StatusBadRequest, "bad_request", "Snooze must be between 5 minutes and 24 hours.")
		return
	}
	j, err := s.cfg.Schedule.Snooze(r.PathValue("id"), time.Now().Add(time.Duration(mins)*time.Minute))
	if err != nil {
		writeScheduleError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, toScheduledDTO(j, time.Now()))
}

func (s *api) pauseScheduled(w http.ResponseWriter, r *http.Request) {
	if !s.requireSchedule(w) {
		return
	}
	var body struct {
		Paused bool `json:"paused"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	j, err := s.cfg.Schedule.SetPaused(r.PathValue("id"), body.Paused)
	if err != nil {
		writeScheduleError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, toScheduledDTO(j, time.Now()))
}

func (s *api) dismissCatchUp(w http.ResponseWriter, _ *http.Request) {
	if !s.requireSchedule(w) {
		return
	}
	if s.cfg.Clock != nil {
		s.cfg.Clock.DismissCatchUp()
	}
	w.WriteHeader(http.StatusNoContent)
}

func resolveWhen(w http.ResponseWriter, when, dueStr, rrule string) (time.Time, time.Time, string, bool) {
	if strings.TrimSpace(when) != "" {
		parsed, err := schedule.ParseWhen(when, time.Now())
		if err != nil {
			writeError(w, http.StatusBadRequest, "bad_schedule", "Could not understand that schedule.")
			return time.Time{}, time.Time{}, "", false
		}
		return parsed.DueAt, parsed.DTStart, parsed.RRule, true
	}
	if strings.TrimSpace(dueStr) == "" {
		writeError(w, http.StatusBadRequest, "bad_schedule", "Enter when this reminder is due.")
		return time.Time{}, time.Time{}, "", false
	}
	t, err := time.Parse(time.RFC3339, dueStr)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_schedule", "due_at must be an RFC 3339 timestamp.")
		return time.Time{}, time.Time{}, "", false
	}
	return t, t, rrule, true
}

func writeScheduleError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, schedule.ErrNotFound):
		writeError(w, http.StatusNotFound, "not_found", "Scheduled entry not found.")
	case errors.Is(err, schedule.ErrInvalid):
		writeError(w, http.StatusBadRequest, "bad_request", "Check the title and schedule fields.")
	default:
		writeError(w, http.StatusInternalServerError, "store_error", "Could not save the scheduled entry.")
	}
}
