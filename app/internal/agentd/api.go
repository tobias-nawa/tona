// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agentd

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/browser"
	"github.com/tobias-nawa/tona/app/internal/notify"
	"github.com/tobias-nawa/tona/app/internal/schedule"
)

const maxAgentBody = 64 << 10

// Handler returns the owner-only HTTP API for tona-agent (127.0.0.1, Host/Origin/token protected).
func (d *Daemon) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /agent/v1/health", d.handleHealth)
	mux.HandleFunc("GET /agent/v1/jobs", d.handleListJobs)
	mux.HandleFunc("POST /agent/v1/jobs", d.handleCreateJob)
	mux.HandleFunc("PATCH /agent/v1/jobs/{id}", d.handleUpdateJob)
	mux.HandleFunc("DELETE /agent/v1/jobs/{id}", d.handleDeleteJob)
	mux.HandleFunc("GET /agent/v1/jobs/{id}/history", d.handleJobHistory)
	mux.HandleFunc("POST /agent/v1/jobs/{id}/action", d.handleJobAction)
	mux.HandleFunc("GET /agent/v1/notifications/policy", d.handleGetPolicy)
	mux.HandleFunc("POST /agent/v1/notifications/pause", d.handlePauseNotifications)
	mux.HandleFunc("POST /agent/v1/stores/pause", d.handlePauseStores)
	mux.HandleFunc("POST /agent/v1/stores/resume", d.handleResumeStores)
	return d.guardMiddleware(mux)
}

func (d *Daemon) guardMiddleware(next http.Handler) http.Handler {
	allowedHosts := map[string]bool{
		"127.0.0.1:" + d.cfg.Port: true,
		"localhost:" + d.cfg.Port: true,
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h := w.Header()
		h.Set("Cache-Control", "no-store")
		h.Set("X-Content-Type-Options", "nosniff")
		h.Set("X-Frame-Options", "DENY")
		if !allowedHosts[strings.ToLower(r.Host)] {
			writeAgentError(w, http.StatusForbidden, "forbidden", "Unknown host.")
			return
		}
		if origin := r.Header.Get("Origin"); origin != "" {
			writeAgentError(w, http.StatusForbidden, "forbidden", "Cross-origin browser requests are refused.")
			return
		}
		if !d.authorized(r) {
			writeAgentError(w, http.StatusUnauthorized, "unauthorized", "Valid agent token is required.")
			return
		}
		next.ServeHTTP(w, r)
	})
}

func (d *Daemon) authorized(r *http.Request) bool {
	if d.cfg.Token == "" {
		return false
	}
	got := strings.TrimSpace(r.Header.Get("X-Tona-Agent-Token"))
	if got == "" {
		auth := strings.TrimSpace(r.Header.Get("Authorization"))
		if strings.HasPrefix(auth, "Bearer ") {
			got = strings.TrimSpace(strings.TrimPrefix(auth, "Bearer "))
		}
	}
	return len(got) == len(d.cfg.Token) && subtle.ConstantTimeCompare([]byte(got), []byte(d.cfg.Token)) == 1
}

func (d *Daemon) handleHealth(w http.ResponseWriter, _ *http.Request) {
	writeAgentJSON(w, http.StatusOK, d.Health())
}

func (d *Daemon) handlePauseStores(w http.ResponseWriter, r *http.Request) {
	if err := d.PauseStores(r.Context()); err != nil {
		if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) {
			writeAgentError(w, http.StatusServiceUnavailable, "pause_timeout", "Timed out waiting for active agent jobs to finish before restore.")
			return
		}
		if errors.Is(err, ErrStoresPaused) {
			writeAgentError(w, http.StatusConflict, "pause_in_progress", "Agent stores are already pausing.")
			return
		}
		writeAgentError(w, http.StatusInternalServerError, "store_error", "Could not pause workspace stores.")
		return
	}
	writeAgentJSON(w, http.StatusOK, map[string]bool{"paused": true})
}

func (d *Daemon) handleResumeStores(w http.ResponseWriter, _ *http.Request) {
	if err := d.ResumeStores(); err != nil {
		writeAgentError(w, http.StatusInternalServerError, "store_error", "Could not reopen workspace stores.")
		return
	}
	d.updateTray()
	writeAgentJSON(w, http.StatusOK, map[string]bool{"paused": false})
}

func (d *Daemon) requireStore(w http.ResponseWriter) (*schedule.Store, func(), bool) {
	store, release, ok := d.acquireStore()
	if !ok {
		writeAgentError(w, http.StatusServiceUnavailable, "stores_paused", "Workspace stores are paused during backup restore.")
		return nil, nil, false
	}
	return store, release, true
}

func (d *Daemon) requirePolicyWrite(w http.ResponseWriter) (*notify.Policy, func(), bool) {
	policy, release, ok := d.acquirePolicy()
	if !ok {
		writeAgentError(w, http.StatusServiceUnavailable, "stores_paused", "Workspace stores are paused during backup restore.")
		return nil, nil, false
	}
	return policy, release, true
}

func (d *Daemon) handleListJobs(w http.ResponseWriter, _ *http.Request) {
	store, release, ok := d.requireStore(w)
	if !ok {
		return
	}
	defer release()
	jobs, err := store.List()
	if err != nil {
		writeAgentError(w, http.StatusInternalServerError, "store_error", "Could not read jobs.")
		return
	}
	now := d.now().UTC()
	due := make([]schedule.Job, 0)
	active := 0
	for _, j := range jobs {
		if !j.Paused {
			active++
		}
		if j.IsDue(now) {
			due = append(due, j)
		}
	}
	writeAgentJSON(w, http.StatusOK, map[string]any{
		"items":        jobs,
		"due":          due,
		"due_count":    len(due),
		"active_count": active,
	})
}

func (d *Daemon) handleCreateJob(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Title        string               `json:"title"`
		Details      string               `json:"details"`
		When         string               `json:"when"`
		DueAt        string               `json:"due_at"`
		RRule        string               `json:"rrule"`
		Kind         string               `json:"kind"`
		Creator      string               `json:"creator"`
		MissedPolicy string               `json:"missed_policy"`
		Prompt       string               `json:"prompt"`
		Model        string               `json:"model"`
		Permissions  schedule.Permissions `json:"permissions"`
	}
	if !readAgentJSON(w, r, &body) {
		return
	}
	dueAt, dtstart, rrule, ok := parseDueSpec(w, body.When, body.DueAt, body.RRule, d.now())
	if !ok {
		return
	}
	store, release, ok := d.requireStore(w)
	if !ok {
		return
	}
	defer release()
	j, err := store.Create(schedule.CreateInput{
		Title:        body.Title,
		Details:      body.Details,
		Kind:         body.Kind,
		Creator:      body.Creator,
		RRule:        rrule,
		DTStart:      dtstart,
		DueAt:        dueAt,
		MissedPolicy: body.MissedPolicy,
		Prompt:       body.Prompt,
		Model:        body.Model,
		Permissions:  body.Permissions,
	})
	if err != nil {
		writeStoreErr(w, err)
		return
	}
	d.updateTray()
	writeAgentJSON(w, http.StatusCreated, j)
}

func (d *Daemon) handleUpdateJob(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Title        *string `json:"title"`
		Details      *string `json:"details"`
		When         *string `json:"when"`
		MissedPolicy *string `json:"missed_policy"`
		Paused       *bool   `json:"paused"`
		Prompt       *string `json:"prompt"`
		Model        *string `json:"model"`
	}
	if !readAgentJSON(w, r, &body) {
		return
	}
	in := schedule.UpdateInput{
		Title:        body.Title,
		Details:      body.Details,
		MissedPolicy: body.MissedPolicy,
		Paused:       body.Paused,
		Prompt:       body.Prompt,
		Model:        body.Model,
	}
	if body.When != nil && strings.TrimSpace(*body.When) != "" {
		parsed, err := schedule.ParseWhen(*body.When, d.now())
		if err != nil {
			writeAgentError(w, http.StatusBadRequest, "bad_schedule", "Could not understand that schedule.")
			return
		}
		in.DueAt = &parsed.DueAt
		in.DTStart = &parsed.DTStart
		in.RRule = &parsed.RRule
	}
	store, release, ok := d.requireStore(w)
	if !ok {
		return
	}
	defer release()
	j, err := store.Update(r.PathValue("id"), in)
	if err != nil {
		writeStoreErr(w, err)
		return
	}
	d.updateTray()
	writeAgentJSON(w, http.StatusOK, j)
}

func (d *Daemon) handleDeleteJob(w http.ResponseWriter, r *http.Request) {
	store, release, ok := d.requireStore(w)
	if !ok {
		return
	}
	defer release()
	if err := store.Delete(r.PathValue("id")); err != nil {
		writeStoreErr(w, err)
		return
	}
	d.updateTray()
	w.WriteHeader(http.StatusNoContent)
}

func (d *Daemon) handleJobHistory(w http.ResponseWriter, r *http.Request) {
	store, release, ok := d.requireStore(w)
	if !ok {
		return
	}
	defer release()
	runs, err := store.ListRuns(r.PathValue("id"), 50)
	if err != nil {
		writeStoreErr(w, err)
		return
	}
	writeAgentJSON(w, http.StatusOK, map[string]any{"runs": runs})
}

func (d *Daemon) handleJobAction(w http.ResponseWriter, r *http.Request) {
	store, release, ok := d.requireStore(w)
	if !ok {
		return
	}
	defer release()
	var body struct {
		Action  string `json:"action"`
		Minutes int    `json:"minutes"`
	}
	if !readAgentJSON(w, r, &body) {
		return
	}
	id := r.PathValue("id")
	now := d.now().UTC()
	var (
		j   schedule.Job
		err error
	)
	switch body.Action {
	case notify.ActionDone:
		j, err = store.MarkDone(id, now)
	case notify.ActionLater:
		mins := body.Minutes
		if mins <= 0 {
			mins = 60
		}
		if mins < 5 || mins > 1440 {
			writeAgentError(w, http.StatusBadRequest, "bad_request", "Snooze must be between 5 and 1440 minutes.")
			return
		}
		j, err = store.Snooze(id, now.Add(time.Duration(mins)*time.Minute))
	case "pause":
		j, err = store.SetPaused(id, true)
	case "resume":
		j, err = store.SetPaused(id, false)
	case notify.ActionOpen:
		j, err = store.Get(id)
		if err == nil {
			_ = d.cfg.OpenURL(d.cfg.AppURL)
		}
	default:
		writeAgentError(w, http.StatusBadRequest, "bad_action", "Action must be open, later, done, pause, or resume.")
		return
	}
	if err != nil {
		writeStoreErr(w, err)
		return
	}
	d.updateTray()
	writeAgentJSON(w, http.StatusOK, j)
}

func (d *Daemon) handleGetPolicy(w http.ResponseWriter, _ *http.Request) {
	now := d.now()
	policy := d.policyCurrent()
	pol := policy.Snapshot()
	sup, why := policy.Suppressed(now)
	resp := map[string]any{
		"quiet_hours":       pol.QuietHours,
		"suppressed":        sup,
		"suppressed_reason": why,
	}
	if !pol.PausedUntil.IsZero() && now.UTC().Before(pol.PausedUntil) {
		resp["paused_until"] = pol.PausedUntil.UTC().Format(time.RFC3339)
	}
	writeAgentJSON(w, http.StatusOK, resp)
}

func (d *Daemon) handlePauseNotifications(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Minutes    *int               `json:"minutes"`
		Resume     bool               `json:"resume"`
		QuietHours *notify.QuietHours `json:"quiet_hours"`
	}
	if !readAgentJSON(w, r, &body) {
		return
	}
	if body.Minutes != nil && *body.Minutes > 1440 {
		writeAgentError(w, http.StatusBadRequest, "bad_request", "Pause duration cannot exceed 24 hours.")
		return
	}
	if body.QuietHours != nil {
		if err := body.QuietHours.Validate(); err != nil {
			writeAgentError(w, http.StatusBadRequest, "bad_quiet_hours", err.Error())
			return
		}
	}
	policy, release, ok := d.requirePolicyWrite(w)
	if !ok {
		return
	}
	defer release()
	if body.Resume {
		if err := policy.Resume(); err != nil {
			writePolicyErr(w, err)
			return
		}
	} else if body.Minutes != nil {
		mins := *body.Minutes
		if mins <= 0 {
			mins = 60
		}
		if err := policy.PauseFor(time.Duration(mins) * time.Minute); err != nil {
			writePolicyErr(w, err)
			return
		}
	}
	if body.QuietHours != nil {
		if err := policy.SetQuietHours(*body.QuietHours); err != nil {
			writePolicyErr(w, err)
			return
		}
	}
	d.updateTray()
	d.handleGetPolicy(w, r)
}

func writePolicyErr(w http.ResponseWriter, err error) {
	if errors.Is(err, notify.ErrUnsupportedPolicyVersion) {
		writeAgentError(w, http.StatusConflict, "unsupported_policy_version",
			"Notification policy file uses a newer schema version and cannot be overwritten.")
		return
	}
	writeAgentError(w, http.StatusInternalServerError, "policy_error", err.Error())
}

func parseDueSpec(w http.ResponseWriter, when, dueStr, rrule string, now time.Time) (time.Time, time.Time, string, bool) {
	if strings.TrimSpace(when) != "" {
		parsed, err := schedule.ParseWhen(when, now)
		if err != nil {
			writeAgentError(w, http.StatusBadRequest, "bad_schedule", "Could not understand that schedule.")
			return time.Time{}, time.Time{}, "", false
		}
		return parsed.DueAt, parsed.DTStart, parsed.RRule, true
	}
	if strings.TrimSpace(dueStr) == "" {
		writeAgentError(w, http.StatusBadRequest, "bad_schedule", "Enter when or due_at.")
		return time.Time{}, time.Time{}, "", false
	}
	t, err := time.Parse(time.RFC3339, dueStr)
	if err != nil {
		writeAgentError(w, http.StatusBadRequest, "bad_schedule", "due_at must be an RFC 3339 timestamp.")
		return time.Time{}, time.Time{}, "", false
	}
	return t, t, rrule, true
}

func readAgentJSON(w http.ResponseWriter, r *http.Request, v any) bool {
	ct := r.Header.Get("Content-Type")
	if ct != "application/json" && !strings.HasPrefix(ct, "application/json;") {
		writeAgentError(w, http.StatusUnsupportedMediaType, "bad_request", "Send JSON.")
		return false
	}
	dec := json.NewDecoder(io.LimitReader(r.Body, maxAgentBody))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		writeAgentError(w, http.StatusBadRequest, "bad_request", "Invalid JSON payload.")
		return false
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		writeAgentError(w, http.StatusBadRequest, "bad_request", "Unexpected trailing JSON.")
		return false
	}
	return true
}

func writeStoreErr(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, schedule.ErrNotFound):
		writeAgentError(w, http.StatusNotFound, "not_found", "Job not found.")
	case errors.Is(err, schedule.ErrInvalid), errors.Is(err, schedule.ErrJobCap):
		writeAgentError(w, http.StatusBadRequest, "bad_request", err.Error())
	default:
		writeAgentError(w, http.StatusInternalServerError, "store_error", "Store error.")
	}
}

func writeAgentJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeAgentError(w http.ResponseWriter, status int, code, msg string) {
	writeAgentJSON(w, status, map[string]any{
		"error": map[string]string{"code": code, "message": msg},
	})
}

func validateLoopbackURL(raw string) error {
	if raw == "" || strings.ContainsAny(raw, "\r\n\x00") {
		return errors.New("refusing to open non-loopback URL")
	}
	u, err := url.Parse(raw)
	if err != nil || u.Scheme != "http" || u.User != nil || u.Opaque != "" {
		return errors.New("refusing to open non-loopback URL")
	}
	host := strings.ToLower(u.Hostname())
	if host != "127.0.0.1" && host != "localhost" {
		return errors.New("refusing to open non-loopback URL")
	}
	portStr := u.Port()
	port, err := strconv.Atoi(portStr)
	if err != nil || port < 1 || port > 65535 || strconv.Itoa(port) != portStr {
		return errors.New("refusing to open non-loopback URL")
	}
	return nil
}

func openLoopbackURL(raw string) error {
	if err := validateLoopbackURL(raw); err != nil {
		return err
	}
	return browser.Open(raw)
}
