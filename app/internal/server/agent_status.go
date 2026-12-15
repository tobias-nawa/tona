// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"errors"
	"net/http"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agentd"
	"github.com/tobias-nawa/tona/app/internal/notify"
)

func (s *api) agentStatusRoutes(r RouteRegistrar) {
	r.HandleDesktop("GET /api/agent/status", s.getAgentStatus)
	r.HandleDesktop("POST /api/agent/notifications", s.updateAgentNotifications)
}

type agentStatusDTO struct {
	Running          bool              `json:"running"`
	PID              int               `json:"pid,omitempty"`
	RSSBytes         uint64            `json:"rss_bytes,omitempty"`
	UptimeS          int64             `json:"uptime_s,omitempty"`
	PausedUntil      string            `json:"paused_until,omitempty"`
	QuietHours       notify.QuietHours `json:"quiet_hours"`
	Suppressed       bool              `json:"suppressed"`
	SuppressedReason string            `json:"suppressed_reason,omitempty"`
	NotifyAvailable  bool              `json:"notify_available"`
	NotifyPlatform   string            `json:"notify_platform,omitempty"`
	TrayAvailable    bool              `json:"tray_available"`
	TrayBackend      string            `json:"tray_backend,omitempty"`
}

func (s *api) getAgentStatus(w http.ResponseWriter, r *http.Request) {
	if s.cfg.AgentDaemon != nil {
		ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
		defer cancel()
		if h, err := s.cfg.AgentDaemon.Health(ctx); err == nil && h.OK {
			writeJSON(w, http.StatusOK, agentStatusDTO{
				Running:          true,
				PID:              h.PID,
				RSSBytes:         h.RSSBytes,
				UptimeS:          h.UptimeS,
				PausedUntil:      h.PausedUntil,
				QuietHours:       h.QuietHours,
				Suppressed:       h.Suppressed,
				SuppressedReason: h.SuppressedReason,
				NotifyAvailable:  h.NotifyAvailable,
				NotifyPlatform:   h.NotifyPlatform,
				TrayAvailable:    h.TrayAvailable,
				TrayBackend:      h.TrayBackend,
			})
			return
		}
	}
	writeJSON(w, http.StatusOK, s.localAgentStatus())
}

func (s *api) localAgentStatus() agentStatusDTO {
	dto := agentStatusDTO{
		Running:        false,
		QuietHours:     notify.DefaultQuietHours(),
		NotifyPlatform: "browser-fallback",
	}
	if s.cfg.NotifyPolicy == nil {
		return dto
	}
	now := time.Now()
	snap := s.cfg.NotifyPolicy.Snapshot()
	sup, why := s.cfg.NotifyPolicy.Suppressed(now)
	dto.QuietHours = snap.QuietHours
	dto.Suppressed = sup
	dto.SuppressedReason = why
	if !snap.PausedUntil.IsZero() && now.UTC().Before(snap.PausedUntil) {
		dto.PausedUntil = snap.PausedUntil.UTC().Format(time.RFC3339)
	}
	return dto
}

func (s *api) updateAgentNotifications(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Minutes    *int               `json:"minutes"`
		Resume     bool               `json:"resume"`
		QuietHours *notify.QuietHours `json:"quiet_hours"`
	}
	if !readJSONMax(w, r, &body, 4<<10) {
		return
	}
	if body.Minutes != nil && (*body.Minutes < 0 || *body.Minutes > 1440) {
		writeError(w, http.StatusBadRequest, "bad_request", "Pause duration must be between 0 and 1440 minutes.")
		return
	}
	if body.QuietHours != nil {
		if err := body.QuietHours.Validate(); err != nil {
			writeError(w, http.StatusBadRequest, "bad_quiet_hours", err.Error())
			return
		}
	}
	// Apply to local policy first so settings persist even if tona-agent is stopped
	if s.cfg.NotifyPolicy != nil {
		if err := applyNotifyPolicyUpdate(s.cfg.NotifyPolicy, body.Resume, body.Minutes, body.QuietHours); err != nil {
			writeNotifyPolicyErr(w, err)
			return
		}
	}
	if s.cfg.AgentDaemon != nil {
		ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
		defer cancel()
		_ = s.cfg.AgentDaemon.UpdateNotifications(ctx, agentd.NotificationUpdate{
			Minutes:    body.Minutes,
			Resume:     body.Resume,
			QuietHours: body.QuietHours,
		})
	}
	s.getAgentStatus(w, r)
}

func applyNotifyPolicyUpdate(p *notify.Policy, resume bool, minutes *int, qh *notify.QuietHours) error {
	if resume {
		if err := p.Resume(); err != nil {
			return err
		}
	} else if minutes != nil {
		mins := *minutes
		if mins == 0 {
			mins = 60
		}
		if err := p.PauseFor(time.Duration(mins) * time.Minute); err != nil {
			return err
		}
	}
	if qh != nil {
		return p.SetQuietHours(*qh)
	}
	return nil
}

func writeNotifyPolicyErr(w http.ResponseWriter, err error) {
	if errors.Is(err, notify.ErrUnsupportedPolicyVersion) {
		writeError(w, http.StatusConflict, "unsupported_policy_version",
			"Notification policy file uses a newer schema version and cannot be overwritten.")
		return
	}
	writeError(w, http.StatusInternalServerError, "policy_error", "Could not update notification policy.")
}
